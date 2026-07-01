"""Uniform vs link-budget (per-UE) SNR: how realistic noise changes the numbers.

The eval AWGN is normally added at one global SNR, so every UE -- a near-LOS one
and a deep-indoor one -- ends up equally clean. That's optimistic: in a real cell
the far/indoor UEs are inherently noisier. Because the stored channels keep their
absolute path gain (normalize_cfr=False), we can instead assign each UE a physical
SNR from a link budget (median UE pinned to --snr_median_db, spread set by path
loss). See multitask_train.linkbudget_snr_db.

This trains the SAME model under each SNR model and reports test recon NMSE + loc
MAE/p50/p90 side by side, plus a CROSS row: the optimistic (uniform-trained) model
evaluated under the realistic per-UE SNR -- the honest number to quote for a model
that was tuned assuming clean feedback everywhere.

  uniform   : train @ fixed SNR (= snr_median_db),     eval @ same fixed SNR
  linkbudget: train @ per-UE link-budget SNR,          eval @ per-UE link-budget SNR
  cross     : the uniform-trained net,                 eval @ per-UE link-budget SNR

Run in the venv from src/:
  python exp/exp_linkbudget_snr.py --task loc --epochs 120
  python exp/exp_linkbudget_snr.py --task joint --data_dir data/rt_munich_64ant_100000ue_los15
"""
import os
import sys
import json
import argparse

import numpy as np
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # src/ on path
import torch
from multitask_train import train_multitask, evaluate


def _row(name, t):
    return (f"{name:<26}{t['nmse_db']:>10.2f}{t['loc_mae_m']:>10.1f}"
            f"{t['loc_p50_m']:>10.1f}{t['loc_p90_m']:>10.1f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="data/rt_munich_64ant_100000ue_los15")
    ap.add_argument("--task", default="loc", choices=["joint", "recon", "loc"])
    ap.add_argument("--epochs", type=int, default=120)
    ap.add_argument("--warmup_epochs", type=int, default=15)
    ap.add_argument("--backbone", default="csinet", choices=["csinet", "transformer", "swin"])
    ap.add_argument("--encoded_dim", type=int, default=256)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--snr_median_db", type=float, default=10.0,
                    help="median UE SNR for linkbudget median-anchor AND the fixed SNR for uniform")
    ap.add_argument("--snr_clip", type=float, nargs=2, default=[-10.0, 40.0])
    ap.add_argument("--tx_power_dbm", type=float, default=None,
                    help="use a PHYSICAL link-budget anchor (gNB EIRP, dBm) instead of median-anchor")
    ap.add_argument("--noise_figure_db", type=float, default=7.0)
    ap.add_argument("--out_dir", default="results/linkbudget_snr")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    ckpt_dir = os.path.join("checkpoint", "linkbudget_snr")
    os.makedirs(ckpt_dir, exist_ok=True)
    common = dict(data_dir=args.data_dir, task=args.task, epochs=args.epochs,
                  warmup_epochs=args.warmup_epochs, backbone=args.backbone,
                  encoded_dim=args.encoded_dim, batch_size=args.batch_size,
                  lr=args.lr, seed=args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("\n" + "=" * 78 + f"\nTRAIN uniform @ {args.snr_median_db:g} dB  ({args.data_dir})\n" + "=" * 78, flush=True)
    r_uni = train_multitask(snr_model="uniform", snr_val=args.snr_median_db,
                            save_path=os.path.join(ckpt_dir, f"{args.task}_uniform.pt"),
                            **common)

    lb_anchor = (f"physical P_tx={args.tx_power_dbm:g}dBm" if args.tx_power_dbm is not None
                 else f"median {args.snr_median_db:g} dB")
    print("\n" + "=" * 78 + f"\nTRAIN linkbudget ({lb_anchor})\n" + "=" * 78, flush=True)
    r_lnk = train_multitask(snr_model="linkbudget", snr_median_db=args.snr_median_db,
                            snr_clip=tuple(args.snr_clip), tx_power_dbm=args.tx_power_dbm,
                            noise_figure_db=args.noise_figure_db,
                            save_path=os.path.join(ckpt_dir, f"{args.task}_linkbudget.pt"),
                            **common)

    # cross: optimistic (uniform-trained) net, evaluated under the realistic per-UE SNR.
    # reuse the linkbudget run's calibration (same dataset/seed -> same split & gain_ref).
    te = r_uni["feeds"][2]
    cross = evaluate(r_uni["net"], DataLoader(te, batch_size=args.batch_size), te, device,
                     use_magnitude=True, snr_cal=r_lnk["snr_cal"])

    print("\n" + "=" * 78)
    print(f"SNR-MODEL COMPARISON  ({args.backbone}, task={args.task}, "
          f"eta=1/{2*64*64//args.encoded_dim}, {args.epochs} ep)")
    print("=" * 78)
    print(f"{'regime':<26}{'NMSE(dB)':>10}{'loc MAE':>10}{'loc p50':>10}{'loc p90':>10}")
    print(f"link-budget anchor: {r_lnk['snr_cal']['anchor']}")
    print(_row(f"uniform @{args.snr_median_db:g}dB", r_uni["test"]))
    print(_row("linkbudget", r_lnk["test"]))
    print(_row("cross: uniform-net @LB", cross))
    print("-" * 78)
    d_mae = cross["loc_mae_m"] - r_uni["test"]["loc_mae_m"]
    print(f"optimism penalty (loc): uniform model loses {d_mae:+.1f} m when the "
          f"feedback noise is made realistic (per-UE).")
    print("=" * 78)

    with open(os.path.join(args.out_dir, f"results_{args.task}.json"), "w") as f:
        json.dump(dict(config=vars(args),
                       uniform=r_uni["test"], linkbudget=r_lnk["test"], cross=cross,
                       snr_cal={k: r_lnk["snr_cal"][k] for k in
                                ("offset_db", "snr_clip", "anchor")}),
                  f, indent=2)
    print(f"results -> {os.path.join(args.out_dir, f'results_{args.task}.json')}")


if __name__ == "__main__":
    main()
