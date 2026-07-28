"""Localization accuracy vs transmit power (EIRP): does it saturate?

Sweeps the link-budget operating point on the FULL UE population (no coverage cut) and
reports test mean/p50/p90 localization error at each. Sweeping the median-anchor SNR is
equivalent to sweeping gNB EIRP (offset = P_tx - Nfloor shifts every UE's SNR together).
The thesis point: accuracy FLATTENS as power rises, because the error is information/
identifiability-limited (deep-NLOS fingerprint ambiguity), NOT thermal-noise-limited.
Higher EIRP cleans the noisy UEs then saturates; it does not resolve ambiguous ones.

Conditions:
  median@{5,10,20,30} dB : snr_model='linkbudget', median UE pinned to that SNR (EIRP proxy)
  phys P_tx=44 dBm       : a real 3GPP UMi/UMa FR1 gNB EIRP (TR 38.901/38.857) -- the
                           absolute-number operating point the user asked for. NOTE the
                           stored ||H|| folds in array gain and is NOT abs-dBm calibrated,
                           so 44 dBm lands near the SNR-clip ceiling; the implied median
                           SNR is printed so the number is interpretable.

Run in venv from src/:
  python exp/exp_power_sweep.py --task loc --epochs 120 \
      --data_dir data/rt_munich_64ant_100000ue_los15
"""
import os
import sys
import json
import argparse

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from data_feed import load_rt_shards
from multitask_train import train_multitask


def _row(name, med_snr, t):
    return (f"{name:<20}{med_snr:>12.1f}{t['nmse_db']:>10.2f}{t['loc_mae_m']:>10.1f}"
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
    ap.add_argument("--split_mode", default="geographic", choices=["random", "geographic"])
    ap.add_argument("--median_snr_db", type=float, nargs="+", default=[5.0, 10.0, 20.0, 30.0],
                    help="median-anchor SNRs to sweep (EIRP proxy)")
    ap.add_argument("--phys_eirp_dbm", type=float, default=44.0,
                    help="physical gNB EIRP for the absolute-number condition (None to skip)")
    ap.add_argument("--noise_figure_db", type=float, default=7.0)
    ap.add_argument("--snr_clip", type=float, nargs=2, default=[-10.0, 40.0])
    ap.add_argument("--out_dir", default="results/power_sweep")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    ckpt_dir = os.path.join("checkpoint", "power_sweep")
    os.makedirs(ckpt_dir, exist_ok=True)

    # de-standardized log-mag -> per-UE gain, to report the implied median SNR of the
    # physical-EIRP condition (same convention as multitask_train.linkbudget_snr_db).
    H, xy, los, indoor, meta = load_rt_shards(args.data_dir)
    gain_db = 20.0 * np.log10(np.linalg.norm(H.reshape(len(H), -1), axis=1) + 1e-12)
    bw = float(meta["bandwidth"])
    nfloor = -174.0 + 10.0 * np.log10(bw) + args.noise_figure_db
    med_gain = float(np.median(gain_db))
    print("=" * 74)
    print(f"POWER SWEEP  data={args.data_dir}  N={len(H)}  Nfloor={nfloor:.1f} dBm  "
          f"median gain {med_gain:.1f} dB")
    print("=" * 74, flush=True)

    common = dict(data_dir=args.data_dir, task=args.task, epochs=args.epochs,
                  warmup_epochs=args.warmup_epochs, backbone=args.backbone,
                  encoded_dim=args.encoded_dim, batch_size=args.batch_size, lr=args.lr,
                  seed=args.seed, split_mode=args.split_mode, snr_model="linkbudget",
                  snr_clip=tuple(args.snr_clip), noise_figure_db=args.noise_figure_db)

    conditions = [(f"median@{s:g}dB", dict(snr_median_db=s), s) for s in args.median_snr_db]
    if args.phys_eirp_dbm is not None:
        implied_med = float(np.clip(args.phys_eirp_dbm - nfloor + med_gain,
                                    args.snr_clip[0], args.snr_clip[1]))
        conditions.append((f"phys {args.phys_eirp_dbm:g}dBm",
                           dict(tx_power_dbm=args.phys_eirp_dbm, noise_floor_dbm=nfloor),
                           implied_med))

    rows, results = [], {}
    for name, kw, med_snr in conditions:
        print("\n" + "=" * 74 + f"\n[{name}]  implied median SNR ~ {med_snr:.1f} dB\n" + "=" * 74,
              flush=True)
        safe = name.replace("@", "at").replace(" ", "_").replace(".", "p")
        r = train_multitask(save_path=os.path.join(ckpt_dir, f"{args.task}_{safe}.pt"),
                            **kw, **common)
        rows.append(_row(name, med_snr, r["test"]))
        results[name] = dict(implied_median_snr_db=med_snr, test=r["test"])

    print("\n" + "=" * 74)
    print(f"POWER-SWEEP SUMMARY  ({args.backbone}, task={args.task}, {args.split_mode}, "
          f"{args.epochs} ep)")
    print("=" * 74)
    print(f"{'regime':<20}{'medSNR(dB)':>12}{'NMSE(dB)':>10}{'MEAN':>10}{'p50':>10}{'p90':>10}")
    for r in rows:
        print(r)
    print("-" * 74)
    # saturation read: mean-error change between the lowest and highest power condition
    order = sorted(results, key=lambda k: results[k]["implied_median_snr_db"])
    lo, hi = results[order[0]]["test"], results[order[-1]]["test"]
    print(f"mean error {lo['loc_mae_m']:.1f} m (low power) -> {hi['loc_mae_m']:.1f} m (high power): "
          f"{hi['loc_mae_m']-lo['loc_mae_m']:+.1f} m over the swept range")
    print("=" * 74)

    out = os.path.join(args.out_dir, f"results_{args.task}.json")
    with open(out, "w") as f:
        json.dump(dict(config=vars(args), noise_floor_dbm=nfloor, median_gain_db=med_gain,
                       conditions=results), f, indent=2)
    print(f"results -> {out}")


if __name__ == "__main__":
    main()
