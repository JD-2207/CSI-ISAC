"""Realistic channel-estimation (CE) robustness sweep -- 38.843 EVM alignment.

The headline recon/loc results feed the model the TRUE ray-traced channel (ideal CSI).
The 38.843 CSI EVM (Table 6.2.1-1) instead specifies REALISTIC channel estimation. This
script quantifies the gap: it loads the locked ideal-trained checkpoint, replays the exact
held-out test split, and re-evaluates while injecting per-UE channel-estimation noise on the
RAW channel (`build_multitask_feeds(est_snr_db=gamma)`), sweeping gamma. Because the noise is
applied pre-normalization, it corrupts BOTH the recon target and the localization log-mag cue
-- the physically honest "the UE mis-estimated the channel" degradation.

This is EVAL-ONLY (no retraining): it measures how the deployed model degrades on noisy CSI,
turning the disclosed "ideal CSI is optimistic" caveat into a bounded, quantified curve.

Distinct from `multitask_train.add_awgn` (feedback-link noise on the encoder input, loc cue
clean); here `snr_val` (the fixed feedback SNR used at eval) is held at the training/eval
default while `est_snr_db` is swept. See thesis_code_walkthrough_QA.md Topic 6 and memory
`38843-csi-alignment`.

Metrics per gamma, split LOS/NLOS: recon NMSE (dB) + SGCS; loc p50/p90 (m).

Run in the venv from src/:
  python exp/exp_realistic_ce.py --ckpt checkpoint/los_compare_100k/joint_los15_az170.pt \
      --data_dir data/rt_munich_64ant_100000ue_los15
  python exp/exp_realistic_ce.py --ckpt <ckpt> --data_dir <dir> --smoke
"""
import os
import sys
import json
import argparse

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # src/ on path
from data_feed import build_multitask_feeds, denorm_xy
from multitask_ae import MultiTaskAE
from multitask_train import add_awgn, nmse_per_sample


def sgcs(rec, tgt, eps=1e-12):
    """Squared generalized cosine similarity per sample (38.843 CSI intermediate KPI).

    rec, tgt: real tensors (B, 2, Nc, Nt) = [real, imag]. Treats the flattened complex
    channel as one vector and returns |<rec,tgt>|^2 / (||rec||^2 ||tgt||^2) per sample.
    SGCS=1 is perfect subspace alignment; this is the co-equal KPI to NMSE in 38.843.
    """
    B = rec.shape[0]
    rc = (rec[:, 0] + 1j * rec[:, 1]).reshape(B, -1)
    tc = (tgt[:, 0] + 1j * tgt[:, 1]).reshape(B, -1)
    inner = (rc * tc.conj()).sum(dim=1).abs() ** 2
    denom = (rc.abs() ** 2).sum(dim=1) * (tc.abs() ** 2).sum(dim=1) + eps
    return (inner / denom).cpu().numpy()


def _rows(name, mask, err, nmse, sg):
    """One summary row over a boolean subset."""
    n = int(mask.sum())
    if n == 0:
        return {"cond": name, "n": 0}
    return {
        "cond": name, "n": n,
        "loc_p50": float(np.median(err[mask])),
        "loc_p90": float(np.percentile(err[mask], 90)),
        "nmse_db": float(10 * np.log10(nmse[mask].mean())),
        "sgcs": float(sg[mask].mean()),
    }


def evaluate(ckpt, cfg, data_dir, seed, snr_val, est_snr_db, batch_size, device):
    """Rebuild the TEST feed at est_snr_db, run inference, return per-condition metrics."""
    _, _, te = build_multitask_feeds(
        data_dir, angular_dft=cfg["angular_dft"], use_magnitude=cfg["use_magnitude"],
        seed=seed, return_flags=True, est_snr_db=est_snr_db)

    net = MultiTaskAE(cfg["encoded_dim"], cfg["Nc"], cfg["Nt"], backbone=cfg["backbone"],
                      use_magnitude=cfg["use_magnitude"], loc_source=cfg["loc_source"],
                      code_bits=cfg.get("code_bits"),
                      loc_fourier_features=cfg.get("loc_fourier_features", 0),
                      loc_fourier_scale=cfg.get("loc_fourier_scale", 10.0)).to(device)
    net.load_state_dict(ckpt["model"])
    net.eval()

    err, nmse, sg, los = [], [], [], []
    loader = DataLoader(te, batch_size=batch_size)
    with torch.no_grad():
        for batch in loader:
            ch, xy = batch[0].to(device), batch[1].to(device)
            mag = batch[2].to(device) if cfg["use_magnitude"] else None
            flags = batch[3].numpy().astype(bool)             # (B,2) = [los, indoor]
            out = net(add_awgn(ch, snr_val), mag)
            nmse.append(nmse_per_sample(out["csi"], ch).cpu().numpy())
            sg.append(sgcs(out["csi"], ch))
            p = denorm_xy(out["xy"].cpu().numpy(), te.xy_min, te.xy_max, te.pos_norm)
            t = denorm_xy(xy.cpu().numpy(), te.xy_min, te.xy_max, te.pos_norm)
            err.append(np.linalg.norm(p - t, axis=1))
            los.append(flags[:, 0])
    err = np.concatenate(err); nmse = np.concatenate(nmse)
    sg = np.concatenate(sg); los = np.concatenate(los)
    allm = np.ones(len(err), bool)
    return {
        "est_snr_db": est_snr_db,
        "all": _rows("all", allm, err, nmse, sg),
        "los": _rows("LOS", los, err, nmse, sg),
        "nlos": _rows("NLOS", ~los, err, nmse, sg),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--seed", type=int, default=42, help="must match training seed for split")
    ap.add_argument("--snr_val", type=float, default=10.0, help="fixed feedback SNR at eval")
    ap.add_argument("--est_snr_grid", type=float, nargs="+",
                    default=[30.0, 20.0, 15.0, 10.0, 5.0],
                    help="per-UE channel-estimation SNRs (dB) to sweep; ideal always included")
    ap.add_argument("--batch_size", type=int, default=128)
    ap.add_argument("--smoke", action="store_true", help="1 gamma point, tiny, for a fast check")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(args.ckpt, map_location=device)
    cfg = ck["cfg"]

    grid = [None] + (args.est_snr_grid if not args.smoke else [20.0])   # None = ideal CSI
    print("=" * 78)
    print(f"REALISTIC CE SWEEP  ckpt={os.path.basename(args.ckpt)}  "
          f"({cfg['backbone']}, {cfg['loc_source']})  feedback SNR={args.snr_val} dB")
    print(f"  data={args.data_dir}")
    print(f"  {'est_SNR':>8} | {'cond':>5} | {'n':>6} | {'NMSE dB':>8} | {'SGCS':>6} | "
          f"{'p50 m':>6} | {'p90 m':>6}")

    results = []
    for gamma in grid:
        r = evaluate(ck, cfg, args.data_dir, args.seed, args.snr_val, gamma,
                     args.batch_size, device)
        results.append(r)
        tag = "ideal" if gamma is None else f"{gamma:.0f} dB"
        for cond in ("all", "los", "nlos"):
            row = r[cond]
            if row.get("n", 0) == 0:
                continue
            print(f"  {tag:>8} | {row['cond']:>5} | {row['n']:>6} | {row['nmse_db']:>8.2f} | "
                  f"{row['sgcs']:>6.3f} | {row['loc_p50']:>6.1f} | {row['loc_p90']:>6.1f}")

    # delta vs ideal (the headline degradation)
    ideal = results[0]["all"]
    print("\n  --- degradation vs ideal CSI (all UEs) ---")
    for r in results[1:]:
        a = r["all"]
        print(f"  est_SNR {r['est_snr_db']:>4.0f} dB:  dNMSE {a['nmse_db']-ideal['nmse_db']:+5.2f} dB  "
              f"dSGCS {a['sgcs']-ideal['sgcs']:+.3f}  dp50 {a['loc_p50']-ideal['loc_p50']:+5.1f} m  "
              f"dp90 {a['loc_p90']-ideal['loc_p90']:+5.1f} m")

    out = args.out or os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "results", "realistic_ce_sweep.json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w") as f:
        json.dump({"ckpt": args.ckpt, "data_dir": args.data_dir, "snr_val": args.snr_val,
                   "seed": args.seed, "results": results}, f, indent=2)
    print(f"\n[saved] {out}")


if __name__ == "__main__":
    main()
