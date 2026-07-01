"""Per-condition error decomposition (the "difficulty taxonomy").

Explains WHERE our loc/recon error comes from: loads a trained checkpoint, replays
the exact held-out test split, runs inference, and breaks loc MAE + recon NMSE down
by LOS/NLOS, indoor/outdoor, distance-to-gNB, and path-gain (link-budget SNR proxy).
This turns the headline "4.58 m" into an honest hard-scene characterization (cf.
FLnet's 0.5 m in a near-bijective gridded street) and points at where to focus.

Reuses the SAME seed as training so the test split matches what the model never saw.

Run in the venv from src/:
  python exp/diag_error_breakdown.py --ckpt checkpoint/los_compare_100k/joint_los15_az170.pt \
      --data_dir data/rt_munich_64ant_100000ue_los15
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


def _fmt(name, n, err, nmse):
    """One summary row: count, loc MAE/p50/p90 (m), recon NMSE (dB)."""
    if n == 0:
        return f"  {name:<22} n=    0"
    return (f"  {name:<22} n={n:>6}  MAE {err.mean():6.1f}  p50 {np.median(err):6.1f}  "
            f"p90 {np.percentile(err,90):6.1f}  |  NMSE {10*np.log10(nmse.mean()):7.2f} dB")


def _by_quantile(label, vals, err, nmse, q=4, unit=""):
    """Bin a continuous covariate into q quantiles and report each bin."""
    edges = np.quantile(vals, np.linspace(0, 1, q + 1))
    print(f"\n[{label}]  (quantile bins)")
    for i in range(q):
        lo, hi = edges[i], edges[i + 1]
        m = (vals >= lo) & (vals <= hi if i == q - 1 else vals < hi)
        print(_fmt(f"{lo:.0f}..{hi:.0f}{unit}", int(m.sum()), err[m], nmse[m]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--seed", type=int, default=42, help="must match training seed for split")
    ap.add_argument("--snr_val", type=float, default=10.0)
    ap.add_argument("--batch_size", type=int, default=128)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(args.ckpt, map_location=device)
    cfg = ck["cfg"]
    with open(os.path.join(args.data_dir, "meta.json")) as f:
        meta = json.load(f)
    gnb_xy = np.asarray(meta["gnb_pos"][:2], np.float64)

    _, _, te = build_multitask_feeds(
        args.data_dir, angular_dft=cfg["angular_dft"],
        use_magnitude=cfg["use_magnitude"], seed=args.seed, return_flags=True)

    net = MultiTaskAE(cfg["encoded_dim"], cfg["Nc"], cfg["Nt"], backbone=cfg["backbone"],
                      use_magnitude=cfg["use_magnitude"], loc_source=cfg["loc_source"],
                      code_bits=cfg.get("code_bits"),
                      loc_fourier_features=cfg.get("loc_fourier_features", 0),
                      loc_fourier_scale=cfg.get("loc_fourier_scale", 10.0)).to(device)
    net.load_state_dict(ck["model"])
    net.eval()

    err, nmse, los, indoor, dist, gain = [], [], [], [], [], []
    loader = DataLoader(te, batch_size=args.batch_size)
    with torch.no_grad():
        for batch in loader:
            ch, xy = batch[0].to(device), batch[1].to(device)
            mag = batch[2].to(device) if cfg["use_magnitude"] else None
            flags = batch[3].numpy().astype(bool)             # (B,2) = [los, indoor]
            out = net(add_awgn(ch, args.snr_val), mag)
            nmse.append(nmse_per_sample(out["csi"], ch).cpu().numpy())
            p = denorm_xy(out["xy"].cpu().numpy(), te.xy_min, te.xy_max, te.pos_norm)
            t = denorm_xy(xy.cpu().numpy(), te.xy_min, te.xy_max, te.pos_norm)
            err.append(np.linalg.norm(p - t, axis=1))
            los.append(flags[:, 0]); indoor.append(flags[:, 1])
            dist.append(np.linalg.norm(t - gnb_xy, axis=1))
            raw = (batch[2].numpy().reshape(-1) * te.mag_std + te.mag_mean)  # log10(fro)
            gain.append(20.0 * raw)                            # 10log10||H||^2 (dB)
    err = np.concatenate(err); nmse = np.concatenate(nmse)
    los = np.concatenate(los); indoor = np.concatenate(indoor)
    dist = np.concatenate(dist); gain = np.concatenate(gain)

    print("=" * 84)
    print(f"ERROR BREAKDOWN  ckpt={os.path.basename(args.ckpt)}  ({cfg['backbone']}, "
          f"{cfg['loc_source']})  test SNR={args.snr_val} dB  n={len(err)}")
    print(f"  data={args.data_dir}")
    print("=" * 84)
    print(_fmt("ALL", len(err), err, nmse))
    print("\n[LOS / NLOS]")
    print(_fmt("LOS", int(los.sum()), err[los], nmse[los]))
    print(_fmt("NLOS", int((~los).sum()), err[~los], nmse[~los]))
    print("\n[indoor / outdoor]")
    print(_fmt("indoor", int(indoor.sum()), err[indoor], nmse[indoor]))
    print(_fmt("outdoor", int((~indoor).sum()), err[~indoor], nmse[~indoor]))
    _by_quantile("distance to gNB", dist, err, nmse, unit="m")
    _by_quantile("path gain 10log10||H||^2", gain, err, nmse, unit="dB")
    print("=" * 84)

    if args.out:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        def grp(m):
            return dict(n=int(m.sum()), mae=float(err[m].mean()) if m.any() else None,
                        p50=float(np.median(err[m])) if m.any() else None,
                        nmse_db=float(10*np.log10(nmse[m].mean())) if m.any() else None)
        with open(args.out, "w") as f:
            json.dump(dict(ckpt=args.ckpt, data_dir=args.data_dir, n=len(err),
                           snr_val=args.snr_val,
                           all=grp(np.ones_like(los)), los=grp(los), nlos=grp(~los),
                           indoor=grp(indoor), outdoor=grp(~indoor)), f, indent=2)
        print(f"json -> {args.out}")


if __name__ == "__main__":
    main()
