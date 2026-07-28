"""Sensitivity-limited coverage cut: does trimming sub-SNR UEs change the numbers?

Our pipeline models power as GRADED per-UE noise (multitask_train snr_model='linkbudget'),
not as a hard cell edge: a UE is dropped only if it has NO ray path at all (geometric
zero-power filter in sionna_rt_gen), never because it is below a receiver sensitivity.
Bandwidth, by contrast, IS a hard modeled limit. This script closes that asymmetry by
adding an OPTIONAL power-limited coverage boundary and measuring its effect.

Because the stored channels keep absolute path gain (normalize_cfr=False), a sensitivity
cut is pure POST-PROCESSING -- no dataset regeneration. For each threshold `s` we:
  1. assign every UE a physical link-budget SNR  SNR_i = offset + 20*log10(||H_i||_F),
     with a SINGLE fixed offset (physical EIRP anchor) shared by every condition so the
     radio operating point is identical and only the POPULATION changes (a controlled A/B);
  2. DROP UEs with SNR_i < s  (the receiver-sensitivity cell edge);
  3. retrain the same model on the trimmed set under the SAME link-budget noise, on the
     SAME normalization box (meta.json copied unchanged -> target scaling identical, so the
     reported meters stay directly comparable across cuts);
  4. report test recon NMSE + loc MAE/p50/p90, kept fraction, and LOS fraction.

Expectation / thesis point: the tail (loc p90) improves as un-localizable far/deep-NLOS
UEs leave the set, while p50 barely moves -- confirming the headline numbers are not an
artifact of including sub-sensitivity UEs. `s = -inf` is the baseline (no cut, = current
pipeline). The offset is anchored so the FULL-set median UE sits at --snr_median_db.

Run in the venv from src/:
  python exp/exp_sensitivity_cut.py --task loc --epochs 120 \
      --data_dir data/rt_munich_64ant_100000ue_los15 \
      --snr_median_db 10 --sens_snr_db -6 0 6
  python exp/exp_sensitivity_cut.py --task joint --epochs 120
"""
import os
import sys
import json
import shutil
import argparse

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # src/ on path
from data_feed import load_rt_shards
from multitask_train import train_multitask


def _fro_log10(H):
    """Per-UE log10 Frobenius norm (matches normalize_csi's log_mag side-info exactly)."""
    M = H.shape[0]
    fro = np.linalg.norm(H.reshape(M, -1), axis=1)
    return np.log10(fro + 1e-12)


def _write_filtered(src_dir, dst_dir, keep, H, xy, los, indoor):
    """Write the kept UEs as a single shard + copy meta.json UNCHANGED (same norm box)."""
    if os.path.isdir(dst_dir):
        shutil.rmtree(dst_dir)
    os.makedirs(dst_dir, exist_ok=True)
    np.savez(os.path.join(dst_dir, "shard_000.npz"),
             H=H[keep].astype(np.complex64), xy=xy[keep].astype(np.float32),
             los=los[keep], indoor=indoor[keep])
    shutil.copyfile(os.path.join(src_dir, "meta.json"),
                    os.path.join(dst_dir, "meta.json"))


def _row(name, t, n, los_frac):
    return (f"{name:<22}{n:>9d}{los_frac*100:>9.1f}{t['nmse_db']:>10.2f}"
            f"{t['loc_mae_m']:>10.1f}{t['loc_p50_m']:>10.1f}{t['loc_p90_m']:>10.1f}")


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
    ap.add_argument("--split_mode", default="geographic", choices=["random", "geographic"],
                    help="geographic = honest spatial generalization (thesis default for loc)")
    ap.add_argument("--snr_median_db", type=float, default=10.0,
                    help="FULL-set median UE SNR that fixes the shared link-budget offset")
    ap.add_argument("--noise_figure_db", type=float, default=7.0)
    ap.add_argument("--snr_clip", type=float, nargs=2, default=[-10.0, 40.0])
    ap.add_argument("--sens_snr_db", type=float, nargs="+", default=[-6.0, 0.0, 6.0],
                    help="receiver-sensitivity thresholds (dB); baseline (no cut) always added")
    ap.add_argument("--out_dir", default="results/sensitivity_cut")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    ckpt_dir = os.path.join("checkpoint", "sensitivity_cut")
    os.makedirs(ckpt_dir, exist_ok=True)
    work_root = os.path.join("data", "_sens_cut_tmp")

    # ---- load once, define the SHARED physical operating point -----------------
    H, xy, los, indoor, meta = load_rt_shards(args.data_dir)
    if los.ndim > 1:                              # tolerate (M,G) multi-gNB los -> gNB0
        los = los[:, 0]
    gain_db = 20.0 * _fro_log10(H)                # 10log10||H||^2 per UE (dB)
    bw = float(meta["bandwidth"])
    nfloor = -174.0 + 10.0 * np.log10(bw) + args.noise_figure_db
    # fixed offset anchored on the FULL-set median (shared by every cut condition):
    offset_db = float(args.snr_median_db - np.median(gain_db))
    eirp_dbm = offset_db + nfloor                 # implied physical EIRP for this anchor
    snr = np.clip(offset_db + gain_db, args.snr_clip[0], args.snr_clip[1])
    print("=" * 84)
    print(f"SENSITIVITY-CUT SWEEP  data={args.data_dir}  N={len(H)}  fc={float(meta['fc'])/1e9:.2f}GHz")
    print(f"noise floor = -174 + 10log10({bw:.0f}) + {args.noise_figure_db:.0f} = {nfloor:.1f} dBm")
    print(f"anchor: full-set median UE -> {args.snr_median_db:g} dB  =>  fixed offset "
          f"{offset_db:.1f} dB  (implied EIRP {eirp_dbm:.1f} dBm)")
    print(f"per-UE SNR: p10={np.percentile(snr,10):.1f} med={np.median(snr):.1f} "
          f"p90={np.percentile(snr,90):.1f} dB")
    print("=" * 84, flush=True)

    common = dict(task=args.task, epochs=args.epochs, warmup_epochs=args.warmup_epochs,
                  backbone=args.backbone, encoded_dim=args.encoded_dim,
                  batch_size=args.batch_size, lr=args.lr, seed=args.seed,
                  split_mode=args.split_mode, snr_model="linkbudget",
                  snr_clip=tuple(args.snr_clip), noise_figure_db=args.noise_figure_db,
                  # fixed PHYSICAL anchor => identical noise op-point across all cuts:
                  tx_power_dbm=eirp_dbm, noise_floor_dbm=nfloor)

    # baseline (no cut) first, then each sensitivity threshold ascending
    conditions = [("baseline", -np.inf)] + [(f"cut>={s:g}dB", s)
                                            for s in sorted(args.sens_snr_db)]
    rows, results = [], {}
    for name, s in conditions:
        keep = (offset_db + gain_db) >= s if np.isfinite(s) else np.ones(len(H), bool)
        n_keep = int(keep.sum())
        los_frac = float(los[keep].mean()) if n_keep else 0.0
        print("\n" + "=" * 84 + f"\n[{name}]  keep {n_keep}/{len(H)} "
              f"({100*n_keep/len(H):.1f}%)  LOS {100*los_frac:.1f}%\n" + "=" * 84, flush=True)
        if n_keep < 500:
            print(f"  SKIP: only {n_keep} UEs survive the cut (too few to train).")
            continue
        # Windows-safe slug (no '>=', '.', '-' -> illegal/awkward in filenames)
        safe = name.replace(">=", "ge").replace(".", "p").replace("-", "m")
        dst = os.path.join(work_root, safe)
        _write_filtered(args.data_dir, dst, keep, H, xy, los, indoor)
        r = train_multitask(data_dir=dst, snr_median_db=args.snr_median_db,
                            save_path=os.path.join(ckpt_dir, f"{args.task}_{safe}.pt"),
                            **common)
        rows.append(_row(name, r["test"], n_keep, los_frac))
        results[name] = dict(sens_snr_db=(None if not np.isfinite(s) else s),
                             n_keep=n_keep, los_frac=los_frac, test=r["test"])

    # ---- summary ---------------------------------------------------------------
    print("\n" + "=" * 84)
    print(f"SENSITIVITY-CUT SUMMARY  ({args.backbone}, task={args.task}, "
          f"{args.split_mode} split, {args.epochs} ep)")
    print("=" * 84)
    print(f"{'regime':<22}{'N':>9}{'LOS%':>9}{'NMSE(dB)':>10}"
          f"{'MAE':>10}{'p50':>10}{'p90':>10}")
    for r in rows:
        print(r)
    print("-" * 84)
    if "baseline" in results:
        b = results["baseline"]["test"]
        for name in results:
            if name == "baseline":
                continue
            t = results[name]["test"]
            print(f"{name:<22} vs baseline:  p50 {t['loc_p50_m']-b['loc_p50_m']:+.1f} m | "
                  f"p90 {t['loc_p90_m']-b['loc_p90_m']:+.1f} m | "
                  f"NMSE {t['nmse_db']-b['nmse_db']:+.2f} dB")
    print("=" * 84)

    out = os.path.join(args.out_dir, f"results_{args.task}.json")
    with open(out, "w") as f:
        json.dump(dict(config=vars(args), noise_floor_dbm=nfloor, offset_db=offset_db,
                       implied_eirp_dbm=eirp_dbm, conditions=results), f, indent=2)
    print(f"results -> {out}")
    # tidy the temp datasets (checkpoints/JSON persist)
    if os.path.isdir(work_root):
        shutil.rmtree(work_root, ignore_errors=True)


if __name__ == "__main__":
    main()
