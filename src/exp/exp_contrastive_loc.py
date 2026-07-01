"""Channel-charting / contrastive spatial loss vs the geographic-split loc gap.

diag_identifiability showed the localization floor is a REPRESENTATION-generalization
gap, not an information floor: raw channel-distance is not monotonic in spatial
distance off the training grid, and the learned code only partly fixes it (geo-split
loc 19.9 m vs 5.3 m random). The fix is a representation whose latent geometry MATCHES
physical-space geometry -> channel charting. `charting_loss` (multitask_train) adds a
scale-normalized pairwise distance-preservation term on the loc-head embedding.

This trains, on the GEOGRAPHIC split (the honest generalization test), a control
(loc_contrast_weight=0, reproduces the ~20 m baseline under the SAME code) and one or
more contrastive arms, all else identical. The gap vs control = the charting effect.
Random-split control is added once for the interpolation reference.

Run from src/ (GPU):
  python exp/exp_contrastive_loc.py --data_dir data/rt_munich_64ant_10000ue_los15 \
      --epochs 120 --batch_size 32 --weights 0.3,1.0,3.0
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from multitask_train import train_multitask


def _row(test):
    return dict(nmse_db=float(test["nmse_db"]), loc_mae_m=float(test["loc_mae_m"]),
                loc_p50_m=float(test.get("loc_p50_m", float("nan"))),
                loc_p90_m=float(test.get("loc_p90_m", float("nan"))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="data/rt_munich_64ant_10000ue_los15")
    ap.add_argument("--encoded_dim", type=int, default=256)
    ap.add_argument("--epochs", type=int, default=120)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--backbone", default="csinet")
    ap.add_argument("--weights", default="0.3,1.0,3.0",
                    help="comma list of loc_contrast_weight values for the contrastive arms")
    ap.add_argument("--mode", default="distance", choices=["distance", "triplet"],
                    help="charting loss form for the contrastive arms")
    ap.add_argument("--margin", type=float, default=0.3, help="triplet-mode margin")
    ap.add_argument("--block_m", type=float, default=25.0)
    ap.add_argument("--margin_m", type=float, default=5.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--random_ref", action="store_true",
                    help="also train a random-split control (interpolation reference)")
    ap.add_argument("--out_dir", default="results/contrastive_loc/10k")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    common = dict(data_dir=args.data_dir, encoded_dim=args.encoded_dim,
                  epochs=args.epochs, batch_size=args.batch_size, backbone=args.backbone,
                  task="joint", training_schedule="joint", seed=args.seed, verbose=True,
                  split_block_m=args.block_m, split_margin_m=args.margin_m)
    weights = [float(w) for w in args.weights.split(",") if w]

    runs = []  # (label, split_mode, contrast_weight)
    if args.random_ref:
        runs.append(("random (w=0 ref)", "random", 0.0))
    runs.append(("geographic control (w=0)", "geographic", 0.0))
    for w in weights:
        runs.append((f"geographic + {args.mode} w={w:g}", "geographic", w))

    results = {}
    for label, split, w in runs:
        print(f"\n{'='*70}\n=== {label} ===\n{'='*70}", flush=True)
        tag = f"{split}_{args.mode}_w{w:g}".replace(".", "p")
        ckpt = os.path.join(args.out_dir, f"contrast_{tag}.pt")
        res = train_multitask(split_mode=split, loc_contrast_weight=w,
                              loc_contrast_mode=args.mode, loc_contrast_margin=args.margin,
                              save_path=ckpt, **common)
        results[label] = _row(res["test"])
        r = results[label]
        print(f"[{label}] NMSE {r['nmse_db']:.2f} dB | loc {r['loc_mae_m']:.1f} m "
              f"(p50 {r['loc_p50_m']:.1f}, p90 {r['loc_p90_m']:.1f})", flush=True)

    # comparison table (vs geographic control)
    base = results.get("geographic control (w=0)")
    print(f"\n{'='*78}\n=== CONTRASTIVE vs GEOGRAPHIC CONTROL ===")
    print(f"{'arm':<30}{'NMSE dB':>9}{'loc MAE':>9}{'p50':>7}{'p90':>7}{'dMAE':>8}")
    for label, r in results.items():
        d = (r["loc_mae_m"] - base["loc_mae_m"]) if base else float("nan")
        print(f"{label:<30}{r['nmse_db']:>9.2f}{r['loc_mae_m']:>9.1f}"
              f"{r['loc_p50_m']:>7.1f}{r['loc_p90_m']:>7.1f}{d:>+8.1f}")

    out = dict(data_dir=args.data_dir, epochs=args.epochs, batch_size=args.batch_size,
               block_m=args.block_m, margin_m=args.margin_m, weights=weights,
               results=results)
    with open(os.path.join(args.out_dir, "contrastive_loc.json"), "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nsaved -> {args.out_dir}/contrastive_loc.json")


if __name__ == "__main__":
    main()
