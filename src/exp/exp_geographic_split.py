"""#2 Spatial-leakage audit — random vs GEOGRAPHIC train/test split.

The default split is a random permutation, but with ~1 m UE spacing every test UE
has ~8 training UEs within 1-2 m, so the model can partly *interpolate* a densely
sampled channel/position field -> recon & (especially) localization look optimistic.

This trains TWO models with IDENTICAL config, differing ONLY in the split:
  * random      : rng.permutation 80/10/10 (the leaky default; reproduces §5 cont point)
  * geographic  : whole 25 m grid cells assigned to one split + a 5 m guard band, so no
                  test UE is within 5 m of any train UE (vs ~1 m under random splitting)

The gap = how much spatial leakage inflates the headline numbers. This is a HONESTY
check (it lowers the numbers); the point is a defensible generalization claim.

Run from src/ (GPU):
  mamba run -n venv python exp/exp_geographic_split.py \
      --data_dir data/rt_munich_64ant_10000ue_los15 --epochs 120 --batch_size 32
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
                loc_p90_m=float(test.get("loc_p90_m", float("nan"))),
                n_test=int(test.get("n", 0)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="data/rt_munich_64ant_10000ue_los15")
    ap.add_argument("--encoded_dim", type=int, default=256)
    ap.add_argument("--epochs", type=int, default=120)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--backbone", default="csinet")
    ap.add_argument("--block_m", type=float, default=25.0)
    ap.add_argument("--margin_m", type=float, default=5.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out_dir", default="results/geo_split/10k")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    common = dict(data_dir=args.data_dir, encoded_dim=args.encoded_dim,
                  epochs=args.epochs, batch_size=args.batch_size, backbone=args.backbone,
                  task="joint", training_schedule="joint", seed=args.seed, verbose=True)

    results = {}
    for mode in ["random", "geographic"]:
        print(f"\n{'='*70}\n=== TRAINING split_mode={mode} ===\n{'='*70}", flush=True)
        ckpt = os.path.join(args.out_dir, f"geo_{mode}.pt")
        res = train_multitask(split_mode=mode, split_block_m=args.block_m,
                              split_margin_m=args.margin_m, save_path=ckpt, **common)
        results[mode] = _row(res["test"])
        r = results[mode]
        print(f"[{mode}] TEST n={r['n_test']} | NMSE {r['nmse_db']:.2f} dB | "
              f"loc {r['loc_mae_m']:.1f} m (p50 {r['loc_p50_m']:.1f}, p90 {r['loc_p90_m']:.1f})",
              flush=True)

    rnd, geo = results["random"], results["geographic"]
    print(f"\n{'='*70}\n=== SPATIAL-LEAKAGE AUDIT (random vs geographic) ===")
    print(f"{'metric':<14}{'random':>12}{'geographic':>12}{'gap':>10}")
    print(f"{'recon NMSE dB':<14}{rnd['nmse_db']:>12.2f}{geo['nmse_db']:>12.2f}"
          f"{geo['nmse_db']-rnd['nmse_db']:>+10.2f}")
    print(f"{'loc MAE m':<14}{rnd['loc_mae_m']:>12.1f}{geo['loc_mae_m']:>12.1f}"
          f"{geo['loc_mae_m']-rnd['loc_mae_m']:>+10.1f}")
    print(f"{'loc p50 m':<14}{rnd['loc_p50_m']:>12.1f}{geo['loc_p50_m']:>12.1f}"
          f"{geo['loc_p50_m']-rnd['loc_p50_m']:>+10.1f}")
    print(f"{'loc p90 m':<14}{rnd['loc_p90_m']:>12.1f}{geo['loc_p90_m']:>12.1f}"
          f"{geo['loc_p90_m']-rnd['loc_p90_m']:>+10.1f}")

    out = dict(data_dir=args.data_dir, block_m=args.block_m, margin_m=args.margin_m,
               epochs=args.epochs, batch_size=args.batch_size, results=results)
    with open(os.path.join(args.out_dir, "geo_split.json"), "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nsaved -> {args.out_dir}/geo_split.json")


if __name__ == "__main__":
    main()
