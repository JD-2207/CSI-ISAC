"""Does FLnet-style staged training recover the joint-ISAC negative transfer?

Our Finding 2: single-step joint training (recon warmup + uncertainty weighting)
HURTS localization vs a loc-only model that shares the identical encoder -- the
shared bottleneck is shaped for reconstruction and loc pays (~7 m at 10k, ~1.7 m
at 100k vs the loc-only reference). Guo et al. (TWC 2024, FLnet) avoid this with a
3-step schedule (recon -> freeze-encoder + train loc head -> low-LR joint
fine-tune) instead of single-step joint. This script runs all three on ONE dataset
so the comparison is controlled:

  loc_only       : task='loc'            (lower-error reference; recon untrained)
  joint_single   : task='joint', joint   (our current single-step approach)
  joint_staged   : task='joint', staged  (FLnet 3-step recipe)

and reports, for localization (the task that suffers):
  negative_transfer = joint_single.loc - loc_only.loc      (the gap we pay)
  recovered         = joint_single.loc - joint_staged.loc  (what staging buys)
  residual          = joint_staged.loc - loc_only.loc      (what's left to close)
plus recon NMSE for joint_single vs joint_staged (staging shouldn't hurt recon).

Run in the venv from src/ (after the GPU frees):
  python exp/exp_staged_compare.py --data_dir data/rt_munich_64ant_100000ue_los15
  python exp/exp_staged_compare.py --epochs 4 --data_dir data/rt_munich_64ant_200ue   # smoke
"""
import os
import sys
import json
import argparse

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # src/ on path
from multitask_train import train_multitask


def _row(name, t):
    return (f"{name:<24}{t['nmse_db']:>10.2f}{t['loc_mae_m']:>10.1f}"
            f"{t['loc_p50_m']:>10.1f}{t['loc_p90_m']:>10.1f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="data/rt_munich_64ant_100000ue_los15")
    ap.add_argument("--epochs", type=int, default=120)
    ap.add_argument("--warmup_epochs", type=int, default=15)
    ap.add_argument("--backbone", default="csinet", choices=["csinet", "transformer", "swin"])
    ap.add_argument("--encoded_dim", type=int, default=256)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--snr_val", type=float, default=10.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--staged_splits", type=float, nargs=3, default=[0.4, 0.2, 0.4])
    ap.add_argument("--staged_ft_lr_factor", type=float, default=0.1)
    ap.add_argument("--configs", nargs="+", default=["loc_only", "joint_single", "joint_staged"],
                    choices=["loc_only", "joint_single", "joint_staged"],
                    help="which arms to train (skip ones already obtained at identical config)")
    ap.add_argument("--out_dir", default="results/staged_compare")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    ckpt_dir = os.path.join("checkpoint", "staged_compare")
    os.makedirs(ckpt_dir, exist_ok=True)
    base = dict(data_dir=args.data_dir, epochs=args.epochs, warmup_epochs=args.warmup_epochs,
                backbone=args.backbone, encoded_dim=args.encoded_dim,
                batch_size=args.batch_size, lr=args.lr, snr_val=args.snr_val, seed=args.seed)

    all_configs = {
        "loc_only":     dict(task="loc"),
        "joint_single": dict(task="joint", training_schedule="joint"),
        "joint_staged": dict(task="joint", training_schedule="staged",
                             staged_splits=tuple(args.staged_splits),
                             staged_ft_lr_factor=args.staged_ft_lr_factor),
    }
    configs = [(n, all_configs[n]) for n in args.configs]

    results = {}
    for name, extra in configs:
        print("\n" + "=" * 78 + f"\nTRAIN {name}   ({args.data_dir})\n" + "=" * 78, flush=True)
        r = train_multitask(save_path=os.path.join(ckpt_dir, f"{name}.pt"), **base, **extra)
        results[name] = r["test"]
        with open(os.path.join(args.out_dir, "results.json"), "w") as f:
            json.dump(dict(config={**base, "staged_splits": args.staged_splits,
                                   "staged_ft_lr_factor": args.staged_ft_lr_factor},
                           results=results), f, indent=2)

    print("\n" + "=" * 78)
    print(f"STAGED-TRAINING A/B  ({args.backbone}, eta=1/{2*64*64//args.encoded_dim}, "
          f"{args.epochs} ep, test SNR={args.snr_val} dB)\n  {args.data_dir}")
    print("=" * 78)
    print(f"{'config':<24}{'NMSE(dB)':>10}{'loc MAE':>10}{'loc p50':>10}{'loc p90':>10}")
    for name, _ in configs:
        if name in results:
            print(_row(name, results[name]))

    if all(k in results for k in ("loc_only", "joint_single", "joint_staged")):
        lo, js, st = (results["loc_only"], results["joint_single"], results["joint_staged"])
        neg = js["loc_mae_m"] - lo["loc_mae_m"]
        rec = js["loc_mae_m"] - st["loc_mae_m"]
        res = st["loc_mae_m"] - lo["loc_mae_m"]
        print("-" * 78)
        print(f"negative transfer (joint_single - loc_only) = {neg:+.1f} m  "
              f"(the loc cost of single-step joint)")
        print(f"recovered by staging (single - staged)       = {rec:+.1f} m")
        print(f"residual gap (staged - loc_only)             = {res:+.1f} m")
        print(f"recon: joint_single {js['nmse_db']:.2f} dB vs joint_staged "
              f"{st['nmse_db']:.2f} dB  (staging should not hurt recon)")
        pct = (100 * rec / neg) if abs(neg) > 1e-6 else float("nan")
        print(f"=> staging recovers {pct:.0f}% of the negative-transfer gap")
    print("=" * 78)
    print(f"results -> {os.path.join(args.out_dir, 'results.json')}")


if __name__ == "__main__":
    main()
