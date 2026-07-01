"""Fixed-lambda loc-weight sweep: trace the recon<->loc Pareto, test if re-balancing
TOWARD localization beats uncertainty weighting's joint operating point.

Context (2026-06-14): the staged (FLnet) schedule pushed the joint tradeoff to the
RECON corner (NMSE -9.52 / loc 9.2 m) -- worse loc than single-step uncertainty
(-9.05 / 5.4 m). loc-only is 3.9 m, recon-only -9.57 dB. The training schedule /
loss weighting is a recon<->loc Pareto knob; here we sweep it toward loc.

Fixed weighting is  loss = lambda_rec * l_rec + l_loc  (loc weight fixed at 1).
Since l_rec (NMSE ~0.13) >> l_loc (MSE norm-coords ~1e-4), DECREASING lambda_rec
favors localization. We sweep lambda_rec across decades to bracket the Pareto;
lambda_rec -> 0 approaches loc-only, large lambda_rec approaches recon-only.

Anchors for the Pareto plot (same data/seed/config, from prior runs):
  loc_only          loc 3.9 m
  joint uncertainty -9.05 dB / 5.4 m   (the balanced reference)
  joint staged      -9.52 dB / 9.2 m   (recon corner)
  recon_only        -9.57 dB

Run in the venv from src/ (GPU):
  python exp/exp_loc_weight_sweep.py --data_dir data/rt_munich_64ant_100000ue_los15
  python exp/exp_loc_weight_sweep.py --lambdas 0.1 0.01 --epochs 4 --data_dir data/rt_munich_64ant_200ue
"""
import os
import sys
import json
import argparse

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # src/ on path
from multitask_train import train_multitask

ANCHORS = {  # same config/seed references for the Pareto (loc MAE m / NMSE dB)
    "loc_only":          {"loc_mae_m": 3.9, "nmse_db": None},
    "joint_uncertainty": {"loc_mae_m": 5.4, "nmse_db": -9.05},
    "joint_staged":      {"loc_mae_m": 9.2, "nmse_db": -9.52},
    "recon_only":        {"loc_mae_m": None, "nmse_db": -9.57},
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="data/rt_munich_64ant_100000ue_los15")
    ap.add_argument("--lambdas", type=float, nargs="+", default=[0.1, 0.01, 0.001],
                    help="lambda_rec values (recon weight); smaller = more loc-favoring")
    ap.add_argument("--epochs", type=int, default=120)
    ap.add_argument("--warmup_epochs", type=int, default=15)
    ap.add_argument("--backbone", default="csinet")
    ap.add_argument("--encoded_dim", type=int, default=256)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--snr_val", type=float, default=10.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out_dir", default="results/loc_weight_sweep")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    ckpt_dir = os.path.join("checkpoint", "loc_weight_sweep")
    os.makedirs(ckpt_dir, exist_ok=True)

    results = {}
    for lam in args.lambdas:
        tag = f"lrec_{lam:g}"
        print("\n" + "=" * 78 + f"\nTRAIN fixed weighting  lambda_rec={lam:g}  ({args.data_dir})\n" + "=" * 78,
              flush=True)
        r = train_multitask(
            data_dir=args.data_dir, task="joint", weighting="fixed", lambda_rec=lam,
            training_schedule="joint", epochs=args.epochs, warmup_epochs=args.warmup_epochs,
            backbone=args.backbone, encoded_dim=args.encoded_dim, batch_size=args.batch_size,
            lr=args.lr, snr_val=args.snr_val, seed=args.seed,
            save_path=os.path.join(ckpt_dir, f"{tag}.pt"))
        results[tag] = {"lambda_rec": lam, **r["test"]}
        with open(os.path.join(args.out_dir, "results.json"), "w") as f:
            json.dump(dict(config=vars(args), anchors=ANCHORS, results=results), f, indent=2)

    print("\n" + "=" * 78)
    print(f"LOC-WEIGHT SWEEP (fixed weighting)  {args.backbone} eta=1/{2*64*64//args.encoded_dim} "
          f"{args.epochs}ep SNR{args.snr_val:g}\n  {args.data_dir}")
    print("=" * 78)
    print(f"{'config':<22}{'lambda_rec':>11}{'NMSE(dB)':>10}{'loc MAE':>10}{'p50':>8}{'p90':>8}")
    for tag, r in results.items():
        print(f"{tag:<22}{r['lambda_rec']:>11g}{r['nmse_db']:>10.2f}{r['loc_mae_m']:>10.1f}"
              f"{r['loc_p50_m']:>8.1f}{r['loc_p90_m']:>8.1f}")
    print("-" * 78 + "\n  anchors (same config):")
    for k, a in ANCHORS.items():
        print(f"  {k:<20} NMSE {str(a['nmse_db']):>7}  loc {str(a['loc_mae_m']):>5}")
    best = min(results.values(), key=lambda r: r["loc_mae_m"])
    print("-" * 78)
    print(f"best joint loc here: {best['loc_mae_m']:.1f} m @ lambda_rec={best['lambda_rec']:g}  "
          f"(uncertainty ref 5.4 m, loc-only 3.9 m)")
    print("=" * 78)
    print(f"results -> {os.path.join(args.out_dir, 'results.json')}")


if __name__ == "__main__":
    main()
