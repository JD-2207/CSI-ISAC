"""#1b External-information prior — does a GENUINE coarse position prior (e.g. noisy GPS)
help, where the SELF-DERIVED prior of roadmap #1 (self-aided ISAC) was redundant?

The self-aided closed loop fed the model's OWN round-1 estimate back as a prior and gained
~0 (the prior carried no information the codeword lacked). FLnet's coarse-GPS-aided variant
instead fuses an EXTERNAL ~5 m prior and refines localization to sub-meter. This isolates the
difference: same prior-fusion architecture (decoder residual + loc-head input), only the prior's
INDEPENDENCE changes.

Sweeps the prior accuracy gps_sigma_m and trains a geo-split joint model at each point:
  * control          : no prior            (must reproduce the no-prior joint baseline)
  * gps_sigma_m=50..1: coarse -> fine GPS
  * gps_sigma_m=0    : perfect prior        (oracle upper bound)

Two axes:
  - LOC : the crossover sigma where CSI+prior beats BOTH CSI-alone and prior-alone = genuine
          sensor fusion (not tautology). prior-alone 2D MAE ~= 1.2533 * gps_sigma_m (Rayleigh mean).
  - RECON: does knowing position improve channel reconstruction beyond the codeword? (the novel part)

Run from src/ (GPU):
  mamba run -n venv python exp/exp_external_prior.py \
      --data_dir data/rt_munich_64ant_10000ue_los15 --epochs 120 --batch_size 32
"""
import argparse
import json
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from multitask_train import train_multitask

RAYLEIGH = math.sqrt(math.pi / 2.0)   # E[||N(0,sigma I_2)||] = sigma * sqrt(pi/2)


def _row(test, sigma_m=None):
    r = dict(nmse_db=float(test["nmse_db"]), loc_mae_m=float(test["loc_mae_m"]),
             loc_p50_m=float(test.get("loc_p50_m", float("nan"))),
             loc_p90_m=float(test.get("loc_p90_m", float("nan"))),
             n_test=int(test.get("n", 0)))
    r["gps_only_mae_m"] = (None if sigma_m is None else float(sigma_m * RAYLEIGH))
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="data/rt_munich_64ant_10000ue_los15")
    ap.add_argument("--encoded_dim", type=int, default=256)
    ap.add_argument("--epochs", type=int, default=120)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--backbone", default="csinet")
    ap.add_argument("--block_m", type=float, default=25.0)
    ap.add_argument("--margin_m", type=float, default=5.0)
    ap.add_argument("--sigmas", type=float, nargs="+", default=[0.0, 1.0, 5.0, 10.0, 20.0, 50.0],
                    help="external GPS prior accuracies (m) to sweep")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--residual", action="store_true",
                    help="residual loc-fusion: pos = prior + learned delta (lets accurate priors dominate)")
    ap.add_argument("--out_dir", default="results/external_prior/10k")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    common = dict(data_dir=args.data_dir, encoded_dim=args.encoded_dim,
                  epochs=args.epochs, batch_size=args.batch_size, backbone=args.backbone,
                  task="joint", training_schedule="joint", seed=args.seed,
                  split_mode="geographic", split_block_m=args.block_m,
                  split_margin_m=args.margin_m, verbose=True)

    arms = {}

    # control: no external prior (reproduces the honest geo-split joint baseline)
    print(f"\n{'='*70}\n=== CONTROL (no prior) ===\n{'='*70}", flush=True)
    res = train_multitask(external_prior=False,
                          save_path=os.path.join(args.out_dir, "ctrl_noprior.pt"), **common)
    arms["control"] = _row(res["test"])
    c = arms["control"]
    print(f"[control] NMSE {c['nmse_db']:.2f} dB | loc {c['loc_mae_m']:.1f} m "
          f"(p50 {c['loc_p50_m']:.1f}, p90 {c['loc_p90_m']:.1f})", flush=True)

    # external-prior sweep
    for s in args.sigmas:
        tag = f"gps{s:g}m"
        print(f"\n{'='*70}\n=== EXTERNAL PRIOR gps_sigma_m={s:g} ===\n{'='*70}", flush=True)
        res = train_multitask(external_prior=True, gps_sigma_m=s, prior_residual=args.residual,
                              save_path=os.path.join(args.out_dir, f"ext_{tag}.pt"), **common)
        arms[tag] = _row(res["test"], sigma_m=s)
        a = arms[tag]
        print(f"[{tag}] NMSE {a['nmse_db']:.2f} dB | loc {a['loc_mae_m']:.1f} m "
              f"(p50 {a['loc_p50_m']:.1f}, p90 {a['loc_p90_m']:.1f}) | "
              f"GPS-only {a['gps_only_mae_m']:.1f} m", flush=True)

    # summary table
    print(f"\n{'='*78}\n=== EXTERNAL-PRIOR SWEEP (geo split) ===")
    print(f"{'arm':<12}{'recon dB':>10}{'loc MAE':>10}{'loc p50':>10}{'loc p90':>10}"
          f"{'GPS-only':>10}{'fusion?':>10}")
    ctrl_mae = arms["control"]["loc_mae_m"]
    print(f"{'control':<12}{c['nmse_db']:>10.2f}{ctrl_mae:>10.1f}"
          f"{c['loc_p50_m']:>10.1f}{c['loc_p90_m']:>10.1f}{'-':>10}{'-':>10}")
    for s in args.sigmas:
        a = arms[f"gps{s:g}m"]
        go = a["gps_only_mae_m"]
        # genuine fusion gain: fused MAE strictly below BOTH CSI-only (control) and GPS-only
        fusion = "YES" if (a["loc_mae_m"] < ctrl_mae and a["loc_mae_m"] < go) else "no"
        print(f"{'gps'+format(s,'g')+'m':<12}{a['nmse_db']:>10.2f}{a['loc_mae_m']:>10.1f}"
              f"{a['loc_p50_m']:>10.1f}{a['loc_p90_m']:>10.1f}{go:>10.1f}{fusion:>10}")
    print(f"\nControl loc MAE = {ctrl_mae:.1f} m (CSI-only); recon = {c['nmse_db']:.2f} dB.")
    print("fusion=YES => CSI+prior beats both CSI-alone and GPS-alone (genuine independent-info gain).")

    out = dict(data_dir=args.data_dir, split="geographic", block_m=args.block_m,
               margin_m=args.margin_m, epochs=args.epochs, batch_size=args.batch_size,
               sigmas_m=args.sigmas, prior_residual=args.residual, arms=arms)
    with open(os.path.join(args.out_dir, "external_prior.json"), "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nsaved -> {args.out_dir}/external_prior.json")


if __name__ == "__main__":
    main()
