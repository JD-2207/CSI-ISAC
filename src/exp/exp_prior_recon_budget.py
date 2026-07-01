"""#1b finding #3 RESOLUTION — does an external position prior help RECON when the feedback
budget is starved? (Mirrors FLnet Table VIII: position-aided CSI feedback NMSE grows as N_bit shrinks.)

Our earlier high-rate result (256-dim continuous codeword) found ZERO prior->recon gain. FLnet shows
~1.1-1.5 dB gain that GROWS as the bit budget shrinks. Hypothesis: our null is a high-rate artifact.
Here we sweep the feedback budget (code_bits => feedback = encoded_dim * code_bits bits) and, at each
budget, train WITH vs WITHOUT a fixed coarse prior, then compare recon NMSE.

  Delta_recon(budget) = NMSE(prior) - NMSE(no-prior)   (more negative = prior helps recon more)

PREDICTION: Delta ~ 0 at high budget (reproduces our null); Delta grows (prior helps) as bits drop
(reproduces FLnet). The prior uses the default decoder fusion (prior_residual is irrelevant to recon).

Run from src/ (GPU):
  mamba run -n venv python exp/exp_prior_recon_budget.py \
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
                loc_p90_m=float(test.get("loc_p90_m", float("nan"))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="data/rt_munich_64ant_10000ue_los15")
    ap.add_argument("--encoded_dim", type=int, default=256)
    ap.add_argument("--epochs", type=int, default=120)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--backbone", default="csinet")
    ap.add_argument("--block_m", type=float, default=25.0)
    ap.add_argument("--margin_m", type=float, default=5.0)
    ap.add_argument("--gps_sigma_m", type=float, default=5.0, help="fixed coarse prior accuracy (m)")
    ap.add_argument("--code_bits", type=int, nargs="+", default=[1, 2, 4],
                    help="quant bits/element to sweep (feedback bits = encoded_dim * code_bits)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out_dir", default="results/external_prior/recon_budget")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    common = dict(data_dir=args.data_dir, encoded_dim=args.encoded_dim,
                  epochs=args.epochs, batch_size=args.batch_size, backbone=args.backbone,
                  task="joint", training_schedule="joint", seed=args.seed,
                  split_mode="geographic", split_block_m=args.block_m,
                  split_margin_m=args.margin_m, verbose=True)

    budgets = {}
    for cb in args.code_bits:
        fb = args.encoded_dim * cb
        print(f"\n{'='*70}\n=== BUDGET code_bits={cb} ({fb} feedback bits) ===\n{'='*70}", flush=True)
        ctrl = train_multitask(external_prior=False, code_bits=cb,
                               save_path=os.path.join(args.out_dir, f"ctrl_cb{cb}.pt"), **common)
        pri = train_multitask(external_prior=True, gps_sigma_m=args.gps_sigma_m, code_bits=cb,
                              save_path=os.path.join(args.out_dir, f"prior_cb{cb}.pt"), **common)
        budgets[cb] = dict(feedback_bits=fb, no_prior=_row(ctrl["test"]), prior=_row(pri["test"]))
        b = budgets[cb]
        print(f"[cb={cb}|{fb}b] recon no-prior {b['no_prior']['nmse_db']:.2f} -> prior "
              f"{b['prior']['nmse_db']:.2f} dB (delta {b['prior']['nmse_db']-b['no_prior']['nmse_db']:+.2f})"
              f" | loc {b['no_prior']['loc_mae_m']:.1f} -> {b['prior']['loc_mae_m']:.1f} m", flush=True)

    print(f"\n{'='*78}\n=== PRIOR->RECON GAIN vs FEEDBACK BUDGET (geo split, gps_sigma={args.gps_sigma_m} m) ===")
    print(f"{'code_bits':>10}{'feedback b':>12}{'recon noP':>11}{'recon +P':>11}{'dRecon':>9}"
          f"{'loc noP':>9}{'loc +P':>9}")
    for cb in args.code_bits:
        b = budgets[cb]
        d = b["prior"]["nmse_db"] - b["no_prior"]["nmse_db"]
        print(f"{cb:>10}{b['feedback_bits']:>12}{b['no_prior']['nmse_db']:>11.2f}"
              f"{b['prior']['nmse_db']:>11.2f}{d:>9.2f}{b['no_prior']['loc_mae_m']:>9.1f}"
              f"{b['prior']['loc_mae_m']:>9.1f}")
    print("\ndRecon more negative as bits drop => prior helps recon at low budget (matches FLnet Table VIII).")

    out = dict(data_dir=args.data_dir, split="geographic", gps_sigma_m=args.gps_sigma_m,
               encoded_dim=args.encoded_dim, epochs=args.epochs, budgets=budgets)
    with open(os.path.join(args.out_dir, "recon_budget.json"), "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nsaved -> {args.out_dir}/recon_budget.json")


if __name__ == "__main__":
    main()
