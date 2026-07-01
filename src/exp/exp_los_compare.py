"""A/B: does a LOS-richer dataset change CSI reconstruction + localization?

Trains identical joint multi-task models (same backbone/eta/epochs/seed) on:
  - baseline  : rt_munich_64ant_10000ue       (az=235, ~0.5% LOS)
  - los15     : rt_munich_64ant_10000ue_los15 (az=170, ~17.8% LOS)
and reports test recon NMSE (dB) + localization MAE/p50/p90 (m) side by side.

Only the boresight azimuth differs between the datasets (same scene/size/config),
so differences isolate the effect of the LOS/NLOS mix -- with the caveat that the
LOS set's LOS UEs are spatially clustered (shoulder pointing), so part of any
localization gain is "LOS marks a sub-region", not purely "LOS helps". The two
sets also cover different XY extents, so absolute loc MAE is not perfectly
apples-to-apples; read it together with each set's own region size.

Run in the venv from src/:
  python exp/exp_los_compare.py                 # full run (epochs=120)
  python exp/exp_los_compare.py --epochs 2      # smoke test
"""
import os
import sys
import json
import argparse

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # src/ on path
from multitask_train import train_multitask

SET_GROUPS = {
    "10k": [("baseline_az235", "data/rt_munich_64ant_10000ue"),
            ("los15_az170",    "data/rt_munich_64ant_10000ue_los15")],
    "100k": [("baseline_az235", "data/rt_munich_64ant_100000ue"),
             ("los15_az170",    "data/rt_munich_64ant_100000ue_los15")],
}
SETS = SET_GROUPS["10k"]   # overwritten in main() from --scale


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=120)
    ap.add_argument("--warmup_epochs", type=int, default=15)
    ap.add_argument("--backbone", default="csinet", choices=["csinet", "transformer", "swin"])
    ap.add_argument("--encoded_dim", type=int, default=256)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--snr_val", type=float, default=10.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--tasks", nargs="+", default=["joint", "recon", "loc"],
                    choices=["joint", "recon", "loc"],
                    help="single-task recon/loc decompose the joint result")
    ap.add_argument("--scale", default="10k", choices=list(SET_GROUPS),
                    help="which dataset pair (10k or 100k)")
    ap.add_argument("--out_dir", default=None)
    args = ap.parse_args()

    global SETS
    SETS = SET_GROUPS[args.scale]
    if args.out_dir is None:
        args.out_dir = f"results/los_compare_{args.scale}"

    os.makedirs(args.out_dir, exist_ok=True)
    ckpt_dir = os.path.join("checkpoint", f"los_compare_{args.scale}")
    os.makedirs(ckpt_dir, exist_ok=True)   # train loop writes progress.json here before 1st ckpt
    cfg = dict(backbone=args.backbone, encoded_dim=args.encoded_dim, epochs=args.epochs,
               warmup_epochs=args.warmup_epochs, batch_size=args.batch_size, lr=args.lr,
               snr_val=args.snr_val, seed=args.seed)

    # results[task][tag] = {test, best}
    results = {t: {} for t in args.tasks}
    for task in args.tasks:
        for tag, d in SETS:
            if not os.path.isdir(d):
                print(f"!! missing dataset {d} -- skipping {task}/{tag}")
                continue
            print("\n" + "=" * 78)
            print(f"TRAIN  task={task}  {tag}   ({d})")
            print("=" * 78, flush=True)
            r = train_multitask(data_dir=d, task=task,
                                save_path=os.path.join(ckpt_dir, f"{task}_{tag}.pt"), **cfg)
            results[task][tag] = dict(data_dir=d, test=r["test"], best=r["best"])
            with open(os.path.join(args.out_dir, "results_tasks.json"), "w") as f:
                json.dump(dict(config=cfg, sets=dict(SETS), los_pct=_los_pcts(),
                               results=results), f, indent=2)

    _print_tables(results, args)
    fig_path = os.path.join(args.out_dir, "los_compare.png")
    try:
        make_figure(results, _los_pcts(), fig_path, args)
    except Exception as e:
        print(f"!! figure failed: {e}")
    print(f"\nresults -> {os.path.join(args.out_dir, 'results_tasks.json')}")


def _los_pcts():
    """{tag: LOS%} read from each dataset's meta.json (for figure/table labels)."""
    out = {}
    for tag, d in SETS:
        try:
            with open(os.path.join(d, "meta.json")) as f:
                m = json.load(f)
            out[tag] = 100.0 * m["n_los"] / max(1, m["n_kept"])
        except Exception:
            out[tag] = float("nan")
    return out


def _print_tables(results, args):
    los = _los_pcts()
    print("\n" + "=" * 78)
    print(f"LOS A/B  ({args.backbone}, eta_dim={args.encoded_dim}, {args.epochs} ep, "
          f"test SNR={args.snr_val} dB)")
    print("=" * 78)
    for task in args.tasks:
        prim = "NMSE(dB)" if task in ("joint", "recon") else ""
        print(f"\n[task={task}]  {'dataset':<16}{'NMSE(dB)':>10}{'loc MAE':>10}"
              f"{'loc p50':>10}{'loc p90':>10}")
        for tag, _ in SETS:
            if tag not in results.get(task, {}):
                continue
            t = results[task][tag]["test"]
            print(f"{'':<14}{tag:<16}{t['nmse_db']:>10.2f}{t['loc_mae_m']:>10.1f}"
                  f"{t['loc_p50_m']:>10.1f}{t['loc_p90_m']:>10.1f}")
        if all(tag in results.get(task, {}) for tag, _ in SETS):
            b = results[task]["baseline_az235"]["test"]
            l = results[task]["los15_az170"]["test"]
            print(f"{'':<14}{'delta (los15-base)':<16}{l['nmse_db']-b['nmse_db']:>+10.2f}"
                  f"{l['loc_mae_m']-b['loc_mae_m']:>+10.1f}")


def make_figure(results, los, out_path, args):
    """Grouped-bar comparison: recon NMSE (recon-only + joint) and loc MAE
    (loc-only + joint), baseline vs los15."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    tags = [t for t, _ in SETS]
    labels = [f"baseline\n(az235, {los[tags[0]]:.1f}% LOS)",
              f"los15\n(az170, {los[tags[1]]:.1f}% LOS)"]
    colors = ["tab:gray", "tab:green"]

    def grouped(ax, task_list, metric, ylabel, title, lower_better=True):
        present = [t for t in task_list if t in results and
                   all(tag in results[t] for tag in tags)]
        x = np.arange(len(present))
        w = 0.38
        for j, tag in enumerate(tags):
            vals = [results[t][tag]["test"][metric] for t in present]
            bars = ax.bar(x + (j - 0.5) * w, vals, w, label=labels[j], color=colors[j])
            ax.bar_label(bars, fmt="%.1f", fontsize=8, padding=2)
        ax.set_xticks(x); ax.set_xticklabels([t for t in present])
        ax.set_ylabel(ylabel); ax.set_title(title)
        ax.axhline(0, color="k", lw=0.6)
        ax.legend(fontsize=8)

    fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
    grouped(ax[0], ["recon", "joint"], "nmse_db", "test NMSE (dB)  lower=better",
            "CSI reconstruction")
    grouped(ax[1], ["loc", "joint"], "loc_mae_m", "test loc MAE (m)  lower=better",
            "Localization")
    fig.suptitle(f"LOS/NLOS-mix A/B: 0.5% vs ~18% LOS  "
                 f"({args.backbone}, eta=1/{2*64*64//args.encoded_dim}, {args.epochs} ep)")
    fig.tight_layout()
    fig.savefig(out_path, dpi=130)
    plt.close(fig)
    print(f"[fig] comparison -> {out_path}")


if __name__ == "__main__":
    main()
