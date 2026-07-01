"""Population-level LOS vs NLOS angular-delay sparsity (backs the recon claim).

The A/B showed LOS-richer data reconstructs ~1 dB better; the intuition is that
LOS channels are sparser in the angular-delay domain (single dominant path) and
thus more compressible. inspect_dataset.py showed this for one UE each; this
aggregates it over a sample of LOS and NLOS UEs.

Metric per UE: k90 = number of angular-delay coefficients holding 90% of the
energy (angular DFT over the 64 UPA ports, then delay axis as stored). Smaller =
sparser. Reports mean/median/quartiles per class + a histogram figure.

Run from src/:  python exp/diag_sparsity_stats.py --data_dir data/rt_munich_64ant_10000ue_los15
"""
import os
import sys
import glob
import argparse

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def k90(Hd):
    """#coeffs holding 90% energy of the angular-delay image of Hd (n_ant, n_taps)."""
    Ad = np.fft.fft(Hd, axis=0)                 # angular DFT over ports (shift irrelevant)
    e = np.sort((np.abs(Ad) ** 2).ravel())[::-1]
    tot = e.sum()
    if tot <= 0:
        return -1                               # degenerate / zero-power UE
    cum = np.cumsum(e) / tot
    return int(np.searchsorted(cum, 0.90) + 1)


def collect(data_dir, max_per_class=4000, seed=0):
    rng = np.random.default_rng(seed)
    los_k, nlos_k = [], []
    for s in sorted(glob.glob(os.path.join(data_dir, "shard_*.npz"))):
        d = np.load(s)
        H, los = d["H"], d["los"].astype(bool)
        for i in range(len(H)):
            if len(los_k) >= max_per_class and len(nlos_k) >= max_per_class:
                break
            k = k90(H[i])
            if k < 0:
                continue
            (los_k if los[i] else nlos_k).append(k)
        if len(los_k) >= max_per_class and len(nlos_k) >= max_per_class:
            break
    return np.array(los_k), np.array(nlos_k)


def _stats(name, k, ntot):
    if k.size == 0:
        print(f"{name:<6} n=0  (no UEs of this class)")
        return
    pct = 100.0 * np.array([k.mean(), np.median(k)]) / ntot
    print(f"{name:<6} n={k.size:>5}  mean={k.mean():6.1f} ({pct[0]:.1f}%)  "
          f"median={np.median(k):6.1f} ({pct[1]:.1f}%)  "
          f"p25={np.percentile(k,25):.0f}  p75={np.percentile(k,75):.0f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="data/rt_munich_64ant_10000ue_los15")
    ap.add_argument("--max_per_class", type=int, default=4000)
    ap.add_argument("--out", default="results/los_analysis/sparsity_hist.png")
    args = ap.parse_args()

    los_k, nlos_k = collect(args.data_dir, args.max_per_class)
    ntot = 64 * 64
    print("=" * 74)
    print(f"ANGULAR-DELAY SPARSITY (k90 of {ntot} coeffs, lower=sparser)  -  {args.data_dir}")
    print("=" * 74)
    _stats("LOS", los_k, ntot)
    _stats("NLOS", nlos_k, ntot)
    if los_k.size and nlos_k.size:
        print("-" * 74)
        print(f"LOS is sparser by {nlos_k.mean()-los_k.mean():.1f} coeffs on average "
              f"(LOS mean {los_k.mean():.1f} vs NLOS {nlos_k.mean():.1f}) "
              f"-> {100*(1-los_k.mean()/nlos_k.mean()):.0f}% fewer.")
    print("=" * 74)

    if los_k.size and nlos_k.size:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        os.makedirs(os.path.dirname(args.out), exist_ok=True)
        hi = int(np.percentile(np.concatenate([los_k, nlos_k]), 99))
        bins = np.linspace(0, hi, 40)
        fig, ax = plt.subplots(figsize=(7, 4.5))
        ax.hist(nlos_k, bins=bins, alpha=0.55, label=f"NLOS (mean {nlos_k.mean():.0f})",
                color="tab:gray", density=True)
        ax.hist(los_k, bins=bins, alpha=0.55, label=f"LOS (mean {los_k.mean():.0f})",
                color="tab:green", density=True)
        ax.axvline(los_k.mean(), color="tab:green", ls="--")
        ax.axvline(nlos_k.mean(), color="tab:gray", ls="--")
        ax.set_xlabel("k90: angular-delay coeffs holding 90% energy  (lower = sparser)")
        ax.set_ylabel("density")
        ax.set_title(f"LOS vs NLOS sparsity  -  {os.path.basename(args.data_dir)}")
        ax.legend()
        fig.tight_layout(); fig.savefig(args.out, dpi=130); plt.close(fig)
        print(f"[fig] sparsity histogram -> {args.out}")


if __name__ == "__main__":
    main()
