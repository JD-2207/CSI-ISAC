"""Validate the CS-OMP baseline against compressed-sensing recovery theory.

Proves the weak-sparsity argument of Section 4. CS-OMP assumes the angle-delay
channel x = vec(H_ad) in C^N (N = n_ant*n_taps) is K-sparse and recoverable from
M random measurements. We quantify how far the RT channel is from that ideal:

  1. Sorted-coefficient decay |x_(k)|  (power-law exponent = compressibility).
  2. Best-K-term error  sigma_K(x)_2/||x||_2 = sqrt(1 - energy in top-K)  vs K;
     K90 / K99 = terms needed for 90% / 99% energy.
  3. Mutual coherence  mu(Phi)  of the Gaussian sensing matrix, and the OMP exact-
     recovery bound  K < (1 + 1/mu)/2.
  4. Measurement law  M >= C*K*log(N/K)  -> recoverable K at the used M.

If K90/K99 (what the channel needs) exceed the recoverable K (what M=256 affords),
OMP cannot recover x and rho stays low -> explains the measured CS-OMP gain.

CPU-only. Run in `venv`.
"""
import os
import json
import argparse

import numpy as np

from data_feed import build_multitask_feeds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="data/rt_munich_64ant_40000ue")
    ap.add_argument("--n_samples", type=int, default=3000)
    ap.add_argument("--cs_M", type=int, default=256, help="# random measurements used by CS-OMP")
    ap.add_argument("--C_const", type=float, default=1.0, help="constant in M>=C K log(N/K)")
    ap.add_argument("--measured_rho", type=float, default=0.518,
                    help="measured CS-OMP rho to relate to best-K-term error")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out_dir", default="results/beamforming")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    _, _, te = build_multitask_feeds(args.data_dir, angular_dft=True,
                                     use_magnitude=True, seed=args.seed)
    idx = te.indices[:args.n_samples]
    X = te.channel[idx].reshape(len(idx), -1)        # (n, N) clean angle-delay, ||x||=1
    n, N = X.shape
    print(f"UEs={n} | N={N} (angle-delay) | M={args.cs_M} (compression {args.cs_M/N:.3f})")

    # --- 1) sorted decay + 2) best-K-term error ----------------------------
    mag2 = np.abs(X) ** 2
    mag2_sorted = np.sort(mag2, axis=1)[:, ::-1]      # descending per UE
    energy = mag2_sorted.sum(axis=1, keepdims=True) + 1e-12
    cum = np.cumsum(mag2_sorted, axis=1) / energy     # cumulative energy fraction
    sigmaK = np.sqrt(np.clip(1.0 - cum, 0, None))     # best-K-term rel. error per UE
    sigmaK_mean = sigmaK.mean(axis=0)                 # (N,)
    decay_mean = np.sqrt(mag2_sorted).mean(axis=0)    # mean sorted |x_(k)|

    def K_for_energy(frac):
        thr = np.sqrt(1 - frac)
        below = np.where(sigmaK_mean <= thr)[0]
        return int(below[0] + 1) if len(below) else N
    K90, K99 = K_for_energy(0.90), K_for_energy(0.99)

    # power-law exponent fit on the decay (log-log, skip k=0)
    k = np.arange(2, min(512, N) + 1)
    p_fit = np.polyfit(np.log(k), np.log(decay_mean[1:len(k)+1] + 1e-12), 1)[0]

    # --- 3) mutual coherence of the Gaussian sensing matrix ----------------
    rng = np.random.default_rng(args.seed)
    Phi = (rng.standard_normal((args.cs_M, N)) + 1j * rng.standard_normal((args.cs_M, N)))
    Phi /= (np.linalg.norm(Phi, axis=0, keepdims=True) + 1e-12)   # unit columns
    G = np.abs(Phi.conj().T @ Phi)                    # (N,N) Gram magnitudes
    np.fill_diagonal(G, 0.0)
    mu = float(G.max())
    K_coh = int((1 + 1 / mu) / 2)                     # OMP exact-recovery bound

    # --- 4) measurement law: recoverable K at M = C K log(N/K) -------------
    def recoverable_K(M, C, N):
        for K in range(N, 0, -1):
            if M >= C * K * np.log(max(N / K, np.e)):
                return K
        return 0
    K_meas = recoverable_K(args.cs_M, args.C_const, N)

    # relate measured rho to a best-K-term-equivalent K
    err = np.sqrt(max(0.0, 1 - args.measured_rho))    # ||x-xhat||/||x|| approx
    Keq = int(np.argmin(np.abs(sigmaK_mean - err)) + 1)

    # --- report ------------------------------------------------------------
    print("\n=== CS-OMP sparsity / recoverability ===")
    print(f"best-K-term energy: K90={K90}, K99={K99} coefficients (of N={N})")
    print(f"sorted-decay power-law exponent ~ {p_fit:.2f}  "
          f"(steeper = more compressible)")
    print(f"mutual coherence mu(Phi) = {mu:.4f}  -> OMP exact-recovery bound "
          f"K < (1+1/mu)/2 = {K_coh}")
    print(f"measurement law M>=C K log(N/K): recoverable K = {K_meas} at M={args.cs_M}, C={args.C_const}")
    print(f"\nVERDICT: channel needs K99={K99} terms for 99% energy, but only "
          f"~{min(K_coh, K_meas)} are recoverable at M={args.cs_M}.")
    print(f"measured CS rho={args.measured_rho:.3f} -> error {err:.2f} ~ best-{Keq}-term "
          f"error -> OMP effectively keeps ~{Keq} of the {K99} needed terms.")

    out = dict(data_dir=args.data_dir, n=n, N=N, M=args.cs_M, K90=K90, K99=K99,
               decay_exponent=float(p_fit), mu=mu, K_coh=K_coh, K_meas=K_meas,
               measured_rho=args.measured_rho, Keq=Keq,
               sigmaK=sigmaK_mean[:512].tolist(), decay=decay_mean[:512].tolist())
    with open(os.path.join(args.out_dir, "cs_sparsity.json"), "w") as f:
        json.dump(out, f, indent=2)

    try:
        import matplotlib; matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
        kk = np.arange(1, len(sigmaK_mean) + 1)
        ax[0].loglog(kk[:512], decay_mean[:512], "C0")
        ax[0].set_xlabel("rank $k$"); ax[0].set_ylabel(r"mean $|x_{(k)}|$")
        ax[0].set_title(f"sorted-coefficient decay (exp ~ {p_fit:.2f})")
        ax[0].grid(True, which="both", alpha=0.3)

        ax[1].plot(kk[:max(K99*2, 64)], sigmaK_mean[:max(K99*2, 64)], "C0")
        for K, lab, c in [(K90, "K90", "C2"), (K99, "K99", "C3"),
                          (min(args.cs_M, N), "M", "gray")]:
            ax[1].axvline(K, color=c, ls="--", lw=1, label=f"{lab}={K}")
        ax[1].set_xlabel("K (retained coefficients)")
        ax[1].set_ylabel(r"best-K-term error $\sigma_K/\|x\|$")
        ax[1].set_title("compressibility (lower = sparser)")
        ax[1].legend(fontsize=8); ax[1].grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(args.out_dir, "cs_sparsity.png"), dpi=150); plt.close()
        print(f"figure -> {args.out_dir}/cs_sparsity.png")
    except Exception as e:
        print(f"(matplotlib unavailable: {e})")
    print(f"saved -> {args.out_dir}/cs_sparsity.json")


if __name__ == "__main__":
    main()
