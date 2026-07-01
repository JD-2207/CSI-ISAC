"""Validate the eType-II baseline against its information-theoretic ceiling.

Proves the truncation argument of Section 4: the Type-II beamforming gain is
bounded by the L-beam CAPTURE RATIO

    eta_L = (energy of the L strongest oversampled-DFT beams) / ||h||^2,

so  rho_eType-II(L) ~= eta_L * (1 - eps_q)  (eps_q = quantization penalty).

For each UE we form the per-subcarrier spatial covariance R = sum_f h_f h_f^H,
project onto the oversampled DFT beam grid, and take the cumulative top-L energy.
In rich pure-NLOS multipath eta_L rises slowly with L (energy spread over many
beams) -> explains why Type-II underperforms. Overlays the *measured* Type-II rho
(noisy + quantized) to show it tracks eta_L offset by the quantization penalty.

CPU-only. Run in `venv`.
"""
import os
import json
import argparse

import numpy as np
import torch

from data_feed import build_multitask_feeds
from multitask_train import add_awgn
from beamforming_eval import to_antenna_freq, cosine_sim_persc, _read_meta_dims
from beamforming_baselines import dft_beam_grid, etype2_reconstruct


def capture_ratio_curve(af, B, L_list):
    """Mean orthogonal-projection capture ratio eta_L = tr(P_L R)/tr(R), L in L_list.

    af: (n, n_ant, Nf) antenna-freq.  B: (n_ant, n_beams) oversampled DFT grid.
    The beams are an OVERCOMPLETE frame, so the captured energy is the LS
    projection onto the selected L-beam subspace, P_L = B_L (B_L^H B_L)^{-1} B_L^H
    -> tr(P_L R) = tr((B_L^H B_L)^{-1} B_L^H R B_L). Summing individual |b_m^H h|^2
    instead would double-count overlapping beams (eta > 1). Beams are selected
    top-L by individual power (the Type-II heuristic).
    """
    n = af.shape[0]
    Bc = np.conj(B)
    eta = np.zeros((n, len(L_list)))
    for i in range(n):
        a = af[i]                                   # (n_ant, Nf)
        R = a @ a.conj().T                          # (n_ant, n_ant) = sum_f h_f h_f^H
        E = np.real(np.trace(R)) + 1e-12
        p = np.real(np.sum(Bc * (R @ B), axis=0))   # individual powers -> selection
        order = np.argsort(p)[::-1]
        for j, L in enumerate(L_list):
            BL = B[:, order[:L]]                     # (n_ant, L)
            M1 = BL.conj().T @ (R @ BL)              # (L, L)
            M2 = BL.conj().T @ BL                    # (L, L) frame Gram
            cap = np.real(np.trace(np.linalg.solve(M2, M1)))
            eta[i, j] = cap / E
    return eta.mean(axis=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="data/rt_munich_64ant_40000ue")
    ap.add_argument("--n_samples", type=int, default=3000)
    ap.add_argument("--L_max", type=int, default=24)
    ap.add_argument("--o1", type=int, default=4); ap.add_argument("--o2", type=int, default=4)
    ap.add_argument("--measured_L", default="2,4,8,16",
                    help="L values at which to overlay the actual Type-II rho")
    ap.add_argument("--feedback_snr", type=float, default=10.0)
    ap.add_argument("--n_sb", type=int, default=8)
    ap.add_argument("--amp_bits", type=int, default=3); ap.add_argument("--phase_bits", type=int, default=3)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out_dir", default="results/beamforming")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    n_rows, n_cols = _read_meta_dims(args.data_dir)
    _, _, te = build_multitask_feeds(args.data_dir, angular_dft=True,
                                     use_magnitude=True, seed=args.seed)
    idx = te.indices[:args.n_samples]
    X_ad = te.channel[idx]                          # (n, Nc, Nt) clean angle-delay
    af_clean = to_antenna_freq(X_ad, True, n_rows, n_cols)   # (n, n_ant, Nf)
    print(f"UEs={len(idx)} | UPA {n_rows}x{n_cols} | beams "
          f"{n_rows*args.o1}x{n_cols*args.o2}={n_rows*n_cols*args.o1*args.o2}")

    # --- theoretical ceiling: eta_L (clean, no quant, no noise) -------------
    B = dft_beam_grid(n_rows, n_cols, args.o1, args.o2)
    Ls = [int(x) for x in args.measured_L.split(",")]
    L_grid = sorted(set([1, 2, 3, 4, 6, 8, 12, 16, 24] + Ls))
    L_grid = [L for L in L_grid if L <= args.L_max]
    eta_curve = capture_ratio_curve(af_clean, B, L_grid)
    eta_at = {L: float(eta_curve[i]) for i, L in enumerate(L_grid)}

    # --- measured Type-II rho (noisy + quantized) at selected L -------------
    ch = torch.from_numpy(np.stack([X_ad.real, X_ad.imag], axis=1).astype(np.float32))
    af_noisy = to_antenna_freq(
        (lambda n: n[:, 0] + 1j * n[:, 1])(add_awgn(ch, args.feedback_snr).numpy()),
        True, n_rows, n_cols)
    measured = {}
    for L in Ls:
        g, bits = etype2_reconstruct(af_noisy, n_rows, n_cols, L=L, o1=args.o1, o2=args.o2,
                                     n_sb=args.n_sb, n_amp_bits=args.amp_bits,
                                     n_phase_bits=args.phase_bits)
        rho = cosine_sim_persc(af_clean, g).mean()
        measured[L] = dict(rho=float(rho), eta=eta_at[L],
                           quant_gap=float(eta_at[L] - rho), bits=int(bits))

    # --- report ------------------------------------------------------------
    print("\n=== eType-II: capture ceiling vs measured (feedback SNR "
          f"{args.feedback_snr:.0f} dB) ===")
    print(f"{'L':>4}{'eta_L (ceiling)':>16}{'measured rho':>14}{'quant+noise gap':>17}{'bits':>7}")
    for L in Ls:
        m = measured[L]
        print(f"{L:>4}{m['eta']:>16.4f}{m['rho']:>14.4f}{m['quant_gap']:>17.4f}{m['bits']:>7}")
    summary = "  ".join(f"eta_{L}={eta_at[L]:.3f}" for L in L_grid if L in (1, 4, 8, 16, 24))
    print(f"\n{summary}")
    print("Interpretation: in rich NLOS eta_L grows slowly -> the channel is NOT "
          "low-rank in the DFT-beam basis, capping Type-II regardless of bits.")

    out = dict(data_dir=args.data_dir, n=len(idx), L_grid=L_grid,
               eta_curve=eta_curve.tolist(), measured=measured,
               feedback_snr=args.feedback_snr)
    with open(os.path.join(args.out_dir, "etype2_capture.json"), "w") as f:
        json.dump(out, f, indent=2)

    try:
        import matplotlib; matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        plt.figure(figsize=(6.2, 4.3))
        plt.plot(L_grid, eta_curve, "k-o", markersize=3, label=r"$\eta_L$ ceiling (clean)")
        plt.plot(Ls, [measured[L]["rho"] for L in Ls], "C3-s",
                 label="measured Type-II $\\rho$ (noisy+quant)")
        plt.axhline(1.0, color="gray", ls=":", lw=0.8)
        plt.xlabel("number of selected beams $L$")
        plt.ylabel("captured energy / beamforming gain")
        plt.title("eType-II: beam-capture ceiling vs measured gain")
        plt.legend(); plt.grid(True, alpha=0.3); plt.ylim(0, 1.02); plt.tight_layout()
        plt.savefig(os.path.join(args.out_dir, "etype2_capture.png"), dpi=150); plt.close()
        print(f"figure -> {args.out_dir}/etype2_capture.png")
    except Exception as e:
        print(f"(matplotlib unavailable: {e})")
    print(f"saved -> {args.out_dir}/etype2_capture.json")


if __name__ == "__main__":
    main()
