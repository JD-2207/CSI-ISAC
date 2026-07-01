"""#1 OVERHEAD-MATCHED Pareto — DL (QAT) vs eType-II vs CS-OMP on ONE bits axis.

The headline beamforming tables (isac_findings.md section 4) compare a *continuous*
256-float DL codeword (~8192 bits) against eType-II (~232 bits) and CS — a 35x
overhead gap. This script removes that confound: every method is scored by the SAME
MU-MIMO RZF sum-rate (as % of perfect CSI), on the SAME held-out test set and the
SAME single noisy feedback realization, across a RANGE of feedback overheads, so the
question becomes "at equal bits/UE, which method wins?".

  * DL (QAT):  the 5 quantization-aware models from exp_overhead_pareto (cont,2,3,4,6
               bit). Reconstruction via the TRAINED forward, so each model's own
               sigmoid+STE quantizer is applied exactly as trained (NOT post-hoc).
               overhead = encoded_dim * code_bits  (continuous = encoded_dim*32 ref).
  * eType-II:  swept over (L beams, n_sb subbands, amp/phase bits) to span ~70..1700
               bits so it OVERLAPS the DL points. Real bit count from the codebook.
  * CS-OMP:    swept over M measurements. Plotted at 2M (real coeffs, UNQUANTIZED) =
               an OPTIMISTIC lower bound on its overhead (steel-mans the baseline).

Run from src/ in venv (GPU):
  mamba run -n venv python exp/overhead_matched_pareto.py \
      --data_dir data/rt_munich_64ant_10000ue_los15 \
      --dl_dir results/overhead_pareto/10k_los15 \
      --out_dir results/overhead_pareto/matched_10k
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data_feed import build_multitask_feeds
from beamforming_eval import to_antenna_freq, _read_meta_dims, load_model
from beamforming_baselines import (etype2_reconstruct, etype2_r16_reconstruct,
                                    cs_reconstruct, omp_complex)
from mu_mimo_eval import collect_inputs, make_noisy, sumrate_vs_snr, _to_c


# simplified Type-II configs (L, n_sb, amp_bits, phase_bits) chosen to span DL's bit range
ETYPE2_CFGS = [
    (2, 4, 3, 3), (4, 8, 3, 3), (4, 8, 4, 4), (6, 8, 4, 4),
    (8, 8, 4, 4), (8, 16, 4, 4), (12, 16, 4, 4),
]
# faithful Rel-16 eType-II configs (param_comb, N3) spanning ~90..650 bits (FD-compressed
# => more bit-efficient, so it peaks at fewer bits than the simplified codebook)
ETYPE2_R16_CFGS = [
    (3, 13), (4, 13), (5, 19), (6, 19), (8, 32), (8, 48), (8, 64),
]
# CS measurement counts. Real overhead = 2*M*cs_bits (real+imag, quantized). M chosen
# so 2*M*cs_bits spans the DL bit range. Unquantized line uses these too (plotted at 2M).
CS_MS_FAIR = [64, 128, 192, 256, 512]
CS_MS_UNQ = [128, 256, 512]


def cs_reconstruct_q(x_ad, M, K, n_bits, seed=0):
    """CS feedback with QUANTIZED measurements -> real bit budget = 2*M*n_bits.

    y = Phi x (M complex), each real/imag uniformly quantized to n_bits, OMP-recovered.
    """
    B, N = x_ad.shape
    rng = np.random.default_rng(seed)
    Phi = (rng.standard_normal((M, N)) + 1j * rng.standard_normal((M, N))) / np.sqrt(2 * M)
    Phi = Phi.astype(np.complex64)
    levels = float(2 ** n_bits - 1)
    xhat = np.zeros_like(x_ad)
    for bi in range(B):
        y = Phi @ x_ad[bi]
        parts = np.concatenate([y.real, y.imag])
        lo, hi = float(parts.min()), float(parts.max())
        def q(v):
            return np.round((v - lo) / (hi - lo + 1e-12) * levels) / levels * (hi - lo) + lo
        yq = q(y.real) + 1j * q(y.imag)
        xhat[bi] = omp_complex(Phi, yq, K)
    return xhat.astype(np.complex64)


@torch.no_grad()
def _net_af(net, noisy, mag, device, angular_dft, n_rows, n_cols, bs=256):
    """Antenna-freq recon through the TRAINED forward (applies the model's own
    sigmoid+STE codeword quantizer exactly as trained)."""
    net.eval()
    recon = []
    for i in range(0, len(noisy), bs):
        x = noisy[i:i + bs].to(device)
        m = mag[i:i + bs].to(device) if net.use_magnitude else None
        recon.append(_to_c(net(x, m)["csi"]))
    return to_antenna_freq(np.concatenate(recon), angular_dft, n_rows, n_cols)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="data/rt_munich_64ant_10000ue_los15")
    ap.add_argument("--dl_dir", default="results/overhead_pareto/10k_los15",
                    help="dir with pareto_ed256_cb{cont,2,3,4,6}.pt")
    ap.add_argument("--backbone", default="csinet")
    ap.add_argument("--K", type=int, default=4)
    ap.add_argument("--feedback_snr", type=float, default=10.0)
    ap.add_argument("--rate_snr", type=float, default=20.0)
    ap.add_argument("--n_eval", type=int, default=1000)
    ap.add_argument("--cs_K", type=int, default=40)
    ap.add_argument("--cs_bits", type=int, default=4, help="bits/real for the FAIR (quantized) CS line")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out_dir", default="results/overhead_pareto/matched_10k")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    n_rows, n_cols = _read_meta_dims(args.data_dir)

    # one continuous-model cfg to read angular_dft / use_magnitude / encoded_dim
    cont_ckpt = os.path.join(args.dl_dir, "pareto_ed256_cbcont.pt")
    _, cfg0 = load_model(cont_ckpt, device, backbone=args.backbone)
    angular_dft = cfg0.get("angular_dft", True)
    use_mag = cfg0.get("use_magnitude", True)
    encoded_dim = cfg0.get("encoded_dim", 256)

    _, _, te = build_multitask_feeds(args.data_dir, angular_dft=angular_dft,
                                     use_magnitude=use_mag, seed=args.seed)
    n_eval = min(args.n_eval, len(te))
    print(f"test UEs={len(te)} | n_eval={n_eval} | K={args.K} | feedback {args.feedback_snr:.0f} dB "
          f"| rate @ {args.rate_snr:.0f} dB | encoded_dim={encoded_dim}", flush=True)

    # ONE shared noisy realization across all methods
    X, mag, noise, sig_p = collect_inputs(te, n_eval, device, use_mag, seed=args.seed)
    noisy = make_noisy(X, noise, sig_p, args.feedback_snr)
    af_true = to_antenna_freq(_to_c(X), angular_dft, n_rows, n_cols)
    af_noisy = to_antenna_freq(_to_c(noisy), angular_dft, n_rows, n_cols)
    noisy_ad = _to_c(noisy).reshape(n_eval, -1)

    r_perf = sumrate_vs_snr(af_true, af_true, args.K, [args.rate_snr])[0]
    print(f"perfect-CSI sum-rate @ {args.rate_snr:.0f} dB = {r_perf:.3f} bits/s/Hz", flush=True)

    def frac(af_hat, m=None):
        a = af_hat if m is None else af_hat[:m]
        t = af_true if m is None else af_true[:m]
        r = sumrate_vs_snr(t, a, args.K, [args.rate_snr])[0]
        return float(r), float(r / r_perf)

    families = {"DL (QAT)": [], "Rel-16 eType-II": [], "Type-II (simpl)": [],
                f"CS-OMP ({args.cs_bits}b)": [], "CS-OMP (unquant)*": []}
    cs_fair_key = f"CS-OMP ({args.cs_bits}b)"

    # --- DL (QAT) ----------------------------------------------------------
    print("\n[DL QAT]", flush=True)
    for tag, cb in [("cbcont", None), ("cb2", 2), ("cb3", 3), ("cb4", 4), ("cb6", 6)]:
        ck = os.path.join(args.dl_dir, f"pareto_ed256_{tag}.pt")
        if not os.path.exists(ck):
            print(f"  (missing {ck}, skip)"); continue
        net, _ = load_model(ck, device, backbone=args.backbone)
        af_hat = _net_af(net, noisy, mag, device, angular_dft, n_rows, n_cols)
        bits = encoded_dim * (cb if cb else 32)
        r, fr = frac(af_hat)
        families["DL (QAT)"].append(dict(label=f"{cb}-bit" if cb else "cont(f32)",
                                         bits=bits, sumrate=r, frac=fr))
        print(f"  {('cont' if cb is None else str(cb)+'-bit'):>9} | {bits:>5} b | "
              f"{r:.3f} ({100*fr:.1f}%)", flush=True)

    # --- Rel-16 eType-II (faithful, TS 38.214 5.2.2.2.5) -------------------
    print("\n[Rel-16 eType-II faithful]", flush=True)
    for (pc, n3) in ETYPE2_R16_CFGS:
        g_r, bits = etype2_r16_reconstruct(af_noisy, n_rows, n_cols, param_comb=pc, n_sb=n3)
        r, fr = frac(g_r)
        families["Rel-16 eType-II"].append(dict(label=f"pc{pc}/N3{n3}",
                                                bits=int(bits), sumrate=r, frac=fr))
        print(f"  pc={pc} N3={n3} | {int(bits):>5} b | {r:.3f} ({100*fr:.1f}%)", flush=True)

    # --- Type-II (simplified, per-subband) --------------------------------
    print("\n[Type-II simplified]", flush=True)
    for (L, n_sb, ab, pb) in ETYPE2_CFGS:
        g_e, bits = etype2_reconstruct(af_noisy, n_rows, n_cols, L=L, n_sb=n_sb,
                                       n_amp_bits=ab, n_phase_bits=pb)
        r, fr = frac(g_e)
        families["Type-II (simpl)"].append(dict(label=f"L{L}/sb{n_sb}/{ab}+{pb}b",
                                                bits=int(bits), sumrate=r, frac=fr))
        print(f"  L={L} sb={n_sb} ap={ab}+{pb} | {int(bits):>5} b | "
              f"{r:.3f} ({100*fr:.1f}%)", flush=True)

    # --- CS-OMP: FAIR (quantized, real bits) -------------------------------
    print(f"\n[CS-OMP {args.cs_bits}-bit] (real overhead = 2*M*{args.cs_bits} bits)", flush=True)
    for M in CS_MS_FAIR:
        xhat = cs_reconstruct_q(noisy_ad, M, args.cs_K, args.cs_bits, seed=args.seed)
        cs_af = to_antenna_freq(xhat.reshape(n_eval, n_rows * n_cols, -1),
                                angular_dft, n_rows, n_cols)
        r, fr = frac(cs_af)
        bits = 2 * M * args.cs_bits
        families[cs_fair_key].append(dict(label=f"M{M}", bits=bits, sumrate=r, frac=fr))
        print(f"  M={M} | {bits:>5} b | {r:.3f} ({100*fr:.1f}%)", flush=True)

    # --- CS-OMP: UNQUANTIZED reference (optimistic lower bound on overhead) -
    print(f"\n[CS-OMP unquant] (plotted at 2M reals = optimistic lower bound)", flush=True)
    for M in CS_MS_UNQ:
        xhat, _ = cs_reconstruct(noisy_ad, M, args.cs_K, seed=args.seed)
        cs_af = to_antenna_freq(xhat.reshape(n_eval, n_rows * n_cols, -1),
                                angular_dft, n_rows, n_cols)
        r, fr = frac(cs_af)
        families["CS-OMP (unquant)*"].append(dict(label=f"M{M}", bits=2 * M, sumrate=r, frac=fr))
        print(f"  M={M} | {2*M:>5} b* | {r:.3f} ({100*fr:.1f}%)", flush=True)

    # --- matched-bit comparison summary ------------------------------------
    print("\n=== matched-overhead comparison (% of perfect CSI sum-rate) ===")
    print(f"{'~bits':>7}{'DL QAT':>12}{'Rel-16 eT2':>13}{'T2 simpl':>11}{cs_fair_key:>14}")
    for target in [256, 512, 1024, 1536]:
        def nearest(fam):
            pts = families[fam]
            if not pts: return None
            return min(pts, key=lambda p: abs(p["bits"] - target))
        d = nearest("DL (QAT)"); e16 = nearest("Rel-16 eType-II")
        e = nearest("Type-II (simpl)"); c = nearest(cs_fair_key)
        def fmt(p): return f"{100*p['frac']:.1f}%({p['bits']})" if p else "  -"
        print(f"{target:>7}{fmt(d):>12}{fmt(e16):>13}{fmt(e):>11}{fmt(c):>14}")

    out = dict(data_dir=args.data_dir, K=args.K, feedback_snr=args.feedback_snr,
               rate_snr=args.rate_snr, n_eval=n_eval, perfect_sumrate=float(r_perf),
               families=families)
    with open(os.path.join(args.out_dir, "overhead_matched.json"), "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nsaved -> {args.out_dir}/overhead_matched.json")
    _plot(families, args.rate_snr, args.K, args.out_dir)


def _plot(families, rate_snr, K, out_dir):
    try:
        import matplotlib; matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as e:
        print(f"(matplotlib unavailable: {e})"); return
    def style(fam):
        if fam.startswith("DL"): return ("C0", "o", "-")
        if fam.startswith("Rel-16"): return ("C1", "s", "-")     # faithful eType-II
        if fam.startswith("Type-II"): return ("C2", "D", "--")   # simplified Type-II
        if "unquant" in fam: return ("C3", "x", ":")
        return ("C3", "^", "--")                                 # fair (quantized) CS
    plt.figure(figsize=(6.6, 4.6))
    for fam, pts in families.items():
        if not pts: continue
        pts = sorted(pts, key=lambda p: p["bits"])
        x = [p["bits"] for p in pts]; y = [100 * p["frac"] for p in pts]
        c, mk, ls = style(fam)
        plt.plot(x, y, ls, color=c, marker=mk, markersize=5, label=fam)
    plt.axhline(100, color="k", ls=":", lw=1, label="Perfect CSI")
    plt.xscale("log")
    plt.xlabel("feedback overhead (bits/UE)")
    plt.ylabel(f"MU-MIMO sum-rate, K={K} (% of perfect CSI)")
    plt.title(f"Overhead-matched feedback Pareto (RZF @ {rate_snr:.0f} dB)")
    plt.legend(fontsize=8); plt.grid(True, alpha=0.3, which="both"); plt.tight_layout()
    p = os.path.join(out_dir, "overhead_matched.png")
    plt.savefig(p, dpi=150); plt.close()
    print(f"figure -> {p}")


if __name__ == "__main__":
    main()
