"""Classical CSI-feedback baselines for the beamforming comparison (Section 4).

Two non-learned references, scored in the SAME single-UE MRT framework as
`beamforming_eval.py` (squared cosine similarity rho -> SE = log2(1+gamma*rho)):

  * eType-II  : 3GPP Rel-16 enhanced Type-II-style codebook. Oversampled 2D-DFT
                beam grid over the UPA, wideband selection of L beams, per-subband
                amplitude + phase quantization of the beam coefficients.
  * CS-OMP    : compressive feedback -- a random Gaussian measurement y = Phi x of
                the (angular-delay sparse) channel at the same compression as the
                DL codeword, recovered at the gNB by Orthogonal Matching Pursuit.

Both consume the UE's *noisy* channel estimate (same feedback SNR the DL encoder
sees), so the comparison is "classical compression of a noisy estimate" vs
"DL denoise+compress". Run standalone (no trained model needed); pass --dl_ckpt
to overlay the DL method in one combined table/figure.

  python beamforming_baselines.py --data_dir data/rt_munich_64ant_40000ue \
      --feedback_snr 10 --L 4 --cs_samples 1500
"""
import os
import json
import argparse

import numpy as np
import torch
from torch.utils.data import DataLoader

from data_feed import build_multitask_feeds
from multitask_train import add_awgn
from beamforming_eval import (cosine_sim, to_antenna_freq, cosine_sim_persc,
                              se_curve, _read_meta_dims)


# ============================================================ eType-II codebook
def dft_beam_grid(n_rows, n_cols, o1=4, o2=4):
    """Oversampled 2D-DFT beam grid over the UPA -> (n_ant, n_beams) unit columns.

    n_beams = (n_rows*o1) * (n_cols*o2).

    ANTENNA ORDER: the flattening here is C-order over (n_rows, n_cols), i.e. the
    FIRST axis is slow. Sionna's `PlanarArray` numbers elements column-first (the
    VERTICAL index runs fastest, element i = row i%n_rows, col i//n_rows), so this
    function's `n_rows` axis is physically the array's horizontal axis and vice
    versa -- the grid is transposed relative to the physical panel. That is
    harmless while the array is SQUARE and o1 == o2, because the beam set is then
    identical and every metric downstream sums over all antennas. It becomes a real
    bug for a non-square panel or unequal oversampling: swap the axes there.
    (`exp/classical_loc_baseline.upa_elem_positions` carries the exact Sionna
    manifold and is the reference for the physical convention.)
    """
    r = np.arange(n_rows)[:, None]
    kr = np.arange(n_rows * o1)[None, :]
    Br = np.exp(1j * 2 * np.pi * r * kr / (n_rows * o1)) / np.sqrt(n_rows)   # (n_rows, n_rows*o1)
    c = np.arange(n_cols)[:, None]
    kc = np.arange(n_cols * o2)[None, :]
    Bc = np.exp(1j * 2 * np.pi * c * kc / (n_cols * o2)) / np.sqrt(n_cols)   # (n_cols, n_cols*o2)
    # Kronecker over the (row,col) antenna grid -> (n_ant, n_beams)
    B = np.einsum("ra,cb->rcab", Br, Bc).reshape(n_rows * n_cols, -1)
    return B.astype(np.complex64)


def _quantize_coeffs(coeffs, n_amp_bits, n_phase_bits):
    """Quantize complex beam coefficients: amplitude (relative to max) + phase."""
    mag = np.abs(coeffs)
    ref = mag.max(axis=-1, keepdims=True) + 1e-12
    # amplitude: uniform in [0,1] over 2^b levels (3GPP uses a non-uniform table;
    # uniform is a faithful-enough stand-in for the overhead/quality trade-off).
    amp = mag / ref
    lvl = max(1, 2 ** n_amp_bits - 1)
    amp_q = np.round(amp * lvl) / lvl
    # phase: 2^b-PSK
    pl = 2 ** n_phase_bits
    ph = np.angle(coeffs)
    ph_q = np.round(ph / (2 * np.pi / pl)) * (2 * np.pi / pl)
    return (amp_q * ref) * np.exp(1j * ph_q)


def etype2_reconstruct(g_af, n_rows, n_cols, L=4, o1=4, o2=4,
                       n_sb=8, n_amp_bits=3, n_phase_bits=3):
    """eType-II reconstruction of antenna-freq channel g_af (B, n_ant, Nf).

    Wideband beam selection (common L beams) + per-subband coefficient quantization.
    Returns (ghat_af, bits_per_ue).
    """
    B, n_ant, Nf = g_af.shape
    Bg = dft_beam_grid(n_rows, n_cols, o1, o2)            # (n_ant, n_beams)
    n_beams = Bg.shape[1]
    # project every subcarrier onto the beam grid: C[b,beam,f] = (Bg^H g)[beam,f]
    C = np.einsum("ak,Baf->Bkf", np.conj(Bg), g_af)      # (B, n_beams, Nf)
    # wideband power per beam -> select L strongest (common across subbands)
    wb_pow = (np.abs(C) ** 2).sum(axis=2)                # (B, n_beams)
    sel = np.argsort(-wb_pow, axis=1)[:, :L]             # (B, L)

    # group subcarriers into n_sb subbands
    edges = np.linspace(0, Nf, n_sb + 1).astype(int)
    ghat = np.zeros_like(g_af)
    for bi in range(B):
        beams = Bg[:, sel[bi]]                           # (n_ant, L)
        c_bi = C[bi, sel[bi], :]                         # (L, Nf)
        for s in range(n_sb):
            lo, hi = edges[s], edges[s + 1]
            if hi <= lo:
                continue
            c_sb = c_bi[:, lo:hi].mean(axis=1)           # (L,) subband-averaged coeff
            c_q = _quantize_coeffs(c_sb[None, :], n_amp_bits, n_phase_bits)[0]
            ghat[bi, :, lo:hi] = (beams @ c_q)[:, None]
    # overhead: beam selection + per-subband (amp+phase) for L beams
    bits = int(np.ceil(L * np.log2(max(2, n_beams)))
               + n_sb * L * (n_amp_bits + n_phase_bits))
    return ghat.astype(np.complex64), bits


# ===================================================== faithful Rel-16 eType-II
import math

# TS 38.214 Table 5.2.2.2.5-2: reference amplitude p1 (index k1; 0 = reserved)
_AMP1 = np.array([0.0, (1/128)**0.5, (1/8192)**0.25, 1/8, (1/2048)**0.25,
                  1/(2*math.sqrt(8)), (1/512)**0.25, 1/4, (1/128)**0.25, 1/math.sqrt(8),
                  (1/32)**0.25, 1/2, (1/8)**0.25, 1/math.sqrt(2), (1/2)**0.25, 1.0])
# TS 38.214 Table 5.2.2.2.5-3: differential amplitude p2 (index k2 = 0..7)
_AMP2 = np.array([1/(8*math.sqrt(2)), 1/8, 1/(4*math.sqrt(2)), 1/4,
                  1/(2*math.sqrt(2)), 1/2, 1/math.sqrt(2), 1.0])
# TS 38.214 Table 5.2.2.2.5-1: (L, pv, beta) for v=1 layer
_PARAMCOMB = {1: (2, 1/4, 1/4), 2: (2, 1/4, 1/2), 3: (4, 1/4, 1/4), 4: (4, 1/4, 1/2),
              5: (4, 1/4, 3/4), 6: (4, 1/2, 1/2), 7: (6, 1/4, 1/2), 8: (6, 1/4, 3/4)}


def _q_to_table(rel, table):
    """Nearest-table-value quantization (rel in [0,1]). Returns (values, indices)."""
    idx = np.abs(rel[..., None] - table).argmin(axis=-1)
    return table[idx], idx


def _ortho_groups(n_rows, n_cols, o1, o2):
    """Column indices into dft_beam_grid for each of the o1*o2 ORTHOGONAL beam groups.

    Group (q1,q2): row-DFT idx {q1+o1*a}, col-DFT idx {q2+o2*b} -> N1*N2 orthonormal beams.
    Beam flat index in dft_beam_grid = a_idx*(n_cols*o2) + b_idx.
    """
    ncb = n_cols * o2
    groups = []
    for q1 in range(o1):
        for q2 in range(o2):
            a = q1 + o1 * np.arange(n_rows)
            b = q2 + o2 * np.arange(n_cols)
            groups.append((a[:, None] * ncb + b[None, :]).ravel())   # (N1*N2,)
    return groups


def etype2_r16_reconstruct(g_af, n_rows, n_cols, o1=4, o2=4, param_comb=4,
                           n_sb=13, n_phase=16):
    """Faithful single-pol Rel-16 ENHANCED Type-II (TS 38.214 5.2.2.2.5) reconstruction.

    Pipeline (per UE): orthogonal-group L-beam selection -> per-subband beam coeffs
    (L x N3) -> frequency-domain DFT-basis compression to Mv=ceil(pv*N3) vectors ->
    strongest-coeff normalization -> K0=ceil(beta*L*Mv) nonzero bitmap -> amplitude
    (reference p1 Table-2 per beam + differential p2 Table-3 per coeff) + n_phase-PSK
    phase -> inverse FD basis -> per-subband precoder. Single-pol (gNB single-pol-V):
    the 2L polarization factor -> L. Returns (ghat_af, bits_per_ue)."""
    Bn, n_ant, Nf = g_af.shape
    L, pv, beta = _PARAMCOMB[param_comb]
    N3 = min(n_sb, Nf)
    Mv = max(1, int(math.ceil(pv * N3)))
    K0 = max(1, int(math.ceil(beta * L * Mv)))
    Bg = dft_beam_grid(n_rows, n_cols, o1, o2)
    groups = _ortho_groups(n_rows, n_cols, o1, o2)
    edges = np.linspace(0, Nf, N3 + 1).astype(int)
    t = np.arange(N3)
    Fdft = np.exp(-2j * np.pi * np.outer(t, t) / N3) / np.sqrt(N3)    # unitary DFT (N3,N3)
    ghat = np.zeros_like(g_af)
    bits_total = 0
    for bi in range(Bn):
        a = g_af[bi]
        Csb = np.zeros((n_ant, N3), complex)                          # per-subband channel
        for s in range(N3):
            lo, hi = edges[s], edges[s + 1]
            if hi > lo:
                Csb[:, s] = a[:, lo:hi].mean(axis=1)
        # orthogonal-group + L strongest beams (full-band power)
        best = None
        for idx in groups:
            Bgrp = Bg[:, idx]                                         # (n_ant, N1*N2) orthonormal
            proj = Bgrp.conj().T @ Csb                                # (N1*N2, N3)
            pw = (np.abs(proj) ** 2).sum(axis=1)
            order = np.argsort(-pw)[:L]
            cap = pw[order].sum()
            if best is None or cap > best[0]:
                best = (cap, Bgrp[:, order], proj[order])             # W1 (n_ant,L), C (L,N3)
        _, W1, C = best
        # frequency-domain compression: Mv strongest common DFT components
        Cf = C @ Fdft                                                 # (L, N3)
        fd_sel = np.argsort(-(np.abs(Cf) ** 2).sum(axis=0))[:Mv]      # (Mv,)
        coeff = Cf[:, fd_sel]                                         # (L, Mv)
        # strongest-coefficient normalization + K0 bitmap
        mag = np.abs(coeff); smax = mag.max() + 1e-12; rel = mag / smax
        keep = np.zeros(rel.size, bool)
        keep[np.argsort(-rel.ravel())[:K0]] = True
        keep = keep.reshape(rel.shape)
        # amplitude: reference p1 per beam (Table-2) + differential p2 per coeff (Table-3)
        p1_rel = rel.max(axis=1)
        p1_q, _ = _q_to_table(np.clip(p1_rel, 0, 1), _AMP1[1:])       # k1 in 1..15
        diff = rel / (p1_rel[:, None] + 1e-12)
        p2_q, _ = _q_to_table(np.clip(diff, 0, 1), _AMP2)
        amp_q = (p1_q[:, None] * p2_q) * keep
        # phase: n_phase-PSK
        ph_q = np.round(np.angle(coeff) / (2 * np.pi / n_phase)) * (2 * np.pi / n_phase)
        coeff_q = smax * amp_q * np.exp(1j * ph_q)                    # (L, Mv)
        # inverse FD basis (unitary): C_hat[l,t] = sum_m coeff_q[l,m] exp(+j2pi t m /N3)/sqrt(N3)
        Yb = np.exp(2j * np.pi * np.outer(t, fd_sel) / N3) / np.sqrt(N3)   # (N3, Mv)
        C_hat = coeff_q @ Yb.T                                        # (L, N3)
        for s in range(N3):
            lo, hi = edges[s], edges[s + 1]
            if hi > lo:
                ghat[bi, :, lo:hi] = (W1 @ C_hat[:, s])[:, None]
        # faithful-ish overhead (reported quantities, not exact UCI layout)
        Knz = int(keep.sum())
        fd_bits = (int(math.ceil(math.log2(max(1, math.comb(2 * Mv - 1, Mv - 1)))))
                   if N3 > 19 else int(math.ceil(math.log2(max(1, math.comb(N3 - 1, Mv - 1))))))
        bits_total += (int(math.ceil(math.log2(o1 * o2)))                       # rotation
                       + int(math.ceil(math.log2(max(1, math.comb(n_rows * n_cols, L)))))  # beams
                       + fd_bits + L * Mv                                       # FD sel + bitmap
                       + L * 4 + Knz * (3 + int(math.log2(n_phase))))           # k1 + (k2+phase)/NZ
    return ghat.astype(np.complex64), int(round(bits_total / Bn))


# ===================================================================== CS / OMP
def omp_complex(Phi, y, K):
    """Orthogonal Matching Pursuit. Phi: (M,N) complex, y: (M,) complex.

    Returns x_hat (N,) complex with <=K nonzeros.
    """
    M, N = Phi.shape
    x = np.zeros(N, dtype=np.complex128)
    res = y.astype(np.complex128).copy()
    idx = []
    Pc = np.conj(Phi.T)                                   # (N,M)
    for _ in range(K):
        corr = np.abs(Pc @ res)                           # (N,)
        j = int(np.argmax(corr))
        if j in idx:
            break
        idx.append(j)
        A = Phi[:, idx]                                   # (M,|idx|)
        # least squares on the active set
        sol, *_ = np.linalg.lstsq(A, y, rcond=None)
        res = y - A @ sol
        if np.linalg.norm(res) < 1e-6:
            break
    if idx:
        A = Phi[:, idx]
        sol, *_ = np.linalg.lstsq(A, y, rcond=None)
        x[idx] = sol
    return x


def cs_reconstruct(x_ang_delay, M, K, seed=0):
    """Compressive feedback of the angular-delay channel.

    x_ang_delay: (B, N) complex (vectorized angular-delay channel, sparse).
    Random Gaussian Phi (M,N); recover each sample by OMP. Returns (xhat (B,N), bits).
    """
    B, N = x_ang_delay.shape
    rng = np.random.default_rng(seed)
    Phi = (rng.standard_normal((M, N)) + 1j * rng.standard_normal((M, N))) / np.sqrt(2 * M)
    Phi = Phi.astype(np.complex64)
    xhat = np.zeros_like(x_ang_delay)
    for b in range(B):
        y = Phi @ x_ang_delay[b]
        xhat[b] = omp_complex(Phi, y, K)
    bits = M  # measurements (real bit count depends on quantization; report dim)
    return xhat.astype(np.complex64), bits


# ============================================================== shared pipeline
def _true_and_noisy(feed, feedback_snr, angular_dft, n_rows, n_cols, batch_size=256):
    """Clean + noisy CSI in BOTH angular-delay and antenna-freq domains."""
    loader = DataLoader(feed, batch_size=batch_size)
    h0_ad, hn_ad = [], []
    for batch in loader:
        ch = batch[0]
        noisy = add_awgn(ch, feedback_snr)
        a = ch.numpy(); n = noisy.numpy()
        h0_ad.append(a[:, 0] + 1j * a[:, 1])
        hn_ad.append(n[:, 0] + 1j * n[:, 1])
    h0_ad = np.concatenate(h0_ad); hn_ad = np.concatenate(hn_ad)
    h0_af = to_antenna_freq(h0_ad, angular_dft, n_rows, n_cols)
    hn_af = to_antenna_freq(hn_ad, angular_dft, n_rows, n_cols)
    return h0_ad, hn_ad, h0_af, hn_af


def _score(h0_af, ghat_af):
    """rho (wideband + per-subcarrier) of a reconstruction vs the true af channel."""
    B = h0_af.shape[0]
    rho_wb = cosine_sim(h0_af.reshape(B, h0_af.shape[1], -1),
                        ghat_af.reshape(B, ghat_af.shape[1], -1))
    rho_sc = cosine_sim_persc(h0_af, ghat_af)
    return rho_wb, rho_sc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--feedback_snr", type=float, default=10.0)
    ap.add_argument("--angular_dft", type=int, default=1)
    ap.add_argument("--seed", type=int, default=42)
    # eType-II params
    ap.add_argument("--L", type=int, default=4, help="# selected DFT beams")
    ap.add_argument("--o1", type=int, default=4); ap.add_argument("--o2", type=int, default=4)
    ap.add_argument("--n_sb", type=int, default=8, help="# subbands")
    # faithful Rel-16 eType-II (TS 38.214 5.2.2.2.5)
    ap.add_argument("--r16_param_comb", type=int, default=6, help="paramCombination (L,pv,beta)")
    ap.add_argument("--r16_n3", type=int, default=19, help="# FD units N3 for the FD compression")
    ap.add_argument("--amp_bits", type=int, default=3); ap.add_argument("--phase_bits", type=int, default=3)
    # CS params
    ap.add_argument("--cs_M", type=int, default=256, help="# random measurements (=DL codeword dim)")
    ap.add_argument("--cs_K", type=int, default=40, help="OMP sparsity")
    ap.add_argument("--cs_samples", type=int, default=1500, help="cap CS eval samples (OMP is slow)")
    ap.add_argument("--se_gammas", default="-10,-5,0,5,10,15,20,25,30")
    ap.add_argument("--out_dir", default="results/beamforming")
    ap.add_argument("--dl_ckpt", default=None, help="optional: overlay DL method")
    ap.add_argument("--dl_backbone", default="csinet")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    angular_dft = bool(args.angular_dft)
    n_rows, n_cols = _read_meta_dims(args.data_dir)
    _, _, te = build_multitask_feeds(args.data_dir, angular_dft=angular_dft,
                                     use_magnitude=True, seed=args.seed)
    print(f"test UEs={len(te)} | feedback SNR {args.feedback_snr:.0f} dB | "
          f"angular_dft={angular_dft} | UPA {n_rows}x{n_cols}")

    h0_ad, hn_ad, h0_af, hn_af = _true_and_noisy(
        te, args.feedback_snr, angular_dft, n_rows, n_cols)
    B, n_ant, Nf = h0_af.shape
    gammas = [float(x) for x in args.se_gammas.split(",")]

    results = {}   # name -> dict(rho_sc array, bits)

    # --- Perfect / Raw-noisy reference -------------------------------------
    results["Perfect CSI"] = dict(rho_sc=np.ones(B), bits=None)
    _, raw_sc = _score(h0_af, hn_af)
    results["Raw noisy (no DL)"] = dict(rho_sc=raw_sc, bits=None)

    # --- Type-II (simplified, per-subband) ---------------------------------
    print("running Type-II (simplified) ...", flush=True)
    g_e, bits_e = etype2_reconstruct(hn_af, n_rows, n_cols, L=args.L,
                                     o1=args.o1, o2=args.o2, n_sb=args.n_sb,
                                     n_amp_bits=args.amp_bits, n_phase_bits=args.phase_bits)
    _, e_sc = _score(h0_af, g_e)
    results[f"Type-II simpl (L={args.L})"] = dict(rho_sc=e_sc, bits=bits_e)

    # --- Rel-16 enhanced Type-II (faithful, TS 38.214 5.2.2.2.5) ------------
    print("running Rel-16 eType-II (faithful) ...", flush=True)
    g_r16, bits_r16 = etype2_r16_reconstruct(hn_af, n_rows, n_cols,
                                             param_comb=args.r16_param_comb, n_sb=args.r16_n3)
    _, r16_sc = _score(h0_af, g_r16)
    results[f"Rel-16 eType-II (pc{args.r16_param_comb})"] = dict(rho_sc=r16_sc, bits=bits_r16)

    # --- CS-OMP (subsampled; OMP is slow) ----------------------------------
    ncs = min(args.cs_samples, B)
    print(f"running CS-OMP on {ncs} samples (M={args.cs_M}, K={args.cs_K}) ...", flush=True)
    x_ad = hn_ad[:ncs].reshape(ncs, -1)
    xhat, bits_cs = cs_reconstruct(x_ad, args.cs_M, args.cs_K, seed=args.seed)
    ghat_cs_ad = xhat.reshape(ncs, n_ant, -1) if not angular_dft else \
        xhat.reshape(ncs, n_rows * n_cols, -1)
    ghat_cs_af = to_antenna_freq(ghat_cs_ad, angular_dft, n_rows, n_cols)
    _, cs_sc = _score(h0_af[:ncs], ghat_cs_af)
    results[f"CS-OMP (M={args.cs_M})"] = dict(rho_sc=cs_sc, bits=bits_cs)

    # --- optional DL overlay -----------------------------------------------
    if args.dl_ckpt:
        from beamforming_eval import load_model, collect_rho
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        net, cfg = load_model(args.dl_ckpt, device, backbone=args.dl_backbone)
        rr = collect_rho(net, te, device, args.feedback_snr,
                         cfg.get("use_magnitude", True), angular_dft, n_rows, n_cols)
        results["DL reconstruction"] = dict(rho_sc=rr["dl_sc"], bits=None)

    # --- report ------------------------------------------------------------
    print(f"\n=== Beamforming gain @ feedback SNR {args.feedback_snr:.0f} dB "
          f"(per-subcarrier MRT) ===")
    print(f"{'method':<22}{'mean rho':>10}{'rho dB':>9}{'p10':>8}"
          f"{f'SE@{args.feedback_snr:.0f}dB':>11}{'bits':>8}")
    se_perf = se_curve(np.ones(B), [args.feedback_snr])[0]
    table = {}
    for name, d in results.items():
        rho = d["rho_sc"]
        se = se_curve(rho, [args.feedback_snr])[0]
        table[name] = dict(mean_rho=float(rho.mean()), rho_db=float(10*np.log10(rho.mean())),
                           p10=float(np.percentile(rho, 10)), se=se,
                           se_pct=float(100*se/se_perf), bits=d["bits"],
                           se_curve=se_curve(rho, gammas).tolist())
        bits_s = "-" if d["bits"] is None else str(d["bits"])
        print(f"{name:<22}{rho.mean():>10.4f}{10*np.log10(rho.mean()):>9.2f}"
              f"{np.percentile(rho,10):>8.4f}{se:>11.3f}{bits_s:>8}")

    out = dict(data_dir=args.data_dir, feedback_snr=args.feedback_snr,
               n_test=B, se_gammas=gammas, table=table)
    with open(os.path.join(args.out_dir, "baselines_results.json"), "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nsaved -> {os.path.join(args.out_dir, 'baselines_results.json')}")
    _figure(args.out_dir, table, gammas, args.feedback_snr)


def _figure(out_dir, table, gammas, fb_snr):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as e:
        print(f"(matplotlib unavailable: {e})"); return
    plt.figure(figsize=(6.2, 4.3))
    for name, d in table.items():
        plt.plot(gammas, d["se_curve"], marker="o", markersize=3, label=name)
    plt.xlabel("operating SNR $\\gamma$ (dB)"); plt.ylabel("spectral efficiency (bits/s/Hz)")
    plt.title(f"Feedback methods: MRT SE (feedback SNR {fb_snr:.0f} dB)")
    plt.legend(fontsize=8); plt.grid(True, alpha=0.3); plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "se_vs_snr_baselines.png"), dpi=150); plt.close()
    print(f"figure -> {out_dir}/se_vs_snr_baselines.png")


if __name__ == "__main__":
    main()
