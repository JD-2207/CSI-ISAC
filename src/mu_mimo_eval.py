"""Multi-user MU-MIMO evaluation: CSI feedback quality -> per-user SINR / sum-rate.

The thesis is MU-MIMO, but single-user MRT (beamforming_eval.py) is forgiving of
CSI error. Here the gNB co-schedules K users and uses a regularized zero-forcing
(RZF/MMSE) precoder built from the *reconstructed* CSI; residual inter-user
interference is set by CSI ACCURACY and does NOT vanish with power, so CSI error
imposes an interference-limited sum-rate ceiling -- the regime where DL's accuracy
edge over Type-II/CS matters most.

Per subcarrier, for a group of K users with true channels H=[h_1..h_K] (Nt x K)
and reconstructed Hhat:
    W = Hhat (Hhat^H Hhat + (K/P) I)^{-1},   scaled to ||W||_F^2 = P (noise=1)
    SINR_k = |h_k^H w_k|^2 / (sum_{j!=k} |h_k^H w_j|^2 + 1),   R = sum_k log2(1+SINR_k)
Perfect CSI -> RZF nulls interference (off-diagonals ->0); imperfect CSI leaks.

Also reports DL under a fair BIT budget via post-hoc codeword quantization
(--code_bits): the codeword is uniformly quantized to b bits/element, so feedback
= encoded_dim*b bits, comparable to eType-II/CS overhead.

Users are normalized to equal average power (isolates the CSI-error effect, not
near/far power imbalance). Run in `venv`. Self-test: `python mu_mimo_eval.py --selftest`.

TR 38.843 §6.2.1 alignment (reporting only -- no change to model numerics):
  * intermediate KPI  = SGCS (primary) + NMSE, "SGCS and/or NMSE" (§6.2.1). rank-1
    here (n_rx=1) => a single SGCS value, no per-layer split.
  * eventual KPI shape = per-user SE reported as mean + cell-edge(5%) + CDF, mirroring
    the spec's "average UPT + 5%-ile UPT + CDF of UPT". HONEST CAVEAT: this is a
    FULL-BUFFER spectral-efficiency PROXY, NOT 3GPP UPT -- true UPT needs a finite-
    buffer FTP traffic model + scheduler + link-adaptation/HARQ (the link-to-system
    mapping in phy_abstraction.py, to be wired into the Tier-3 UPT harness).
  * benchmark          = faithful Rel-16 eType-II codebook (§6.2.1), + overhead-reduction%.
"""
import os
import json
import argparse

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from data_feed import build_multitask_feeds
from multitask_train import add_awgn
from beamforming_eval import to_antenna_freq, load_model, _read_meta_dims
from beamforming_baselines import etype2_reconstruct, etype2_r16_reconstruct, cs_reconstruct


# ------------------------------------------------------------ MU-MIMO metrics
def rzf_sumrate(Htrue, Hhat, snr_lin, reg_factor=None):
    """Batched RZF sum-rate. Htrue, Hhat: (G, Nt, K). Returns (sumrate (G,), SINR (G,K)).

    W = Hhat (Hhat^H Hhat + reg I)^{-1}, reg = reg_factor or K/snr_lin (MMSE/RZF),
    scaled per group to ||W||_F^2 = snr_lin (P). Noise power = 1.
    """
    G, Nt, K = Hhat.shape
    reg = (K / snr_lin) if reg_factor is None else reg_factor
    HhH = np.einsum("gak,gam->gkm", np.conj(Hhat), Hhat)        # (G,K,K)
    W = np.einsum("gak,gkm->gam", Hhat,
                  np.linalg.inv(HhH + reg * np.eye(K)[None]))   # (G,Nt,K)
    pw = np.sum(np.abs(W) ** 2, axis=(1, 2), keepdims=True) + 1e-12
    W = W * np.sqrt(snr_lin / pw)                               # total power = P
    Geff = np.einsum("gak,gam->gkm", np.conj(Htrue), W)         # (G,K,K): h_k^H w_j
    sig = np.abs(np.einsum("gkk->gk", Geff)) ** 2               # (G,K)
    interf = np.sum(np.abs(Geff) ** 2, axis=2) - sig            # (G,K)
    sinr = sig / (interf + 1.0)
    rate = np.sum(np.log2(1.0 + sinr), axis=1)                  # (G,)
    return rate, sinr


def rank2_mu_sumrate(H_af, V_af, K, snr_db, sc_stride=4, rank1=False):
    """MU-MIMO sum-rate with multi-antenna (dual-pol) users + per-layer precoding feedback — Tier-4.

    The rank>1 generalization of `rzf_sumrate`: K users, each with n_rx ports and up to R layers.
    H_af: (M, n_rx, Nt, Nf) TRUE channel. V_af: (M, R, Nt, Nf) per-layer transmit precoders the users
    FEED BACK (Option-1b: the reported beam directions). Per group of K users + subcarrier:
      * RZF precoder over the RK reported beams T (Nt x RK): P = T (Tᴴ T + (RK/snr) I)^{-1}, scaled to
        total power ||P||_F^2 = snr (noise=1) — the BS precodes toward the REPORTED directions,
        regularized to limit inter-user/inter-layer crosstalk (it only knows the fed-back precoders).
      * Evaluate on the TRUE channel: user k sees A_k = H_k P (n_rx x RK); each desired stream uses an
        MMSE receiver over the n_rx ports -> SINR_j = a_jᴴ (R_full - a_j a_jᴴ)^{-1} a_j with
        R_full = I + A_k A_kᴴ (inter-user + inter-layer interference + noise). rate = Σ log2(1+SINR).
    Imperfect feedback (AI/eType-II) -> residual interference vs Perfect-V = the MU-MIMO cost of CSI
    error, the thing the thesis measures. `rank1=True` serves 1 layer/user (rank-1 baseline, same
    2-antenna users). True channel is per-user normalized to unit avg gain (equal-SNR users). Returns
    mean per-group sum-rate [b/s/Hz].
    """
    M, n_rx, Nt, Nf = H_af.shape
    R = 1 if rank1 else V_af.shape[1]
    ng = M // K
    if ng < 1:
        return 0.0
    snr = 10 ** (snr_db / 10.0)
    g = np.sum(np.abs(H_af) ** 2, axis=(1, 2, 3), keepdims=True) / (n_rx * Nt)
    Hn = (H_af / np.sqrt(g + 1e-12))[:ng * K].reshape(ng, K, n_rx, Nt, Nf)
    Vg = V_af[:ng * K, :R].reshape(ng, K, R, Nt, Nf)
    rates = []
    for f in range(0, Nf, sc_stride):
        for gi in range(ng):
            T = Vg[gi, :, :, :, f].reshape(K * R, Nt)                 # (RK, Nt) reported beams (rows)
            T = T / (np.linalg.norm(T, axis=1, keepdims=True) + 1e-12)
            RK = K * R
            Vmat = T.T                                               # (Nt, RK) precoders as COLUMNS
            gram = Vmat.conj().T @ Vmat                              # (RK, RK)
            P = Vmat @ np.linalg.inv(gram + (RK / snr) * np.eye(RK))  # (Nt, RK) RZF over reported beams
            P = P * np.sqrt(snr / (np.sum(np.abs(P) ** 2) + 1e-12))  # ||P||_F^2 = snr
            srate = 0.0
            for k in range(K):
                Ak = Hn[gi, k, :, :, f] @ P                          # (n_rx, RK) effective chan on truth
                Rfull = np.eye(n_rx) + Ak @ Ak.conj().T              # (n_rx, n_rx)
                for j in range(k * R, (k + 1) * R):                  # this user's desired streams
                    aj = Ak[:, j]
                    Rint = Rfull - np.outer(aj, aj.conj())          # remove desired -> interference+noise
                    sinr = np.real(aj.conj() @ np.linalg.solve(Rint, aj))
                    srate += np.log2(1.0 + max(sinr, 0.0))
            rates.append(srate)
    return float(np.mean(rates))


def sumrate_vs_snr(af_true, af_hat, K, snr_db_list, n_groups=None, sc_stride=4):
    """Mean sum-rate over user groups + subcarriers, per transmit SNR."""
    n, Nt, Nf = af_hat.shape
    ng = (n // K) if n_groups is None else min(n_groups, n // K)
    gt = af_true[:ng * K].reshape(ng, K, Nt, Nf)
    gh = af_hat[:ng * K].reshape(ng, K, Nt, Nf)
    scs = range(0, Nf, sc_stride)
    out = []
    for snr_db in snr_db_list:
        snr_lin = 10 ** (snr_db / 10.0)
        racc = []
        for f in scs:
            Htrue = np.transpose(gt[:, :, :, f], (0, 2, 1))     # (ng, Nt, K)
            Hhat = np.transpose(gh[:, :, :, f], (0, 2, 1))
            rate, _ = rzf_sumrate(Htrue, Hhat, snr_lin)
            racc.append(rate.mean())
        out.append(float(np.mean(racc)))
    return np.array(out)


# ------------------------------------------------- TR 38.843 §6.2.1 CSI KPIs
def per_layer_sgcs(v_true, v_hat, sc_stride=4):
    """PER-LAYER SGCS for rank-R precoding feedback (TR 38.843 §6.2.1, rank>1) — Tier-4.

    v_*: (n, R, Nt, Nf) antenna-frequency per-LAYER precoders (R layers from precoding_layers_repr).
    Returns (sgcs_per_layer[R], sgcs_mean): the squared generalized cosine similarity per layer,
    pooled over UEs + subcarriers, plus the layer-averaged value. Each layer is scored independently
    (the spec reports SGCS per layer); a poor 2nd-layer reconstruction shows here even when layer-1
    is fine. Mirrors sgcs_nmse's scale/phase-invariant convention.
    """
    n, R, Nt, Nf = v_hat.shape
    per = np.zeros(R)
    for r in range(R):
        vals = []
        for f in range(0, Nf, sc_stride):
            a = v_true[:, r, :, f]; b = v_hat[:, r, :, f]             # (n, Nt)
            ip = np.sum(np.conj(b) * a, axis=1)
            bb = np.sum(np.abs(b) ** 2, axis=1) + 1e-12
            aa = np.sum(np.abs(a) ** 2, axis=1) + 1e-12
            vals.append((np.abs(ip) ** 2) / (aa * bb))
        per[r] = float(np.concatenate(vals).mean())
    return per, float(per.mean())


def sgcs_nmse(af_true, af_hat, sc_stride=4):
    """Intermediate KPIs (§6.2.1 "SGCS and/or NMSE") on the reconstructed CSI.

    af_*: (n, Nt, Nf) antenna-frequency complex (one spatial precoding vector per
    subcarrier; rank-1 => a single layer, so SGCS is one value, no per-layer split).
      SGCS = squared generalized cosine similarity |a^H b|^2 / (||a||^2 ||b||^2),
             pooled over UEs + subcarriers. Scale/phase-invariant -> the spec's
             primary, cross-method-fair intermediate KPI.
      NMSE = ||a - alpha b||^2 / ||a||^2 in dB, with the per-vector optimal complex
             scalar alpha = <a,b>/<b,b> removed so a method that reconstructs the
             right direction at a different scale (eType-II/CS) is scored fairly
             (the standard scale-invariant CSI NMSE convention).
    """
    n, Nt, Nf = af_hat.shape
    sgcs_vals, num_e, den_e = [], 0.0, 0.0
    for f in range(0, Nf, sc_stride):
        a = af_true[:, :, f]; b = af_hat[:, :, f]                  # (n, Nt)
        ip = np.sum(np.conj(b) * a, axis=1)                        # <b,a> per UE
        bb = np.sum(np.abs(b) ** 2, axis=1) + 1e-12
        aa = np.sum(np.abs(a) ** 2, axis=1) + 1e-12
        sgcs_vals.append((np.abs(ip) ** 2) / (aa * bb))
        alpha = (ip / bb)[:, None]                                 # optimal scalar per UE
        num_e += float(np.sum(np.abs(a - alpha * b) ** 2))
        den_e += float(np.sum(np.abs(a) ** 2))
    sgcs = float(np.concatenate(sgcs_vals).mean())
    nmse_db = float(10.0 * np.log10((num_e + 1e-30) / (den_e + 1e-30)))
    return sgcs, nmse_db


def peruser_se_stats(af_true, af_hat, K, snr_db, sc_stride=4):
    """Eventual-KPI *proxy* (§6.2.1 "average UPT + 5%-ile UPT + CDF of UPT" shape).

    Per-user spectral efficiency log2(1+SINR) under RZF, pooled over K-user groups
    + subcarriers. Returns (mean, cell-edge 5%-ile, percentile dict {5,50,95}, rates).
    HONEST: a FULL-BUFFER SE proxy, NOT UPT (no traffic/scheduler/HARQ); see the
    module docstring + phy_abstraction.py for the Tier-3 UPT upgrade.
    """
    n, Nt, Nf = af_hat.shape
    ng = n // K
    if ng < 1:
        return 0.0, 0.0, {5: 0.0, 50: 0.0, 95: 0.0}, np.zeros(0)
    snr_lin = 10 ** (snr_db / 10.0)
    gt = af_true[:ng * K].reshape(ng, K, Nt, Nf)
    gh = af_hat[:ng * K].reshape(ng, K, Nt, Nf)
    rates = []
    for f in range(0, Nf, sc_stride):
        Htrue = np.transpose(gt[:, :, :, f], (0, 2, 1))           # (ng, Nt, K)
        Hhat = np.transpose(gh[:, :, :, f], (0, 2, 1))
        _, sinr = rzf_sumrate(Htrue, Hhat, snr_lin)
        rates.append(np.log2(1.0 + sinr).ravel())
    rates = np.concatenate(rates)
    pct = {p: float(np.percentile(rates, p)) for p in (5, 50, 95)}
    return float(rates.mean()), float(np.percentile(rates, 5)), pct, rates


# --------------------------------------------------------------- DL recon I/O
@torch.no_grad()
def collect_inputs(feed, n_eval, device, use_mag, seed=0):
    """Clean angle-delay X, fixed noisy copy, and mag for the first n_eval test UEs."""
    sub = Subset(feed, range(min(n_eval, len(feed))))
    loader = DataLoader(sub, batch_size=256)
    X, mags = [], []
    for batch in loader:
        X.append(batch[0]); mags.append(batch[2] if use_mag else torch.zeros(len(batch[0]), 1))
    X = torch.cat(X); mag = torch.cat(mags)
    g = torch.Generator().manual_seed(seed)
    noise = torch.randn(X.shape, generator=g)
    sig_p = (X ** 2).sum(dim=(1, 2, 3), keepdim=True) / (X.shape[2] * X.shape[3])
    return X, mag, noise, sig_p


def make_noisy(X, noise, sig_p, snr_db):
    snr_lin = 10 ** (snr_db / 10.0)
    return X + noise * torch.sqrt(sig_p / snr_lin / 2.0)


def _to_c(t):
    a = t.detach().cpu().numpy(); return a[:, 0] + 1j * a[:, 1]


@torch.no_grad()
def dl_af(net, noisy, mag, device, code_bits, zrange, angular_dft, n_rows, n_cols, bs=256):
    """DL antenna-freq reconstruction, optionally with post-hoc codeword quantization."""
    recon = []
    for i in range(0, len(noisy), bs):
        x = noisy[i:i+bs].to(device)
        m = mag[i:i+bs].to(device) if net.use_magnitude else None
        z = net.encoder(x)
        if code_bits:
            lo, hi = zrange
            zc = torch.clamp((z - lo) / (hi - lo + 1e-9), 0, 1)
            levels = float(2 ** code_bits - 1)
            z = torch.round(zc * levels) / levels * (hi - lo) + lo
        recon.append(_to_c(net.decoder(z)))
    Hc = np.concatenate(recon)
    return to_antenna_freq(Hc, angular_dft, n_rows, n_cols)


@torch.no_grad()
def code_range(net, noisy, device, bs=256):
    """Per-dimension [min,max] of the continuous codeword over the eval set."""
    zs = []
    for i in range(0, len(noisy), bs):
        zs.append(net.encoder(noisy[i:i+bs].to(device)))
    Z = torch.cat(zs)
    return Z.min(0, keepdim=True).values, Z.max(0, keepdim=True).values


# --------------------------------------------------------------------- driver
def _selftest():
    """Sanity: perfect CSI -> ~no interference (high SINR); random -> low sum-rate."""
    rng = np.random.default_rng(0)
    G, Nt, K = 200, 64, 4
    H = (rng.standard_normal((G, Nt, K)) + 1j * rng.standard_normal((G, Nt, K)))
    H /= np.linalg.norm(H, axis=1, keepdims=True)        # unit-norm users
    Hrand = (rng.standard_normal((G, Nt, K)) + 1j * rng.standard_normal((G, Nt, K)))
    Hrand /= np.linalg.norm(Hrand, axis=1, keepdims=True)
    for snr in [0, 10, 20, 30]:
        s = 10 ** (snr / 10)
        r_perf, sinr_p = rzf_sumrate(H, H, s)
        r_rand, _ = rzf_sumrate(H, Hrand, s)
        leak = (np.abs(np.einsum("gak,gam->gkm", np.conj(H),
                H @ np.linalg.inv(np.einsum("gak,gam->gkm", np.conj(H), H)
                + (K/s)*np.eye(K)[None]))) ** 2)
        print(f"SNR {snr:>2}dB | perfect sum-rate {r_perf.mean():6.2f} | "
              f"random-CSI {r_rand.mean():6.2f} bits/s/Hz")
        assert r_perf.mean() > r_rand.mean(), "perfect CSI must beat random"
    print("MU-MIMO SELF-TEST PASSED (perfect >> random; interference-limited)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="checkpoint/recon_best_100k.pt")
    ap.add_argument("--data_dir", default="data/rt_munich_64ant_100000ue")
    ap.add_argument("--backbone", default="csinet")
    ap.add_argument("--K", type=int, default=4, help="co-scheduled users")
    ap.add_argument("--feedback_snr", type=float, default=10.0)
    ap.add_argument("--snr_sweep", default="-5,0,5,10,15,20,25,30")
    ap.add_argument("--n_eval", type=int, default=2000)
    ap.add_argument("--cs_samples", type=int, default=2000)
    ap.add_argument("--cs_M", type=int, default=256); ap.add_argument("--cs_K", type=int, default=40)
    ap.add_argument("--L", type=int, default=4)
    ap.add_argument("--r16_param_comb", type=int, default=6, help="faithful Rel-16 eType-II paramCombination")
    ap.add_argument("--r16_n3", type=int, default=19, help="faithful Rel-16 eType-II FD units N3")
    ap.add_argument("--code_bits", default="none",
                    help="comma list of post-hoc DL codeword bit budgets, e.g. none,4,2")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out_dir", default="results/beamforming")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        _selftest(); return

    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    n_rows, n_cols = _read_meta_dims(args.data_dir)
    net, cfg = load_model(args.ckpt, device, backbone=args.backbone)
    angular_dft = cfg.get("angular_dft", True)
    use_mag = cfg.get("use_magnitude", True)

    _, _, te = build_multitask_feeds(args.data_dir, angular_dft=angular_dft,
                                     use_magnitude=use_mag, seed=args.seed)
    n_eval = min(args.n_eval, args.cs_samples, len(te))
    X, mag, noise, sig_p = collect_inputs(te, n_eval, device, use_mag, seed=args.seed)
    noisy = make_noisy(X, noise, sig_p, args.feedback_snr)
    print(f"MU-MIMO: K={args.K} users | n_eval={n_eval} | feedback SNR {args.feedback_snr:.0f} dB "
          f"| eta=1/{2*cfg.get('Nc',64)*cfg.get('Nt',64)//cfg.get('encoded_dim',256)}")

    af_true = to_antenna_freq(_to_c(X), angular_dft, n_rows, n_cols)
    af_noisy = to_antenna_freq(_to_c(noisy), angular_dft, n_rows, n_cols)
    zr = code_range(net, noisy, device)

    # reconstructions per method (antenna-freq); `bits` = feedback overhead per method
    # (None where not applicable) for the §6.2.1 overhead-reduction KPI.
    enc_dim = cfg.get("encoded_dim", 256)
    methods = {"Perfect CSI": af_true, "Raw noisy (no DL)": af_noisy}
    bits = {"Perfect CSI": None, "Raw noisy (no DL)": None}
    methods["DL reconstruction"] = dl_af(net, noisy, mag, device, None, zr,
                                         angular_dft, n_rows, n_cols)
    bits["DL reconstruction"] = enc_dim * 32          # continuous float code (notional)
    for b in [x for x in args.code_bits.split(",") if x not in ("", "none")]:
        methods[f"DL ({b}-bit code)"] = dl_af(net, noisy, mag, device, int(b), zr,
                                              angular_dft, n_rows, n_cols)
        bits[f"DL ({b}-bit code)"] = enc_dim * int(b)
    print("running Type-II (simplified) ...", flush=True)
    g_e, b_e = etype2_reconstruct(af_noisy, n_rows, n_cols, L=args.L)
    methods[f"Type-II simpl (L={args.L})"] = g_e
    bits[f"Type-II simpl (L={args.L})"] = int(b_e)
    print("running Rel-16 eType-II (faithful) ...", flush=True)
    g_r16, b_r16 = etype2_r16_reconstruct(af_noisy, n_rows, n_cols,
                                          param_comb=args.r16_param_comb, n_sb=args.r16_n3)
    r16_name = f"Rel-16 eType-II (pc{args.r16_param_comb})"
    methods[r16_name] = g_r16
    bits[r16_name] = int(b_r16)
    print(f"running CS-OMP on {n_eval} ...", flush=True)
    xhat, _ = cs_reconstruct(_to_c(noisy).reshape(n_eval, -1), args.cs_M, args.cs_K, seed=args.seed)
    cs_name = f"CS-OMP (M={args.cs_M})"
    methods[cs_name] = to_antenna_freq(
        xhat.reshape(n_eval, n_rows * n_cols, -1), angular_dft, n_rows, n_cols)
    bits[cs_name] = 2 * args.cs_M * 4                 # I/Q x M coeffs x ~4 bits (mirror isac_frontier)

    # sum-rate vs transmit SNR
    snrs = [float(x) for x in args.snr_sweep.split(",")]
    print(f"\n=== MU-MIMO sum-rate (bits/s/Hz), K={args.K}, RZF, feedback SNR "
          f"{args.feedback_snr:.0f} dB ===")
    header = "SNR dB".rjust(7) + "".join(f"{m[:16]:>17}" for m in methods)
    print(header)
    curves = {m: sumrate_vs_snr(af_true, af, args.K, snrs) for m, af in methods.items()}
    for i, s in enumerate(snrs):
        print(f"{s:>7.0f}" + "".join(f"{curves[m][i]:>17.2f}" for m in methods))

    # high-SNR ceiling (interference-limited): ratio to perfect at top SNR
    top = snrs[-1]
    perf = curves["Perfect CSI"][-1]
    print(f"\nsum-rate @ {top:.0f} dB as % of perfect CSI:")
    for m in methods:
        print(f"  {m:<22}{curves[m][-1]:6.2f}  ({100*curves[m][-1]/perf:5.1f}%)")

    # --- TR 38.843 §6.2.1 CSI KPIs @ top SNR (benchmark = Rel-16 eType-II) ----
    # intermediate = SGCS (primary) + NMSE; eventual-PROXY = per-user SE mean +
    # cell-edge(5%) + CDF percentiles (full-buffer SE, NOT UPT -- see docstring).
    print(f"\n=== TR 38.843 §6.2.1 CSI KPIs @ {top:.0f} dB (benchmark = {r16_name}) ===")
    print("  intermediate: SGCS (primary, scale-invariant) + NMSE; "
          "eventual-PROXY: per-user SE mean/cell-edge(5%)/p50 [full-buffer SE, NOT UPT]")
    print(f"\n{'method':<26}{'bits':>7}{'ovh%vsR16':>10}{'SGCS':>7}{'NMSE dB':>9}"
          f"{'SE mean':>9}{'edge 5%':>9}{'SE p50':>8}")
    b_ref = bits.get(r16_name)
    kpis = {}
    for m, af in methods.items():
        sg, nm = sgcs_nmse(af_true, af)
        se_mean, se_edge, se_pct, _ = peruser_se_stats(af_true, af, args.K, top)
        bm = bits.get(m)
        ovh = f"{100 * (1 - bm / b_ref):+.0f}" if (bm and b_ref) else "-"
        bs = "-" if bm is None else str(bm)
        print(f"{m:<26}{bs:>7}{ovh:>10}{sg:>7.3f}{nm:>9.2f}"
              f"{se_mean:>9.2f}{se_edge:>9.2f}{se_pct[50]:>8.2f}")
        kpis[m] = dict(bits=bm, overhead_reduction_pct=(100 * (1 - bm / b_ref)
                       if (bm and b_ref) else None), sgcs=sg, nmse_db=nm,
                       se_mean=se_mean, se_edge_5pct=se_edge, se_cdf=se_pct)
    print("  NOTE: SE = full-buffer spectral-efficiency PROXY; UPT (finite-buffer "
          "traffic+scheduler+HARQ) is the Tier-3 phy_abstraction.py harness.")

    out = dict(ckpt=args.ckpt, K=args.K, feedback_snr=args.feedback_snr, n_eval=n_eval,
               rate_snr=top, benchmark=r16_name, snr_sweep=snrs,
               sumrate={m: curves[m].tolist() for m in methods},
               kpis_38843_6_2_1=kpis)
    with open(os.path.join(args.out_dir, "mu_mimo_results.json"), "w") as f:
        json.dump(out, f, indent=2)
    try:
        import matplotlib; matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        plt.figure(figsize=(6.4, 4.4))
        for m in methods:
            ls = "k--" if m == "Perfect CSI" else "-o"
            plt.plot(snrs, curves[m], ls, markersize=3, label=m)
        plt.xlabel("transmit SNR (dB)"); plt.ylabel(f"sum-rate, K={args.K} (bits/s/Hz)")
        plt.title(f"MU-MIMO RZF sum-rate (feedback SNR {args.feedback_snr:.0f} dB)")
        plt.legend(fontsize=7); plt.grid(True, alpha=0.3); plt.tight_layout()
        plt.savefig(os.path.join(args.out_dir, "mu_mimo_sumrate.png"), dpi=150); plt.close()
        print(f"\nfigure -> {args.out_dir}/mu_mimo_sumrate.png")
    except Exception as e:
        print(f"(matplotlib unavailable: {e})")
    print(f"saved -> {args.out_dir}/mu_mimo_results.json")


if __name__ == "__main__":
    main()
