"""TIER-4 rank-2 CSI feedback study: AI per-layer precoding vs Rel-16 Type-II rank-2.

The §6.2.2.19 headline test, on the DUAL-POL (rank-2) Munich data. Rank-2 only pays at HIGH SNR
(ceiling: rank-2-vs-rank-1 capacity gain is +22% NLOS @30 dB, ~0/neg @<=20 dB — see
diag_rank2_feasibility / memory), so the DL rate SNR defaults to 30 dB.

Pipeline (self-contained; build_multitask_feeds assumes rank-1 so we don't retrofit it):
  load dual-pol H (M,2,64,64) -> per-layer SVD precoders V=precoding_layers_repr (M,R,64,64)
  -> angular-DFT + normalize each layer -> train ONE shared CsiNet+ AE on the per-layer precoders
     (layers as samples, matched code_bits, denoising at feedback_snr) = Option-1b rank-R AI feedback
  -> reconstruct v_hat_r ; BENCHMARK = Rel-16 Type-II applied PER LAYER (etype2_r16_reconstruct;
     faithful per-layer, slightly conservative vs joint-W1 rank-2) at matched-ish bits
  -> METRICS: per-layer SGCS (direction quality) + RANK-2 single-user sum-rate at rate_snr
     (capacity with the reconstructed precoder on the true channel) vs Perfect-V and the rank-1 baseline.

  python exp/exp_csi_rank2.py --data_dir data/rt_munich_64ant_10000ue_dualpol --code_bits 4 [--smoke]
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from CsinetPlus import Encoder as CsiEncoder, Decoder as CsiDecoder
from multitask_ae import quantize_ste, count_params
from data_feed import precoding_layers_repr, angular_dft_upa, normalize_csi, load_rt_shards, _split_indices_geo
from mu_mimo_eval import per_layer_sgcs, rank2_mu_sumrate
from beamforming_baselines import etype2_r16_reconstruct


# --------------------------------------------------------------------------- #
# data: per-layer precoders
# --------------------------------------------------------------------------- #
def build_layer_arrays(data_dir, n_layers=2, n_taps=None):
    """Load dual-pol shards -> (V_proc, V_true_af, H_true_af, los, n_rows, n_cols).

    V_proc    : (M, R, Na, Nt) angular-DFT'd + per-(UE,layer) Frobenius-normalized precoders (the AE
                target/input space).  V_true_af : (M, R, Na, Nf) the TRUE per-layer precoders in
                antenna-frequency (for SGCS scoring + sum-rate).  H_true_af : (M, n_rx, Na, Nf) true
                dual-pol channel (antenna-frequency) for the rank-2 rate.
    """
    H, xy, los, indoor, meta = load_rt_shards(data_dir)        # H: (M, n_rx, Na, Nt) dual-pol
    if n_taps:
        H = H[..., :n_taps]
    n_rows, n_cols = int(meta["n_tx_rows"]), int(meta["n_tx_cols"])
    V = precoding_layers_repr(H, n_layers=n_layers)            # (M, R, Na, Nt) complex precoders
    M, R, Na, Nt = V.shape
    # AE space: angular DFT + per-(UE,layer) normalize
    Vflat = V.reshape(M * R, Na, Nt)
    Vang = angular_dft_upa(Vflat, n_rows, n_cols)
    Vn, _ = normalize_csi(Vang)
    V_proc = Vn.reshape(M, R, Na, Nt)
    # antenna-frequency truths (no angular DFT) for SGCS + rate
    V_true_af = np.fft.fft(V, axis=-1, norm="ortho").astype(np.complex64)        # (M,R,Na,Nf)
    H_true_af = np.fft.fft(H, axis=-1, norm="ortho").astype(np.complex64)        # (M,n_rx,Na,Nf)
    return V_proc, V_true_af, H_true_af, np.asarray(los), n_rows, n_cols, xy, meta


def _to_real(Vc):
    """(... , Na, Nt) complex -> (..., 2, Na, Nt) real (re/im)."""
    return np.stack([Vc.real, Vc.imag], axis=-3).astype(np.float32)


# --------------------------------------------------------------------------- #
# AE
# --------------------------------------------------------------------------- #
class PrecoderAE(nn.Module):
    """Shared CsiNet+ autoencoder over per-layer precoders, with optional STE bit quantization."""
    def __init__(self, encoded_dim, Na, Nt, code_bits=None, n_refine_nets=5):
        super().__init__()
        self.encoder = CsiEncoder(encoded_dim, Na, Nt)
        self.decoder = CsiDecoder(encoded_dim, Na, Nt, n_refine_nets)
        self.code_bits = code_bits

    def forward(self, x):
        z = self.encoder(x)
        if self.code_bits:
            z = quantize_ste(torch.sigmoid(z), self.code_bits)
        return self.decoder(z)


def _add_awgn(x, snr_db, gen):
    sig = (x ** 2).sum(dim=(1, 2, 3), keepdim=True) / (x.shape[2] * x.shape[3])
    noise = torch.randn(x.shape, generator=gen)
    return x + noise * torch.sqrt(sig / (10 ** (snr_db / 10.0)) / 2.0)


def train_ae(Xtr, encoded_dim, Na, Nt, code_bits, epochs, feedback_snr, lr, batch_size,
             device, seed, verbose=True):
    torch.manual_seed(seed)
    net = PrecoderAE(encoded_dim, Na, Nt, code_bits).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    loader = DataLoader(TensorDataset(torch.from_numpy(Xtr)), batch_size=batch_size,
                        shuffle=True, drop_last=True)
    gen = torch.Generator()
    t0 = time.time()
    for ep in range(epochs):
        net.train()
        gen.manual_seed(seed + ep)
        tot = 0.0
        for (x,) in loader:
            xin = _add_awgn(x, feedback_snr, gen).to(device)   # AWGN on CPU (gen is CPU), then move
            x = x.to(device)
            rec = net(xin)
            num = ((rec - x) ** 2).sum(dim=(1, 2, 3))
            den = (x ** 2).sum(dim=(1, 2, 3)).clamp_min(1e-9)
            loss = (num / den).mean()                          # NMSE (Option-1b precoding target)
            opt.zero_grad(); loss.backward(); opt.step()
            tot += loss.item()
        sched.step()
        if verbose and (ep % max(1, epochs // 6) == 0 or ep == epochs - 1):
            print(f"  [ep {ep+1:3d}/{epochs}] train NMSE {10*np.log10(tot/len(loader)+1e-12):6.2f} dB "
                  f"| {time.time()-t0:5.1f}s", flush=True)
    return net.eval()


@torch.no_grad()
def ae_reconstruct(net, Vproc_test, feedback_snr, device, seed, Na, Nt):
    """Reconstruct per-layer precoders -> antenna-freq v_hat (M,R,Na,Nf). Vproc_test (M,R,Na,Nt)."""
    M, R = Vproc_test.shape[:2]
    X = _to_real(Vproc_test).reshape(M * R, 2, Na, Nt)
    gen = torch.Generator(); gen.manual_seed(seed + 777)
    recs = []
    for s in range(0, len(X), 512):
        xb = torch.from_numpy(X[s:s + 512])
        xin = _add_awgn(xb, feedback_snr, gen).to(device)
        rec = net(xin).cpu().numpy()                           # (b,2,Na,Nt)
        recs.append(rec)
    rec = np.concatenate(recs)
    Vc = (rec[:, 0] + 1j * rec[:, 1]).reshape(M, R, Na, Nt)
    # back to antenna domain (inverse angular DFT) then to frequency for scoring/rate
    Vang = _inv_angular(Vc, Na)                                # (M,R,Na,Nt) antenna-delay
    return np.fft.fft(Vang, axis=-1, norm="ortho").astype(np.complex64)


def _inv_angular(Vc, Na):
    """Inverse of angular_dft_upa on the antenna axis (unitary 2D DFT -> IDFT)."""
    # angular_dft_upa applies a unitary DFT over the UPA antenna grid; its inverse is the conj-transpose.
    # Reuse angular_dft_upa with conjugation: IDFT = conj(DFT(conj(x))) for a unitary DFT.
    M, R, _, Nt = Vc.shape
    flat = Vc.reshape(M * R, Na, Nt)
    inv = np.conj(angular_dft_upa(np.conj(flat), int(np.sqrt(Na)), int(np.sqrt(Na))))
    return inv.reshape(M, R, Na, Nt)


# --------------------------------------------------------------------------- #
# rank-2 single-user sum-rate
# --------------------------------------------------------------------------- #
def rank2_rate(H_af, V_af, snr_db, sc_stride=4, rank1=False):
    """Mean single-user rate [b/s/Hz] using precoder V_af on the true channel H_af at snr_db.

    H_af: (M, n_rx, Na, Nf) true channel. V_af: (M, R, Na, Nf) precoder columns (per layer).
    Per UE-sc: Heff = Hf(n_rx,Na) @ Vhat(Na,R'); equal power P/R'; rate = log2 det(I + (snr/R') Heff Heffᴴ).
    Per-UE channel is Frobenius-normalized to unit average gain so snr_db is the operating SNR.
    rank1=True uses only the 1st precoder column (rank-1 baseline). Returns mean over UEs+sc.
    """
    M, n_rx, Na, Nf = H_af.shape
    R = 1 if rank1 else V_af.shape[1]
    snr = 10 ** (snr_db / 10.0)
    rates = []
    for f in range(0, Nf, sc_stride):
        Hf = np.transpose(H_af[:, :, :, f], (0, 1, 2))         # (M, n_rx, Na)
        gain = np.sum(np.abs(Hf) ** 2, axis=(1, 2), keepdims=True) / n_rx   # avg gain per UE
        Hf = Hf / np.sqrt(gain + 1e-12)
        Vh = V_af[:, :R, :, f]                                 # (M, R, Na)
        Vh = Vh / (np.linalg.norm(Vh, axis=2, keepdims=True) + 1e-12)
        Heff = np.einsum("mra,msa->msr", Vh, Hf)              # (M, n_rx, R)
        G = np.einsum("msr,mst->mrt", Heff, np.conj(Heff))   # (M, R, R) = Heffᴴ Heff
        eye = np.eye(R)[None]
        det = np.linalg.det(eye + (snr / R) * G).real
        rates.append(np.log2(np.clip(det, 1e-9, None)))
    return float(np.mean(np.concatenate(rates)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="data/rt_munich_64ant_10000ue_dualpol")
    ap.add_argument("--n_layers", type=int, default=2)
    ap.add_argument("--encoded_dim", type=int, default=256)
    ap.add_argument("--code_bits", type=int, default=4, help="STE bits/element (matched feedback budget)")
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--batch_size", type=int, default=200)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--feedback_snr", type=float, default=10.0)
    ap.add_argument("--rate_snr", type=float, default=30.0, help="DL rate SNR (rank-2 pays only high)")
    ap.add_argument("--K", type=int, default=8, help="MU-MIMO co-scheduled users/group (Munich ~8-16)")
    ap.add_argument("--split", default="geographic", choices=["geographic", "random"])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--r16_param_comb", type=int, default=6)
    ap.add_argument("--r16_n3", type=int, default=19)
    ap.add_argument("--out", default="results/csi_rank2/csi_rank2.json")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    if args.smoke:
        args.epochs = 3

    base = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_dir = args.data_dir if os.path.isabs(args.data_dir) else os.path.join(base, args.data_dir)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    Vproc, V_true_af, H_true_af, los, Na_rows, Na_cols, xy, meta = build_layer_arrays(
        data_dir, n_layers=args.n_layers)
    M, R, Na, Nt = Vproc.shape
    Nf = V_true_af.shape[-1]
    print(f"device={device} | M={M} UEs R={R} layers Na={Na} Nt={Nt} Nf={Nf} | "
          f"code_bits={args.code_bits} (bits={args.encoded_dim*args.code_bits}) | "
          f"feedback {args.feedback_snr:.0f} dB rate@{args.rate_snr:.0f} dB | split={args.split}")

    # UE-level split (layers of a UE stay together)
    if args.split == "geographic":
        tr_idx, _, te_idx = _split_indices_geo(xy, (0.8, 0.1, 0.1), seed=args.seed)
    else:
        rng = np.random.default_rng(args.seed); perm = rng.permutation(M)
        ntr = int(0.8 * M); nte = M - int(0.9 * M)
        tr_idx, te_idx = perm[:ntr], perm[int(0.9 * M):]
    if args.smoke:
        tr_idx, te_idx = tr_idx[:400], te_idx[:120]
    Xtr = _to_real(Vproc[tr_idx]).reshape(-1, 2, Na, Nt)       # (ntr*R, 2, Na, Nt)

    net = train_ae(Xtr, args.encoded_dim, Na, Nt, args.code_bits, args.epochs,
                   args.feedback_snr, args.lr, args.batch_size, device, args.seed)

    # --- AI reconstruct on test ---
    Vhat_ai = ae_reconstruct(net, Vproc[te_idx], args.feedback_snr, device, args.seed, Na, Nt)  # (n,R,Na,Nf)
    Vtrue = V_true_af[te_idx]                                   # (n,R,Na,Nf)
    Htrue = H_true_af[te_idx]                                   # (n,n_rx,Na,Nf)

    # --- eType-II per layer (on the true precoder, denoised) ---
    rng = np.random.default_rng(args.seed)
    Vhat_t2 = np.zeros_like(Vtrue)
    bits_t2 = 0
    for r in range(R):
        g = Vtrue[:, r]                                         # (n, Na, Nf)
        sig = (np.abs(g) ** 2).mean(axis=(1, 2), keepdims=True)
        noise = (rng.standard_normal(g.shape) + 1j * rng.standard_normal(g.shape)) * np.sqrt(
            sig / (10 ** (args.feedback_snr / 10.0)) / 2.0)
        ghat, b = etype2_r16_reconstruct(g + noise, Na_rows, Na_cols,
                                         param_comb=args.r16_param_comb, n_sb=args.r16_n3)
        Vhat_t2[:, r] = ghat
        bits_t2 += int(b)

    # --- per-layer SGCS ---
    sg_ai, sgm_ai = per_layer_sgcs(Vtrue, Vhat_ai)
    sg_t2, sgm_t2 = per_layer_sgcs(Vtrue, Vhat_t2)
    bits_ai = args.encoded_dim * args.code_bits * R            # R codewords

    # --- MU-MIMO rank-2 sum-rate (PRIMARY, K dual-layer users) at rate_snr ---
    K = args.K
    rate = {
        "mu_perfect_r2": rank2_mu_sumrate(Htrue, Vtrue, K, args.rate_snr),
        "mu_ai_r2": rank2_mu_sumrate(Htrue, Vhat_ai, K, args.rate_snr),
        "mu_etype2_r2": rank2_mu_sumrate(Htrue, Vhat_t2, K, args.rate_snr),
        "mu_perfect_r1": rank2_mu_sumrate(Htrue, Vtrue, K, args.rate_snr, rank1=True),
        "mu_ai_r1": rank2_mu_sumrate(Htrue, Vhat_ai, K, args.rate_snr, rank1=True),
        "mu_etype2_r1": rank2_mu_sumrate(Htrue, Vhat_t2, K, args.rate_snr, rank1=True),
        # single-user capacity ceiling (reference: rank-2 multiplexing gain in isolation, no MU interf)
        "su_perfect_r2": rank2_rate(Htrue, Vtrue, args.rate_snr),
        "su_perfect_r1": rank2_rate(Htrue, Vtrue, args.rate_snr, rank1=True),
    }
    rate["mu_rank2_gain_perfect_pct"] = 100 * (rate["mu_perfect_r2"] - rate["mu_perfect_r1"]) / rate["mu_perfect_r1"]
    rate["mu_rank2_gain_ai_pct"] = 100 * (rate["mu_ai_r2"] - rate["mu_ai_r1"]) / rate["mu_ai_r1"]
    rate["mu_rank2_gain_etype2_pct"] = 100 * (rate["mu_etype2_r2"] - rate["mu_etype2_r1"]) / rate["mu_etype2_r1"]

    # --- report ---
    print(f"\n=== Rank-{R} CSI feedback (TR 38.843 sec6.2.2.19) | test n={len(te_idx)} UEs | "
          f"MU-MIMO K={K} @ {args.rate_snr:.0f} dB ===")
    print(f"{'method':<16}{'bits':>7}{'SGCS L1':>9}{'SGCS L2':>9}{'SGCS mean':>11}"
          f"{'MU r2 rate':>11}{'MU r1 rate':>11}")
    def prow(name, bits, sg, r2, r1):
        l1 = f"{sg[0]:.3f}" if sg is not None else "-"
        l2 = f"{sg[1]:.3f}" if (sg is not None and len(sg) > 1) else "-"
        m = f"{np.mean(sg):.3f}" if sg is not None else "-"
        print(f"{name:<16}{bits:>7}{l1:>9}{l2:>9}{m:>11}{r2:>11.3f}{r1:>11.3f}")
    prow("Perfect-V", "-", np.array([1.0, 1.0])[:R], rate["mu_perfect_r2"], rate["mu_perfect_r1"])
    prow("AI per-layer", bits_ai, sg_ai, rate["mu_ai_r2"], rate["mu_ai_r1"])
    prow("eType-II/layer", bits_t2, sg_t2, rate["mu_etype2_r2"], rate["mu_etype2_r1"])
    print(f"\n  MU-MIMO rank-2 gain vs rank-1 @ {args.rate_snr:.0f} dB (K={K}): "
          f"Perfect {rate['mu_rank2_gain_perfect_pct']:+.1f}% | AI {rate['mu_rank2_gain_ai_pct']:+.1f}% | "
          f"eType-II {rate['mu_rank2_gain_etype2_pct']:+.1f}%")
    print(f"  (single-user ceiling rank-2 gain: Perfect "
          f"{100*(rate['su_perfect_r2']-rate['su_perfect_r1'])/rate['su_perfect_r1']:+.1f}%)")
    print(f"  per-layer SGCS: AI L1 {sg_ai[0]:.3f}/L2 {sg_ai[1]:.3f} vs eType-II L1 {sg_t2[0]:.3f}/L2 {sg_t2[1]:.3f}")

    out = dict(data_dir=data_dir, n_layers=R, code_bits=args.code_bits, bits_ai=bits_ai,
               bits_etype2=bits_t2, feedback_snr=args.feedback_snr, rate_snr=args.rate_snr,
               split=args.split, n_test=len(te_idx), params=count_params(net),
               sgcs_ai=list(map(float, sg_ai)), sgcs_etype2=list(map(float, sg_t2)),
               sgcs_mean_ai=sgm_ai, sgcs_mean_etype2=sgm_t2, rate=rate)
    out_path = args.out if os.path.isabs(args.out) else os.path.join(base, args.out)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\n-> {out_path}")


if __name__ == "__main__":
    main()
