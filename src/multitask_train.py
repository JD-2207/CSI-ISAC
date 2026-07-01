"""Multi-task training: joint CSI feedback (denoising) + localization (step 5).

Trains `MultiTaskCsiNet` on the Sionna-RT dataset with:
  - **Denoising AE setup.** AWGN is added to the (unit-Frobenius) CSI *before*
    the encoder; the *clean* CSI is the reconstruction target. So Head A learns
    to recover denoised downlink CSI from a noisy feedback observation, and the
    SNR is a train/eval knob (no noise baked into the stored dataset).
  - **NMSE reconstruction loss** (not raw MSE) so L_rec is O(1) and comparable
    to L_loc -- otherwise localization silently dominates (see step-4 finding).
  - **Homoscedastic uncertainty weighting** (Kendall et al.) to balance the two
    tasks with learned per-task weights; a fixed-lambda mode is kept as an
    interpretable baseline.
  - **Curriculum:** reconstruction-only warm-up for `warmup_epochs` so the
    bottleneck is meaningful before Head B is switched on.

Metrics: reconstruction NMSE in dB; localization MAE in meters (predictions are
de-normalized to the scene frame via the data feed's stored bounds).
"""

import argparse
import json
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from data_feed import build_multitask_feeds, denorm_xy
from multitask_ae import MultiTaskAE


def _fmt_hms(seconds):
    seconds = max(0, int(seconds))
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    return f"{h:d}h{m:02d}m{s:02d}s"


def _epoch_bar(epoch, epochs, width=20):
    frac = (epoch + 1) / max(1, epochs)
    filled = int(width * frac)
    return "#" * filled + "-" * (width - filled), frac


def set_random_state(seed=42):
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# --------------------------------------------------------------------- losses
def nmse_per_sample(pred, target):
    """Frobenius NMSE per sample. pred/target: (B, 2, Nc, Nt) (dim1 = real/imag).

    Targets are unit-Frobenius normalized, so valid signal energy is ~1; the 1e-4
    floor only caps degenerate near-zero targets (which build_multitask_feeds
    already filters) so one bad sample can't blow up the mean / gradients.
    """
    err = ((pred - target) ** 2).sum(dim=(1, 2, 3))
    sig = (target ** 2).sum(dim=(1, 2, 3)).clamp_min(1e-4)
    return err / sig


def gaussian_nll(mean, logvar, target):
    """Diagonal-Gaussian negative log-likelihood, averaged over batch & coords.

    NLL = 0.5 * mean_d [ logvar_d + (target_d - mean_d)^2 / exp(logvar_d) ]  (+const).
    The (target-mean)^2 term keeps it O(1)/comparable to the MSE loc loss while
    the predicted logvar lets the head down-weight hard (NLOS/indoor) UEs and
    expose an aleatoric uncertainty (sigma). Mean (not sum) so it does not depend
    on coord count, matching F.mse_loss's reduction in the point-estimate path."""
    inv_var = torch.exp(-logvar)
    return 0.5 * (logvar + (target - mean) ** 2 * inv_var).mean()


def _antenna_freq_torch(csi, n_rows, n_cols, angular_dft=True):
    """Differentiable angular/antenna-delay (B,2,Nc,Nt) -> antenna-frequency (B,n_ant,Nf)
    complex. torch mirror of beamforming_eval.to_antenna_freq (all-unitary), so a
    precoding loss is computed in the SAME domain the MU-MIMO eval uses."""
    Hc = torch.complex(csi[:, 0], csi[:, 1])              # (B, Nc, Nt)
    B, Nc, Nt = Hc.shape
    if angular_dft:
        Hg = Hc.reshape(B, n_rows, n_cols, Nt)
        Hg = torch.fft.ifft2(Hg, dim=(1, 2), norm="ortho")   # inverse UPA angular DFT
        Hc = Hg.reshape(B, Nc, Nt)
    return torch.fft.fft(Hc, dim=2, norm="ortho")        # delay->freq; (B, n_ant=Nc, Nf=Nt)


def _rzf_sumrate_torch(Htrue, Hhat, snr_lin, eps=1e-6):
    """Batched differentiable RZF sum-rate. Htrue,Hhat: (G,Nt,K) complex -> (G,) rate.

    W = Hhat (Hhat^H Hhat + (K/snr) I)^{-1}, power-normalized to ||W||_F^2 = snr,
    noise=1 (matches mu_mimo_eval.rzf_sumrate). The precoder is built from the
    *reconstructed* channel but scored on the *true* one, so residual inter-user
    leakage is exactly the geometry error MSE fails to control."""
    G, Nt, K = Hhat.shape
    reg = K / snr_lin + eps
    eyeK = torch.eye(K, device=Hhat.device, dtype=Hhat.dtype)
    HhH = Hhat.conj().transpose(-1, -2) @ Hhat           # (G,K,K)
    W = Hhat @ torch.linalg.inv(HhH + reg * eyeK)        # (G,Nt,K)
    pw = (W.abs() ** 2).sum(dim=(1, 2), keepdim=True) + 1e-12
    W = W * torch.sqrt(snr_lin / pw)                     # total power = snr
    Geff = Htrue.conj().transpose(-1, -2) @ W            # (G,K,K): h_k^H w_j
    sig = Geff.diagonal(dim1=-2, dim2=-1).abs() ** 2     # (G,K)
    interf = (Geff.abs() ** 2).sum(dim=-1) - sig         # (G,K)
    sinr = sig / (interf + 1.0)
    return torch.log2(1.0 + sinr).sum(dim=-1)            # (G,)


def mu_mimo_rate_loss(recon, target, n_rows, n_cols, angular_dft=True,
                      K=4, snr_db=20.0, sc_stride=8):
    """Precoding-aware reconstruction loss = normalized MU-MIMO RZF sum-rate GAP.

    THE FIX for the matched-overhead MU-MIMO finding (Park et al., arXiv 2605.08628):
    an MSE/NMSE objective yields 'centroid-like' reconstructions that collapse the
    inter-user channel geometry RZF nulling depends on, so a faithful eType-II
    codebook (orthogonal beams by construction) can match/beat MSE-DL on sum-rate.
    This loss optimizes the deployment metric directly: it co-schedules the batch
    into K-user groups, builds the RZF precoder from the reconstruction, scores it on
    the true channels per subcarrier, and penalizes the rate gap 1 - R_hat/R_perfect
    (in [0,1], O(1)-comparable to NMSE). All transforms unitary, antenna-freq domain
    matches mu_mimo_eval. Random batch order => random co-scheduling each step."""
    af_hat = _antenna_freq_torch(recon, n_rows, n_cols, angular_dft)    # (B,Nt,Nf)
    af_true = _antenna_freq_torch(target, n_rows, n_cols, angular_dft)
    B, Nt, Nf = af_hat.shape
    G = B // K
    if G < 1:
        return recon.new_zeros(())
    af_hat = af_hat[:G * K].reshape(G, K, Nt, Nf)
    af_true = af_true[:G * K].reshape(G, K, Nt, Nf)
    snr_lin = 10.0 ** (snr_db / 10.0)
    gaps = []
    for f in range(0, Nf, sc_stride):
        Hh = af_hat[:, :, :, f].transpose(1, 2)          # (G,Nt,K)
        Ht = af_true[:, :, :, f].transpose(1, 2)
        r_hat = _rzf_sumrate_torch(Ht, Hh, snr_lin)
        r_perf = _rzf_sumrate_torch(Ht, Ht, snr_lin).detach()   # geometry ceiling (const)
        gaps.append((1.0 - r_hat / (r_perf + 1e-6)).clamp(min=0.0).mean())
    return torch.stack(gaps).mean()


def sgcs_loss(recon, target, n_rows, n_cols, angular_dft=True, sc_stride=1, eps=1e-8):
    """Precoding-aware reconstruction loss = 1 - mean per-subcarrier SGCS (the
    Option-1b objective; TR 38.843 sec 6.2.1 intermediate KPI optimized directly).

    recon/target: (B,2,Nc,Nt) angle-delay. Both are mapped to antenna-frequency (the
    same all-unitary transform `_antenna_freq_torch` the MU-MIMO eval uses) and the
    squared generalized cosine similarity |a^H b|^2 / (||a||^2 ||b||^2) of the
    per-SUBCARRIER spatial precoding vectors is averaged; loss = 1 - SGCS in [0,1].
    Per-subcarrier scale/phase-INVARIANT, so it scores the precoding DIRECTION RZF
    actually uses, not the full-channel magnitude an NMSE loss chases (the sec4c
    NMSE-not-sum-rate point). Pairs with csi_repr='precoding' (the precoding-matrix
    target) for the faithful Option-1b autoencoder; also usable on the explicit target
    (= a precoding-aware loss on Option 2b). Real/imag kept explicit for stable autograd."""
    af_h = _antenna_freq_torch(recon, n_rows, n_cols, angular_dft)    # (B, n_ant, Nf)
    af_t = _antenna_freq_torch(target, n_rows, n_cols, angular_dft)
    a = af_t.transpose(1, 2)                                          # (B, Nf, n_ant)
    b = af_h.transpose(1, 2)
    if sc_stride > 1:
        a = a[:, ::sc_stride]; b = b[:, ::sc_stride]
    ip = (a.conj() * b).sum(dim=-1)                                   # <a,b> per (B,Nf)
    num = ip.real ** 2 + ip.imag ** 2                                 # |<a,b>|^2
    den = (a.real ** 2 + a.imag ** 2).sum(-1) * (b.real ** 2 + b.imag ** 2).sum(-1) + eps
    return 1.0 - (num / den).mean()


def charting_loss(emb, xy_norm, eps=1e-6):
    """Channel-charting / contrastive spatial loss on the loc-head embedding.

    Makes the embedding's pairwise geometry match physical-space geometry (up to a
    global scale -- the final loc Linear absorbs scale/rotation), so the learned
    representation becomes spatially organized and EXTRAPOLATES off the training
    grid. This directly attacks the representation-generalization gap diagnosed in
    diag_identifiability (raw channel-distance is not monotonic in spatial distance
    under a geographic split; the learned code only partly fixes it). Scale-normalize
    each pairwise-distance vector to unit mean so only RELATIVE distances are matched,
    which keeps it compatible with the regression head and free of a tunable margin.
    """
    de = torch.pdist(emb)                          # condensed pairwise emb distances
    dx = torch.pdist(xy_norm)                       # same ordering, spatial distances
    de = de / (de.mean() + eps)
    dx = dx / (dx.mean() + eps)
    return F.mse_loss(de, dx)


def triplet_charting_loss(emb, xy_norm, margin=0.3, eps=1e-9):
    """Batch-hard channel-charting triplet (the neighborhood-focused alternative to
    `charting_loss`). For each anchor the spatially NEAREST batch member (positive)
    must be closer in unit-norm embedding space than the hardest far negative -- a
    spatially-FAR member that is embedding-CLOSE, i.e. exactly the off-grid confuser
    that breaks geographic generalization. Unlike global distance-matching (dominated
    by easy far pairs in a scene-spanning batch), this spends the gradient on LOCAL
    structure. margin is in unit-norm-embedding distance units (d in [0,2])."""
    B = emb.shape[0]
    e = emb / (emb.norm(dim=1, keepdim=True) + eps)
    d_emb = torch.cdist(e, e)                       # (B,B) in [0,2]
    d_xy = torch.cdist(xy_norm, xy_norm)            # (B,B), self = 0
    eye = torch.eye(B, dtype=torch.bool, device=emb.device)
    # positive = spatially nearest non-self
    p_idx = (d_xy + eye * 1e9).argmin(1)
    d_ap = d_emb[torch.arange(B, device=emb.device), p_idx]
    # negatives = spatially-FAR half (> per-anchor median); hardest = min emb dist there
    far = d_xy > d_xy.median(dim=1, keepdim=True).values
    d_an = (d_emb + (~far) * 1e9).min(1).values
    return torch.relu(d_ap - d_an + margin).mean()


class UncertaintyWeighting(nn.Module):
    """Kendall et al. homoscedastic task weighting. log_var per task (learned).

    total = sum_i [ 0.5 * exp(-s_i) * L_i + 0.5 * s_i ],  s_i = log variance.
    """

    def __init__(self, n_tasks=2):
        super().__init__()
        self.log_var = nn.Parameter(torch.zeros(n_tasks))

    def forward(self, losses):
        total = 0.0
        for i, l in enumerate(losses):
            total = total + 0.5 * torch.exp(-self.log_var[i]) * l + 0.5 * self.log_var[i]
        return total

    def weights(self):
        return [float(torch.exp(-0.5 * s)) for s in self.log_var.detach()]


# ------------------------------------------------------------------- channel
def add_awgn(ch, snr_db):
    """Add complex AWGN at the given SNR (dB) to a (B, 2, Nc, Nt) batch.

    snr_db may be a scalar (fixed), a (min, max) tuple (sampled per sample, for
    SNR-robust training), or a (B,) / (B,1,1,1) tensor (an explicit per-sample
    SNR, e.g. from the link-budget model). Noise power is set per-sample from the
    actual signal power, split equally over the real/imag components.
    """
    B, _, Nc, Nt = ch.shape
    n_complex = Nc * Nt
    sig_p = (ch ** 2).sum(dim=(1, 2, 3), keepdim=True) / n_complex   # per complex elem
    if torch.is_tensor(snr_db):
        snr = snr_db.to(ch.device).float().reshape(B, 1, 1, 1)
    elif isinstance(snr_db, (tuple, list)):
        snr = torch.empty(B, 1, 1, 1, device=ch.device).uniform_(snr_db[0], snr_db[1])
    else:
        snr = torch.full((B, 1, 1, 1), float(snr_db), device=ch.device)
    snr_lin = 10 ** (snr / 10)
    noise_var = sig_p / snr_lin / 2.0                                # per real component
    return ch + torch.randn_like(ch) * torch.sqrt(noise_var)


def linkbudget_snr_db(mag_std, mag_mean, mag_scale, offset_db, snr_clip=(-10.0, 40.0)):
    """Per-UE link-budget SNR (dB) from the standardized log-magnitude side-info.

    Because the stored channels keep absolute path gain (normalize_cfr=False),
    each UE's Frobenius norm fro_i = 10**log_mag_i carries its true path gain
    (verified: median ~-100 dB, LOS ~10 dB above NLOS, = real urban-macro path
    loss). The channel power gain is 10*log10(||H_i||^2) = 20*log_mag_i dB; against
    a FIXED noise floor this makes SNR position-dependent (near/LOS UEs clean,
    far/indoor UEs noisy) instead of the uniform per-sample SNR that Frobenius
    normalization otherwise imposes:

        SNR_i(dB) = offset_db + 20*log_mag_i

    `offset_db` is the link-budget constant (= P_tx - noise_floor). train_multitask
    sets it either from physical radio params (tx_power_dbm - noise_floor) or by
    anchoring the train-median UE to a chosen SNR (offset = snr_median - 20*gain_ref).
    `mag_std` is the standardized batch side-info; de-standardize to recover log_mag.
    """
    raw = mag_std.reshape(-1) * mag_scale + mag_mean                 # log10(fro_i)
    return (offset_db + 20.0 * raw).clamp(snr_clip[0], snr_clip[1])


def _snr_from_batch(mag, snr_cal):
    """Per-UE link-budget SNR tensor for a batch, from its `mag` side-info."""
    return linkbudget_snr_db(mag, snr_cal["mag_mean"], snr_cal["mag_std"],
                             snr_cal["offset_db"], snr_cal["snr_clip"])


# --------------------------------------------------- external GPS-prior helper
def _make_external_prior(xy, sigma_norm, lo, hi, generator=None):
    """Build a coarse external position prior [x, y, conf=1] (normalized coords) from
    the ground-truth normalized targets `xy` (B,2) + Gaussian noise of per-coord std
    `sigma_norm` (= gps_sigma_m / span_m, so the noise is gps_sigma_m METERS). conf=1
    flags "prior present"; the network learns how much to trust it at the trained
    sigma. generator!=None -> reproducible noise (used at eval)."""
    if generator is None:
        noise = torch.randn_like(xy) * sigma_norm
    else:
        noise = torch.randn(xy.shape, generator=generator, device=xy.device,
                            dtype=xy.dtype) * sigma_norm
    noisy = (xy + noise).clamp(min=float(min(lo, hi)), max=float(max(lo, hi)))
    conf = torch.ones(xy.shape[0], 1, device=xy.device, dtype=xy.dtype)
    return torch.cat([noisy, conf], dim=1)


# ------------------------------------------------------------------ evaluate
@torch.no_grad()
def evaluate(net, loader, feed, device, snr_db=None, use_magnitude=True, snr_cal=None,
             external_prior=False, gps_sigma_m=5.0):
    """Return dict with NMSE(dB) and loc MAE/median (m).

    snr_db=None -> clean input. If `snr_cal` (a link-budget calibration dict) is
    given it overrides snr_db: each UE is noised at its own physical SNR derived
    from its log-magnitude side-info.
    """
    net.eval()
    nmse_all, errs, sig_m_all, errs_r1 = [], [], [], []
    # normalized->meters scale per coord (pos_norm is a linear map, see denorm_xy)
    lo, hi = feed.pos_norm
    span_m = (np.asarray(feed.xy_max) - np.asarray(feed.xy_min)) / (hi - lo)
    # external-prior eval: fixed-seed noise so the reported MAE/NMSE is reproducible
    sigma_norm_t = gen = None
    if external_prior:
        sigma_norm_t = torch.tensor(gps_sigma_m / span_m, dtype=torch.float32, device=device)
        gen = torch.Generator(device=device).manual_seed(12345)
    for batch in loader:
        ch, xy = batch[0].to(device), batch[1].to(device)
        mag = batch[2].to(device) if use_magnitude else None
        if snr_cal is not None:
            x_in = add_awgn(ch, _snr_from_batch(mag, snr_cal))
        elif snr_db is None:
            x_in = ch
        else:
            x_in = add_awgn(ch, snr_db)
        if external_prior:
            prior = _make_external_prior(xy, sigma_norm_t, lo, hi, generator=gen)
            out = net(x_in, mag, prior=prior)
        else:
            out = net(x_in, mag)
        nmse_all.append(nmse_per_sample(out["csi"], ch).cpu().numpy())
        # MAE is always on the predicted mean (out["xy"]), prob head or not
        p = denorm_xy(out["xy"].cpu().numpy(), feed.xy_min, feed.xy_max, feed.pos_norm)
        t = denorm_xy(xy.cpu().numpy(), feed.xy_min, feed.xy_max, feed.pos_norm)
        errs.append(np.linalg.norm(p - t, axis=1))
        if "xy_logvar" in out:                       # probabilistic head: sigma in meters
            sig_norm = torch.exp(0.5 * out["xy_logvar"]).cpu().numpy()
            sig_m_all.append(sig_norm * span_m)      # per-coord normalized sigma -> meters
        if "xy_r1" in out:                           # self-aided: round-1 (pre-refinement) MAE
            p1 = denorm_xy(out["xy_r1"].cpu().numpy(), feed.xy_min, feed.xy_max, feed.pos_norm)
            errs_r1.append(np.linalg.norm(p1 - t, axis=1))
    nmse = np.concatenate(nmse_all)
    errs = np.concatenate(errs)
    res = {
        "nmse_db": float(10 * np.log10(nmse.mean())),
        "loc_mae_m": float(errs.mean()),
        "loc_p50_m": float(np.median(errs)),
        "loc_p67_m": float(np.percentile(errs, 67)),   # TR 38.843 sec 6.4.1 optional set
        "loc_p80_m": float(np.percentile(errs, 80)),   # ({50,67,80}% + 90% baseline)
        "loc_p90_m": float(np.percentile(errs, 90)),
    }
    if sig_m_all:                                    # mean predicted sigma (meters), prob head
        res["loc_sigma_m"] = float(np.concatenate(sig_m_all).mean())
    if errs_r1:                                      # round-1 MAE -> refinement gain = r1 - mae
        res["loc_mae_r1_m"] = float(np.concatenate(errs_r1).mean())
    return res


# --------------------------------------------------------------------- train
def train_multitask(data_dir, encoded_dim=256, epochs=120, lr=1e-3, batch_size=32,
                    warmup_epochs=15, snr_train=(0.0, 20.0), snr_val=10.0,
                    angular_dft=True, use_magnitude=True, loc_source="bottleneck",
                    weighting="uncertainty", lambda_rec=1.0, n_refine_nets=5,
                    backbone="csinet", loc_dropout=0.0, weight_decay=1e-4,
                    task="joint", seed=42, save_path=None, verbose=True, code_bits=None,
                    snr_model="uniform", snr_median_db=10.0, snr_clip=(-10.0, 40.0),
                    tx_power_dbm=None, noise_floor_dbm=None, noise_figure_db=7.0,
                    training_schedule="joint", staged_splits=(0.4, 0.2, 0.4),
                    staged_ft_lr_factor=0.1, loc_fourier_features=0, loc_fourier_scale=10.0,
                    loc_loss="mse", self_aided=False, self_aided_aux_weight=0.5,
                    self_aided_gate_scale=0.15, loc_sigma_weight=1.0,
                    loc_contrast_weight=0.0, loc_contrast_mode="distance",
                    loc_contrast_margin=0.3,
                    split_mode="random", split_block_m=25.0, split_margin_m=5.0,
                    external_prior=False, gps_sigma_m=5.0, prior_residual=False,
                    beam_loss_weight=0.0, beam_snr_db=20.0, beam_K=4, beam_sc_stride=8,
                    csi_repr="explicit", recon_loss="nmse"):
    """task: 'joint' (both heads), 'recon' (CSI feedback only), 'loc' (localization only).
    Single-task modes use the identical encoder, so the comparison is controlled.

    snr_model: 'uniform' -> every UE noised to the same SNR (snr_train range in
    training, snr_val at eval). 'linkbudget' -> each UE noised at its own physical
    SNR from a link budget (spread set by path loss); realistic since far/indoor
    UEs are inherently noisier. Link-budget OFFSET is set two ways:
      - physical: pass tx_power_dbm (+ noise_floor_dbm, else auto = -174 +
        10log10(BW from meta) + noise_figure_db). Quotes a real radio operating point.
      - median-anchor (default): pin the train-median UE to snr_median_db. Uses only
        Sionna's *relative* gains, sidestepping array-gain bookkeeping in ||H||^2.

    training_schedule (task='joint' only): 'joint' = single-step joint with a
    recon-only warmup (uncertainty weighting). 'staged' = Guo et al. (TWC 2024,
    FLnet) 3-step recipe to avoid the conflicting-update negative transfer:
      P1 train encoder+decoder on recon only;
      P2 FREEZE encoder, train loc head on the frozen codeword (same LR);
      P3 unfreeze, joint fine-tune at lr*staged_ft_lr_factor.
    staged_splits = fraction of epochs in (P1, P2, P3)."""
    assert task in ("joint", "recon", "loc")
    assert snr_model in ("uniform", "linkbudget")
    assert training_schedule in ("joint", "staged")
    assert loc_loss in ("mse", "nll", "nll_decoupled")
    assert csi_repr in ("explicit", "precoding")
    assert recon_loss in ("nmse", "sgcs")
    # self-aided ISAC (roadmap #1) needs the probabilistic head for its gate; it
    # forces a probabilistic loc loss so round-1 sigma exists to gate the prior.
    # Default to the DECOUPLED variant (MSE mean-balance + detached sigma head),
    # which keeps recon<->loc conditioned (raw NLL's large scale collapses recon).
    if self_aided:
        assert task == "joint", "self_aided requires task='joint' (both heads in the loop)"
        if loc_loss == "mse":
            loc_loss = "nll_decoupled"
    # external_prior (roadmap #1, EXTERNAL-info counterpart): a genuine coarse position
    # prior fed in for the joint task. Mutually exclusive with self_aided.
    if external_prior:
        assert task == "joint", "external_prior requires task='joint'"
        assert not self_aided, "external_prior and self_aided are mutually exclusive"
    # nll / nll_decoupled need the probabilistic head (mean + log-variance outputs);
    # nll_decoupled additionally puts sigma on a detached passive head.
    loc_prob = loc_loss in ("nll", "nll_decoupled")
    loc_sigma_detached = loc_loss == "nll_decoupled"
    staged = training_schedule == "staged"
    assert not (staged and task != "joint"), "staged schedule requires task='joint'"
    do_rec = task in ("joint", "recon")
    do_loc = task in ("joint", "loc")
    # precoding-aware (MU-MIMO sum-rate) reconstruction loss needs the antenna grid
    beam_rows = beam_cols = None
    if beam_loss_weight > 0.0:
        assert do_rec, "beam_loss_weight needs a reconstruction task"
        assert angular_dft, "beam loss assumes angular_dft (known UPA antenna grid)"
        with open(os.path.join(data_dir, "meta.json")) as f:
            _bm = json.load(f)
        beam_rows, beam_cols = int(_bm["n_tx_rows"]), int(_bm["n_tx_cols"])
    # SGCS (precoding-aware) reconstruction loss likewise needs the UPA antenna grid
    recon_rows = recon_cols = None
    if recon_loss == "sgcs":
        assert do_rec, "recon_loss='sgcs' needs a reconstruction task"
        assert angular_dft, "sgcs loss assumes angular_dft (known UPA antenna grid)"
        with open(os.path.join(data_dir, "meta.json")) as f:
            _rm = json.load(f)
        recon_rows, recon_cols = int(_rm["n_tx_rows"]), int(_rm["n_tx_cols"])
    set_random_state(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tr, va, te = build_multitask_feeds(
        data_dir, angular_dft=angular_dft, use_magnitude=use_magnitude, seed=seed,
        split_mode=split_mode, split_block_m=split_block_m, split_margin_m=split_margin_m,
        csi_repr=csi_repr)
    Nc, Nt = tr.channel.shape[1], tr.channel.shape[2]
    train_loader = DataLoader(tr, batch_size=batch_size, shuffle=True, drop_last=True)
    val_loader = DataLoader(va, batch_size=batch_size)
    test_loader = DataLoader(te, batch_size=batch_size)

    # link-budget per-UE SNR: SNR_i = offset_db + 20*log_mag_i  (= P_tx + gain - Nfloor)
    snr_cal = None
    if snr_model == "linkbudget":
        assert use_magnitude, "snr_model='linkbudget' needs use_magnitude=True (log-mag side-info)"
        raw_tr = tr.mag[tr.indices] * tr.mag_std + tr.mag_mean        # log10(fro) on train
        gain_db_tr = 20.0 * raw_tr                                   # 10log10||H||^2 per UE (dB)
        if tx_power_dbm is not None:                                  # physical anchor
            if noise_floor_dbm is None:
                with open(os.path.join(data_dir, "meta.json")) as f:
                    bw = float(json.load(f)["bandwidth"])
                noise_floor_dbm = -174.0 + 10.0 * np.log10(bw) + noise_figure_db
            offset_db = float(tx_power_dbm - noise_floor_dbm)
            anchor = f"physical P_tx={tx_power_dbm:g}dBm Nfloor={noise_floor_dbm:.1f}dBm"
        else:                                                        # median anchor (default)
            offset_db = float(snr_median_db - np.median(gain_db_tr))
            anchor = f"median UE->{snr_median_db:g}dB (implied Nfloor-P_tx={-offset_db:.1f}dB)"
        snr_cal = dict(mag_mean=tr.mag_mean, mag_std=tr.mag_std,
                       offset_db=offset_db, snr_clip=tuple(snr_clip), anchor=anchor)
        if verbose:
            s = np.clip(offset_db + gain_db_tr, snr_clip[0], snr_clip[1])
            print(f"[linkbudget] anchor: {anchor}\n"
                  f"[linkbudget] per-UE SNR (train): p10={np.percentile(s,10):.1f} "
                  f"median={np.median(s):.1f} p90={np.percentile(s,90):.1f} "
                  f"min={s.min():.1f} max={s.max():.1f} dB (clip {snr_clip[0]:g}..{snr_clip[1]:g})")

    net = MultiTaskAE(encoded_dim, Nc, Nt, backbone=backbone, n_refine_nets=n_refine_nets,
                      use_magnitude=use_magnitude, loc_dropout=loc_dropout,
                      loc_source=loc_source, code_bits=code_bits,
                      loc_fourier_features=loc_fourier_features,
                      loc_fourier_scale=loc_fourier_scale, loc_prob=loc_prob,
                      self_aided=self_aided,
                      self_aided_gate_scale=self_aided_gate_scale,
                      loc_sigma_detached=loc_sigma_detached,
                      external_prior=external_prior, prior_residual=prior_residual).to(device)
    # per-coord normalized noise std for the external GPS prior (= gps_sigma_m meters)
    ext_sigma_norm = None
    if external_prior:
        _lo, _hi = tr.pos_norm
        _span_m = (np.asarray(tr.xy_max) - np.asarray(tr.xy_min)) / (_hi - _lo)
        ext_sigma_norm = torch.tensor(gps_sigma_m / _span_m, dtype=torch.float32, device=device)
    params = list(net.parameters())
    uw = None
    if weighting == "uncertainty" and task == "joint":
        uw = UncertaintyWeighting(2).to(device)
        params += list(uw.parameters())
    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    # staged (FLnet-style) 3-phase schedule: rebuild the optimizer / freeze sets per phase
    p2_start = p3_start = epochs
    if staged:
        e1 = max(1, round(staged_splits[0] * epochs))
        e2 = max(1, round(staged_splits[1] * epochs))
        p2_start, p3_start = e1, min(e1 + e2, epochs)

        def _phase_setup(phase):
            """Freeze the right modules and return a fresh optimizer + LR for `phase`."""
            for p in net.parameters():
                p.requires_grad = True
            if phase == 2:                                   # freeze encoder+decoder, train loc head
                for p in net.encoder.parameters(): p.requires_grad = False
                for p in net.decoder.parameters(): p.requires_grad = False
                plist, cur_lr = list(net.loc_head.parameters()), lr
            elif phase == 3:                                 # unfreeze all, low-LR joint fine-tune
                plist, cur_lr = list(net.parameters()), lr * staged_ft_lr_factor
                if uw is not None:
                    plist += list(uw.parameters())
            else:                                            # phase 1: recon (encoder+decoder)
                plist = list(net.encoder.parameters()) + list(net.decoder.parameters())
                cur_lr = lr
            opt = torch.optim.AdamW([p for p in plist if p.requires_grad],
                                    lr=cur_lr, weight_decay=weight_decay)
            return opt, cur_lr
        cur_phase = 0

    if verbose:
        sched_tag = (f"staged P1<{p2_start} P2<{p3_start} P3(lrx{staged_ft_lr_factor})"
                     if staged else "joint")
        print(f"device={device}  backbone={backbone}  Nc={Nc} Nt={Nt}  "
              f"eta=1/{2*Nc*Nt//encoded_dim}  task={task}  "
              f"train/val/test={len(tr)}/{len(va)}/{len(te)}  weighting={weighting}  "
              f"schedule={sched_tag}")

    # select best by the task's primary metric (loc MAE if localizing, else NMSE)
    best_key = "loc_mae_m" if do_loc else "nmse_db"
    best = {best_key: float("inf")}
    history = []
    progress_path = (save_path + ".progress.json") if save_path else None
    t0 = time.time()
    for epoch in range(epochs):
        net.train()
        if staged:
            phase = 1 if epoch < p2_start else (2 if epoch < p3_start else 3)
            if phase != cur_phase:
                optimizer, _ = _phase_setup(phase)
                cur_phase = phase
            loc_on = phase >= 2
        else:
            # joint uses a recon-only warmup; single-task 'loc' has the head on from start
            loc_on = do_loc and (task != "joint" or epoch >= warmup_epochs)
        agg = {"l_rec": 0.0, "l_loc": 0.0, "l_con": 0.0, "l_beam": 0.0, "n": 0}
        for batch in train_loader:
            ch, xy = batch[0].to(device), batch[1].to(device)
            mag = batch[2].to(device) if use_magnitude else None

            snr_b = _snr_from_batch(mag, snr_cal) if snr_cal is not None else snr_train
            x_in = add_awgn(ch, snr_b)            # noisy feedback observation
            if external_prior:                    # genuine external coarse-position prior
                prior = _make_external_prior(xy, ext_sigma_norm, tr.pos_norm[0], tr.pos_norm[1])
                out = net(x_in, mag, prior=prior)
            else:
                out = net(x_in, mag)              # target = clean ch (denoising)

            if recon_loss == "sgcs":               # precoding-aware (Option-1b) objective
                l_rec = sgcs_loss(out["csi"], ch, recon_rows, recon_cols,
                                  angular_dft=angular_dft)
            else:                                  # NMSE on the (explicit or precoding) target
                l_rec = nmse_per_sample(out["csi"], ch).mean()
            l_sigma = None
            if loc_loss == "nll":                 # coupled Gaussian NLL (mean+sigma share head)
                l_loc = gaussian_nll(out["xy"], out["xy_logvar"], xy)
            elif loc_loss == "nll_decoupled":     # MSE balances recon<->loc; sigma fit separately
                l_loc = F.mse_loss(out["xy"], xy)
                l_sigma = gaussian_nll(out["xy"].detach(), out["xy_logvar"], xy)
            else:                                 # plain MSE point estimate
                l_loc = F.mse_loss(out["xy"], xy)
            if self_aided:                        # anchor the round-1 estimate (it feeds the prior)
                l_rec = l_rec + self_aided_aux_weight * nmse_per_sample(out["csi_r1"], ch).mean()
                if loc_loss == "nll_decoupled":
                    l_loc = l_loc + self_aided_aux_weight * F.mse_loss(out["xy_r1"], xy)
                    l_sigma = l_sigma + self_aided_aux_weight * gaussian_nll(
                        out["xy_r1"].detach(), out["xy_logvar_r1"], xy)
                else:
                    l_loc = l_loc + self_aided_aux_weight * gaussian_nll(
                        out["xy_r1"], out["xy_logvar_r1"], xy)

            if task == "recon":
                loss = l_rec
            elif task == "loc":
                loss = l_loc
            elif staged and phase == 1:
                loss = l_rec                       # staged P1: recon only
            elif staged and phase == 2:
                loss = l_loc                       # staged P2: loc head on frozen codeword
            elif not loc_on:
                loss = l_rec                       # joint: reconstruction-only warm-up
            elif weighting == "uncertainty":
                loss = uw([l_rec, l_loc])          # joint / staged P3
            else:
                loss = lambda_rec * l_rec + l_loc
            # decoupled sigma term trains only the detached logvar head (no effect on
            # the recon<->loc balance); add it whenever the loc head is active
            if l_sigma is not None and loc_on:
                loss = loss + loc_sigma_weight * l_sigma
            # channel-charting / contrastive spatial regularizer on the loc embedding
            # (auxiliary; outside the recon<->loc weighting). Attacks the geographic
            # generalization gap (see diag_identifiability).
            l_con = None
            if loc_contrast_weight > 0.0 and loc_on:
                if loc_contrast_mode == "triplet":
                    l_con = triplet_charting_loss(out["loc_emb"], xy, margin=loc_contrast_margin)
                else:
                    l_con = charting_loss(out["loc_emb"], xy)
                loss = loss + loc_contrast_weight * l_con

            # precoding-aware MU-MIMO sum-rate loss (the geometry-preserving fix).
            # Skipped in staged P2 (encoder/decoder frozen) where recon is not trained.
            l_beam = None
            if beam_loss_weight > 0.0 and not (staged and phase == 2):
                l_beam = mu_mimo_rate_loss(out["csi"], ch, beam_rows, beam_cols,
                                           angular_dft=angular_dft, K=beam_K,
                                           snr_db=beam_snr_db, sc_stride=beam_sc_stride)
                loss = loss + beam_loss_weight * l_beam

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            agg["l_rec"] += l_rec.item() * ch.size(0)
            agg["l_loc"] += l_loc.item() * ch.size(0)
            if l_con is not None:
                agg["l_con"] += l_con.item() * ch.size(0)
            if l_beam is not None:
                agg["l_beam"] += l_beam.item() * ch.size(0)
            agg["n"] += ch.size(0)
        if not staged:
            scheduler.step()                       # staged uses constant LR per phase

        val = evaluate(net, val_loader, va, device, snr_db=snr_val,
                       use_magnitude=use_magnitude, snr_cal=snr_cal,
                       external_prior=external_prior, gps_sigma_m=gps_sigma_m)
        rec = {"epoch": epoch, "loc_on": loc_on,
               "train_nmse_db": 10 * np.log10(max(agg["l_rec"] / agg["n"], 1e-12)),
               **{f"val_{k}": v for k, v in val.items()}}
        if uw is not None:
            rec["w_rec"], rec["w_loc"] = uw.weights()
        history.append(rec)

        track = loc_on if do_loc else True   # recon-only tracks from epoch 0
        improved = track and val[best_key] < best[best_key]
        if improved:
            best = {**val, "epoch": epoch}
            if save_path:
                os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
                torch.save({"model": net.state_dict(), "epoch": epoch,
                            "cfg": dict(encoded_dim=encoded_dim, Nc=Nc, Nt=Nt,
                                        angular_dft=angular_dft, use_magnitude=use_magnitude,
                                        loc_source=loc_source, backbone=backbone,
                                        code_bits=code_bits,
                                        loc_fourier_features=loc_fourier_features,
                                        loc_fourier_scale=loc_fourier_scale,
                                        loc_prob=loc_prob, loc_loss=loc_loss,
                                        loc_sigma_detached=loc_sigma_detached,
                                        self_aided=self_aided,
                                        self_aided_gate_scale=self_aided_gate_scale,
                                        loc_contrast_weight=loc_contrast_weight,
                                        loc_contrast_mode=loc_contrast_mode,
                                        loc_contrast_margin=loc_contrast_margin,
                                        split_mode=split_mode,
                                        external_prior=external_prior,
                                        gps_sigma_m=gps_sigma_m,
                                        prior_residual=prior_residual,
                                        csi_repr=csi_repr, recon_loss=recon_loss)}, save_path)

        # ---- per-epoch progress (bar + ETA), printed every epoch -----------
        elapsed = time.time() - t0
        sec_per_ep = elapsed / (epoch + 1)
        eta = sec_per_ep * (epochs - epoch - 1)
        bar, frac = _epoch_bar(epoch, epochs)
        if verbose:
            tag = (f"P{phase}" if staged else ("warmup" if not loc_on else task[:5]))
            metric = (f"loc {val['loc_mae_m']:5.1f}m(p50 {val['loc_p50_m']:.1f})"
                      if do_loc else f"NMSE {val['nmse_db']:6.2f}dB")
            if do_loc and "loc_sigma_m" in val:
                metric += f"[sig{val['loc_sigma_m']:.1f}m]"
            if loc_contrast_weight > 0.0 and loc_on:
                metric += f"[con{agg['l_con']/max(agg['n'],1):.3f}]"
            if beam_loss_weight > 0.0:
                metric += f"[beam{agg['l_beam']/max(agg['n'],1):.3f}]"
            star = " *" if improved else ""
            print(f"[{epoch+1:3d}/{epochs}|{tag}] [{bar}] {frac*100:3.0f}% | {metric} | "
                  f"{sec_per_ep:4.1f}s/ep | elapsed {_fmt_hms(elapsed)} | "
                  f"ETA {_fmt_hms(eta)}{star}", flush=True)
        if progress_path:
            with open(progress_path, "w") as pf:
                json.dump(dict(task=task, epoch=epoch + 1, epochs=epochs, frac=frac,
                               best_key=best_key, best_val=best.get(best_key),
                               val_nmse_db=val["nmse_db"], val_loc_mae_m=val["loc_mae_m"],
                               val_loc_p50_m=val["loc_p50_m"], sec_per_epoch=sec_per_ep,
                               elapsed_s=elapsed, eta_s=eta, done_flag=False,
                               updated=time.strftime("%Y-%m-%d %H:%M:%S")), pf, indent=2)

    test = evaluate(net, test_loader, te, device, snr_db=snr_val,
                    use_magnitude=use_magnitude, snr_cal=snr_cal,
                    external_prior=external_prior, gps_sigma_m=gps_sigma_m)
    if progress_path:
        with open(progress_path, "w") as pf:
            json.dump(dict(task=task, epoch=epochs, epochs=epochs, frac=1.0,
                           best_key=best_key, best_val=best.get(best_key),
                           test_nmse_db=test["nmse_db"], test_loc_mae_m=test["loc_mae_m"],
                           test_loc_p50_m=test["loc_p50_m"], elapsed_s=time.time() - t0,
                           eta_s=0.0, done_flag=True,
                           updated=time.strftime("%Y-%m-%d %H:%M:%S")), pf, indent=2)
    if verbose:
        print(f"\n[task={task}] BEST val {best_key}={best.get(best_key, float('nan')):.2f} "
              f"@epoch {best.get('epoch','-')}")
        snr_tag = (f"linkbudget[{snr_cal['anchor']}]" if snr_cal is not None
                   else f"{snr_val}dB")
        print(f"TEST @SNR={snr_tag}: NMSE {test['nmse_db']:.2f} dB | "
              f"loc MAE {test['loc_mae_m']:.1f} m (CDF p50 {test['loc_p50_m']:.1f} / "
              f"p67 {test['loc_p67_m']:.1f} / p80 {test['loc_p80_m']:.1f} / p90 {test['loc_p90_m']:.1f})")
    return {"net": net, "history": history, "best": best, "test": test,
            "feeds": (tr, va, te), "snr_cal": snr_cal}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="data/rt_munich_64ant_200ue")
    ap.add_argument("--encoded_dim", type=int, default=256)
    ap.add_argument("--epochs", type=int, default=120)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--warmup_epochs", type=int, default=15)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weighting", default="uncertainty", choices=["uncertainty", "fixed"])
    ap.add_argument("--lambda_rec", type=float, default=1.0,
                    help="fixed weighting: total = lambda_rec*l_rec + l_loc. Lower "
                         "lambda_rec => loc-priority operating point (0.001 ~= best joint loc)")
    ap.add_argument("--backbone", default="csinet", choices=["csinet", "transformer", "swin"])
    ap.add_argument("--task", default="joint", choices=["joint", "recon", "loc"])
    ap.add_argument("--loc_dropout", type=float, default=0.0)
    ap.add_argument("--loc_source", default="bottleneck", choices=["bottleneck", "decoder"])
    ap.add_argument("--no_magnitude", action="store_true")
    ap.add_argument("--no_angular_dft", action="store_true")
    ap.add_argument("--code_bits", type=int, default=None,
                    help="quantize codeword to N bits/element (trained, STE). None=continuous")
    ap.add_argument("--snr_model", default="uniform", choices=["uniform", "linkbudget"],
                    help="uniform=same SNR for every UE; linkbudget=per-UE SNR from path loss")
    ap.add_argument("--snr_median_db", type=float, default=10.0,
                    help="linkbudget median-anchor: SNR (dB) pinned to the median UE")
    ap.add_argument("--snr_clip", type=float, nargs=2, default=[-10.0, 40.0],
                    help="linkbudget: clamp per-UE SNR to [lo hi] dB")
    ap.add_argument("--tx_power_dbm", type=float, default=None,
                    help="linkbudget physical anchor: gNB EIRP (dBm). Set this to use a "
                         "real link budget instead of the median anchor")
    ap.add_argument("--noise_floor_dbm", type=float, default=None,
                    help="linkbudget physical: noise floor (dBm). Default auto = -174 "
                         "+ 10log10(BW) + noise_figure_db")
    ap.add_argument("--noise_figure_db", type=float, default=7.0,
                    help="linkbudget physical: receiver noise figure (dB) for auto noise floor")
    ap.add_argument("--training_schedule", default="joint", choices=["joint", "staged"],
                    help="joint=single-step (warmup+uncertainty); staged=FLnet 3-step "
                         "(recon -> freeze-encoder+loc-head -> low-LR joint fine-tune)")
    ap.add_argument("--staged_splits", type=float, nargs=3, default=[0.4, 0.2, 0.4],
                    help="staged: epoch fractions for (P1 recon, P2 loc-head, P3 fine-tune)")
    ap.add_argument("--staged_ft_lr_factor", type=float, default=0.1,
                    help="staged: P3 fine-tune LR = lr * this factor")
    ap.add_argument("--loc_fourier_features", type=int, default=0,
                    help="loc head: N random Fourier features (0=plain MLP). Lifts the "
                         "input so the head can fit the high-frequency CSI->position map")
    ap.add_argument("--loc_fourier_scale", type=float, default=10.0,
                    help="loc head: std of the fixed Fourier projection (frequency bandwidth)")
    ap.add_argument("--loc_loss", default="mse", choices=["mse", "nll", "nll_decoupled"],
                    help="loc loss: mse=point regression (default); nll=coupled Gaussian "
                         "NLL (mean+sigma share the head -- large NLL scale can collapse "
                         "recon under fixed weighting); nll_decoupled=MSE mean-balance + "
                         "detached sigma head (keeps recon<->loc conditioned; recommended "
                         "for self_aided)")
    ap.add_argument("--loc_sigma_weight", type=float, default=1.0,
                    help="nll_decoupled: weight on the detached sigma-fitting term (only "
                         "updates the passive logvar head; no effect on recon<->loc balance)")
    ap.add_argument("--self_aided", action="store_true",
                    help="roadmap #1: GPS-free self-aided ISAC. 2nd refinement round "
                         "feeds the confidence-gated round-1 position back as a coarse "
                         "prior into decoder+loc head. Forces --loc_loss nll, task=joint")
    ap.add_argument("--self_aided_aux_weight", type=float, default=0.5,
                    help="self_aided: weight of the round-1 anchor loss (keeps the "
                         "fed-back prior estimate accurate)")
    ap.add_argument("--self_aided_gate_scale", type=float, default=0.15,
                    help="self_aided: confidence-gate scale sigma0 (normalized units); "
                         "round-1 estimates with sigma>>sigma0 are discounted toward centre")
    ap.add_argument("--loc_contrast_weight", type=float, default=0.0,
                    help="channel-charting/contrastive spatial loss weight on the loc "
                         "embedding (0=off). Makes latent-distance ~ spatial-distance to "
                         "improve geographic-split generalization (see diag_identifiability)")
    ap.add_argument("--loc_contrast_mode", default="distance", choices=["distance", "triplet"],
                    help="charting loss form: distance=global pairwise distance-matching; "
                         "triplet=batch-hard mined triplet (local-neighborhood focus)")
    ap.add_argument("--loc_contrast_margin", type=float, default=0.3,
                    help="triplet mode: margin in unit-norm embedding-distance units")
    ap.add_argument("--split_mode", default="random", choices=["random", "geographic"],
                    help="random=permutation split; geographic=blocked split (held-out 25m "
                         "cells + 5m guard) = the honest loc-generalization test")
    ap.add_argument("--beam_loss_weight", type=float, default=0.0,
                    help="precoding-aware MU-MIMO RZF sum-rate reconstruction loss weight "
                         "(0=off, MSE-only baseline). Preserves inter-user geometry for nulling")
    ap.add_argument("--beam_snr_db", type=float, default=20.0,
                    help="transmit SNR (dB) at which the RZF sum-rate loss is scored")
    ap.add_argument("--beam_K", type=int, default=4, help="co-scheduled users in the beam loss")
    ap.add_argument("--beam_sc_stride", type=int, default=8,
                    help="subcarrier stride for the beam loss (speed/variance tradeoff)")
    ap.add_argument("--csi_repr", default="explicit", choices=["explicit", "precoding"],
                    help="CSI feedback target (TR 38.843 sec 7.1.2): explicit=channel matrix "
                         "in angular-delay (Option 2b, default); precoding=per-subcarrier "
                         "precoding matrix (Option 1b, what eType-II quantizes)")
    ap.add_argument("--recon_loss", default="nmse", choices=["nmse", "sgcs"],
                    help="reconstruction loss: nmse (default) or sgcs (precoding-aware, "
                         "1-SGCS; the Option-1b objective, pairs with --csi_repr precoding)")
    ap.add_argument("--save_path", default=None)
    args = ap.parse_args()

    train_multitask(
        data_dir=args.data_dir, encoded_dim=args.encoded_dim, epochs=args.epochs,
        batch_size=args.batch_size, warmup_epochs=args.warmup_epochs, lr=args.lr,
        weighting=args.weighting, lambda_rec=args.lambda_rec,
        loc_source=args.loc_source, backbone=args.backbone,
        task=args.task, loc_dropout=args.loc_dropout,
        use_magnitude=not args.no_magnitude, angular_dft=not args.no_angular_dft,
        code_bits=args.code_bits, save_path=args.save_path,
        snr_model=args.snr_model, snr_median_db=args.snr_median_db,
        snr_clip=tuple(args.snr_clip), tx_power_dbm=args.tx_power_dbm,
        noise_floor_dbm=args.noise_floor_dbm, noise_figure_db=args.noise_figure_db,
        training_schedule=args.training_schedule, staged_splits=tuple(args.staged_splits),
        staged_ft_lr_factor=args.staged_ft_lr_factor,
        loc_fourier_features=args.loc_fourier_features, loc_fourier_scale=args.loc_fourier_scale,
        loc_loss=args.loc_loss, self_aided=args.self_aided,
        self_aided_aux_weight=args.self_aided_aux_weight,
        self_aided_gate_scale=args.self_aided_gate_scale,
        loc_sigma_weight=args.loc_sigma_weight,
        loc_contrast_weight=args.loc_contrast_weight,
        loc_contrast_mode=args.loc_contrast_mode,
        loc_contrast_margin=args.loc_contrast_margin,
        split_mode=args.split_mode,
        beam_loss_weight=args.beam_loss_weight, beam_snr_db=args.beam_snr_db,
        beam_K=args.beam_K, beam_sc_stride=args.beam_sc_stride,
        csi_repr=args.csi_repr, recon_loss=args.recon_loss)
