"""
Data Feed

This module provides a DataFeed class for loading and processing channel data.
It includes functionality for creating samples from direct data input and 
loading them into a PyTorch Dataset.
"""

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from typing import Tuple

def create_samples(direct_data: np.ndarray,
                  indices: np.ndarray = None,
                  num_data_point: int = None, 
                  portion: float = 1.0) -> Tuple[np.ndarray, np.ndarray]:
    """Load and prepare channel data from direct input.
    
    Args:
        direct_data: Direct channel data array (required)
        indices: Specific indices to select from direct_data
        num_data_point: Number of data points to use
        portion: Portion of data to use
        
    Returns:
        Tuple of (channel_data, indices)
    """   
    # Use provided indices or create sequential ones
    data_idx = indices if indices is not None else np.arange(len(direct_data))
    channel_ad_clip = direct_data[data_idx]
    
    channel_ad_clip = np.squeeze(channel_ad_clip)

    # Handle data point selection
    if num_data_point:
        channel_ad_clip = channel_ad_clip[:num_data_point, ...]
        data_idx = data_idx[:num_data_point, ...]
    else:
        num_data = data_idx.shape[0]
        p = int(num_data * portion)
        channel_ad_clip = channel_ad_clip[:p, ...]
        data_idx = data_idx[:p, ...]

    # Apply normalization
    channel_ad_clip /= np.linalg.norm(channel_ad_clip, ord='fro', axis=(-1,-2), keepdims=True)
    channel_ad_clip = channel_ad_clip / np.expand_dims(channel_ad_clip[:, 0, 0] / 
                                                       np.abs(channel_ad_clip[:, 0, 0]), (1,2))

    return channel_ad_clip, data_idx


class DataFeed(Dataset):
    def __init__(self, direct_data: np.ndarray, indices: np.ndarray = None,
                 num_data_point: int = None, portion: float = 1.0):
        """Initialize DataFeed with direct data.
        
        Args:
            direct_data: Direct channel data array (required)
            indices: Specific indices to select from direct_data
            num_data_point: Number of data points to use
            portion: Portion of data to use
        """
        # Get data from create_samples with all parameters
        self.channel_ad_clip, self.data_idx = create_samples(
            direct_data=direct_data,
            indices=indices,
            num_data_point=num_data_point,
            portion=portion
        )

    def __len__(self):
        return len(self.data_idx)

    def __getitem__(self, idx):
        data_idx = self.data_idx[idx, ...]
        channel_ad_clip = self.channel_ad_clip[idx, ...]  # Shape: (1, Nc, Nt)

        data_idx = torch.tensor(data_idx, requires_grad=False)
        channel_ad_clip = torch.tensor(channel_ad_clip, requires_grad=False)
        
        # Convert to real/imag format expected by CsinetPlus
        channel_ad_clip = torch.view_as_real(channel_ad_clip)  # Shape: (1, Nc, Nt, 2)
        
        # Move real/imag dimension to front and remove singleton dimension
        # From (1, Nc, Nt, 2) to (2, Nc, Nt)
        channel_ad_clip = channel_ad_clip.squeeze(0).permute(2, 0, 1)  # Shape: (2, Nc, Nt)
        
        return channel_ad_clip.float(), data_idx.long()


# =====================================================================
# Multi-task RT data feed: paired (CSI, [X,Y], magnitude) for the
# joint CSI-feedback + localization model. Loads the Sionna-RT shards
# produced by rt_localization_data_gen.py.
# =====================================================================

import os
import glob
import json


def load_rt_shards(data_dir: str):
    """Load + concatenate every shard_*.npz in `data_dir`, plus meta.json.

    Returns (H, xy, los, indoor, meta):
      H      complex64 (M, n_ant, n_taps)  — delay-domain CSI (already freq->delay
             transformed and truncated at generation time)
      xy     float32   (M, 2)              — UE [X, Y] in meters
      los    bool      (M,)
      indoor bool      (M,)
      meta   dict (parsed meta.json: n_tx_rows/cols, xy_min/xy_max, ...)
    """
    shards = sorted(glob.glob(os.path.join(data_dir, "shard_*.npz")))
    if not shards:
        raise FileNotFoundError(f"No shard_*.npz found in {data_dir}")
    H, xy, los, indoor = [], [], [], []
    for s in shards:
        z = np.load(s)
        H.append(z["H"]); xy.append(z["xy"]); los.append(z["los"]); indoor.append(z["indoor"])
    H = np.concatenate(H).astype(np.complex64)
    xy = np.concatenate(xy).astype(np.float32)
    los = np.concatenate(los).astype(bool)
    indoor = np.concatenate(indoor).astype(bool)
    with open(os.path.join(data_dir, "meta.json")) as f:
        meta = json.load(f)
    return H, xy, los, indoor, meta


def angular_dft_upa(H: np.ndarray, n_rows: int, n_cols: int) -> np.ndarray:
    """Unitary 2D-DFT over the UPA antenna grid -> angular(-elevation/azimuth) domain.

    H: (..., n_ant, n_taps) with n_ant == n_rows*n_cols (row-major, Sionna order).
    Sparsifies the spatial axis and yields a cleaner localization fingerprint
    (AiANet-style angle-delay map). Leaves the delay axis untouched.
    """
    *batch, n_ant, n_taps = H.shape
    assert n_ant == n_rows * n_cols, f"{n_ant} != {n_rows}x{n_cols}"
    Hg = H.reshape(*batch, n_rows, n_cols, n_taps)
    Hg = np.fft.fft2(Hg, axes=(-3, -2), norm="ortho")
    return Hg.reshape(*batch, n_ant, n_taps).astype(np.complex64)


def normalize_csi(H: np.ndarray, eps: float = 1e-12):
    """Per-sample Frobenius normalization + global-phase removal.

    Returns (H_norm, log_mag):
      H_norm  complex64, unit Frobenius norm, common phase removed
      log_mag float32 (M,) = log10 of the original Frobenius norm — the
              path-loss / distance cue that normalization would otherwise
              destroy (kept as side-info for the localization head, per
              context-project.md sec 1.2 / 3.3).

    Phase reference = the strongest |element| (robust in NLOS, where the
    [0,0] tap used by the reference create_samples is often ~0).
    """
    M = H.shape[0]
    fro = np.linalg.norm(H.reshape(M, -1), axis=1)              # (M,)
    Hn = H / (fro[:, None, None] + eps)
    flat = Hn.reshape(M, -1)
    idx = np.argmax(np.abs(flat), axis=1)
    ref = flat[np.arange(M), idx]
    ref_phase = ref / (np.abs(ref) + eps)
    Hn = Hn / ref_phase[:, None, None]
    log_mag = np.log10(fro + eps).astype(np.float32)
    return Hn.astype(np.complex64), log_mag


def add_estimation_noise(H, snr_db, seed=0):
    """Realistic channel-ESTIMATION error on the raw physical channel (38.843 EVM).

    Emulates pilot-based (LS/MMSE) CSI-RS channel estimation: the UE never sees the
    true channel, only a noisy estimate H_hat = H + N. Applied to the raw complex
    channel BEFORE angular DFT / Frobenius normalization, so the corrupted estimate
    feeds BOTH the reconstruction representation AND the localization log-magnitude
    (path-loss) cue -- exactly what a real receiver has.

    This is DISTINCT from `multitask_train.add_awgn`, which adds FEEDBACK-link noise to
    the already-normalized channel at the ENCODER INPUT (loc cue stays clean). The two
    are separable stages and may be composed.

    Noise power is set PER UE relative to that UE's own mean channel energy, so `snr_db`
    is a true per-UE effective CSI-RS SNR gamma: E[|H|^2] / E[|N|^2] = 10^(snr_db/10).
    (A per-UE gamma matches the EVM's post-beamforming effective-SNR view; a global noise
    floor -- harsher on weak NLOS UEs -- is the alternative stress variant.)

    H: complex array (M, ...) with UE on axis 0. Returns noisy copy, same shape/dtype.
    """
    rng = np.random.default_rng(seed)
    M = H.shape[0]
    Hf = H.reshape(M, -1)
    p_sig = (np.abs(Hf) ** 2).mean(axis=1, keepdims=True)          # per-UE mean |H|^2
    n_var = p_sig / (10.0 ** (snr_db / 10.0))                      # per complex element
    noise = (rng.standard_normal(Hf.shape) + 1j * rng.standard_normal(Hf.shape))
    noise *= np.sqrt(n_var / 2.0)                                  # split over re/im
    return (Hf + noise).reshape(H.shape).astype(H.dtype)


def precoding_matrix_repr(H_delay, eps=1e-12):
    """Explicit delay-domain channel -> rank-1 PRECODING-MATRIX representation
    (TR 38.843 sec 7.1.2 Option 1b target), still in the angular-delay domain.

    For a single-RX UE the per-subcarrier optimal precoder is the unit channel
    direction h_f / ||h_f|| (the only right singular vector of the 1xNt channel). We
    map the explicit channel H to V by per-SUBCARRIER unit-normalizing the antenna
    vector -- discarding the frequency-selective MAGNITUDE (a nuisance the precoder
    does not use) while KEEPING the natural cross-subcarrier phase so V stays
    delay-compact. The result is a drop-in replacement for the explicit channel in the
    existing `angular_dft_upa` + `normalize_csi` pipeline, so the model autoencodes the
    PRECODING SUBSPACE (what a faithful eType-II quantizes) instead of the full channel
    (Option 2b). This is the sec4c-relevant representation switch.

    H_delay: complex (..., n_ant, n_taps). Returns V_delay (same shape, complex64).
    RANK-1 NOTE: at n_rx=1 the precoder direction == the channel direction, so V and H
    carry near-identical information; the explicit-vs-precoding gap is mainly a rank>1
    effect (38.843 sec 6.2.2.19) -> pair with rank 2/4 for the real payoff.
    """
    Haf = np.fft.fft(H_delay, axis=-1, norm="ortho")            # delay -> subcarrier
    col_norm = np.linalg.norm(Haf, axis=-2, keepdims=True)      # ||h_f|| over antennas
    Vaf = Haf / (col_norm + eps)                                # per-subcarrier unit precoder
    V_delay = np.fft.ifft(Vaf, axis=-1, norm="ortho")          # subcarrier -> delay
    return V_delay.astype(np.complex64)


def precoding_layers_repr(H_delay, n_layers=2, eps=1e-12):
    """RANK-R per-layer PRECODING target from a DUAL-POL (rank>1) channel — Tier-4.

    H_delay: complex (..., n_rx_ant, n_ant, n_taps) (n_rx_ant = UE ports, e.g. 2 for dual-pol).
    Per subcarrier the channel H_f is (n_rx_ant x n_ant); its SVD H_f = U S Vᴴ gives the optimal
    transmit precoders as the top right-singular vectors v_1..v_R (columns of V, length n_ant) —
    the rank-R generalization of `precoding_matrix_repr`'s single unit direction. Each layer is
    mapped back to the delay domain (stays delay-compact). Returns (..., R, n_ant, n_taps)
    complex64: R per-layer precoding-matrix targets, the Option-1b rank-R feedback objective the
    model autoencodes per layer (per-layer SGCS scores each; see mu_mimo_eval.per_layer_sgcs).
    R = min(n_layers, n_rx_ant). Layers are per-subcarrier ORTHONORMAL by construction.
    """
    Haf = np.fft.fft(H_delay, axis=-1, norm="ortho")          # (..., n_rx_ant, n_ant, n_sub)
    Hsc = np.moveaxis(Haf, -1, -3)                             # (..., n_sub, n_rx_ant, n_ant)
    _, _, Vh = np.linalg.svd(Hsc, full_matrices=False)        # Vh: (..., n_sub, k, n_ant), k=n_rx_ant
    R = min(n_layers, Vh.shape[-2])
    V = np.conj(Vh[..., :R, :])                               # columns of V (precoders), (..., n_sub, R, n_ant)
    Vlay = np.moveaxis(V, -3, -1)                             # (..., R, n_ant, n_sub)
    V_delay = np.fft.ifft(Vlay, axis=-1, norm="ortho")       # (..., R, n_ant, n_taps)
    return V_delay.astype(np.complex64)


def denorm_xy(xy_norm, xy_min, xy_max, pos_norm=(0.0, 1.0)):
    """Map normalized coordinates back to meters (for reporting MAE in meters)."""
    lo, hi = pos_norm
    t = (np.asarray(xy_norm) - lo) / (hi - lo)
    return t * (np.asarray(xy_max) - np.asarray(xy_min)) + np.asarray(xy_min)


class MultiTaskDataFeed(Dataset):
    """Dataset yielding (channel (2,Na,Nt), xy (2,)[, mag (1,)][, flags (2,)]).

    Heavy preprocessing (angular DFT, CSI normalization, position/mag scaling)
    is done once on the full set by `build_multitask_feeds`; each split instance
    just indexes the shared, already-processed arrays.
    """

    def __init__(self, channel, xy, mag, los, indoor, indices,
                 use_magnitude=True, return_flags=False,
                 xy_min=None, xy_max=None, pos_norm=(0.0, 1.0),
                 mag_mean=0.0, mag_std=1.0):
        self.channel = channel          # complex64 (M, Na, Nt) processed
        self.xy = xy                    # float32   (M, 2) normalized
        self.mag = mag                  # float32   (M,) standardized log-mag
        self.los = los
        self.indoor = indoor
        self.indices = np.asarray(indices)
        self.use_magnitude = use_magnitude
        self.return_flags = return_flags
        # stored for inverse transforms / reporting
        self.xy_min, self.xy_max, self.pos_norm = xy_min, xy_max, pos_norm
        self.mag_mean, self.mag_std = mag_mean, mag_std

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        j = self.indices[i]
        ch = torch.from_numpy(self.channel[j])                      # complex (Na, Nt)
        ch = torch.view_as_real(ch).permute(2, 0, 1).contiguous().float()  # (2, Na, Nt)
        xy = torch.from_numpy(self.xy[j]).float()                   # (2,)
        out = [ch, xy]
        if self.use_magnitude:
            out.append(torch.tensor([self.mag[j]], dtype=torch.float32))   # (1,)
        if self.return_flags:
            out.append(torch.tensor([self.los[j], self.indoor[j]], dtype=torch.bool))
        return tuple(out)


def build_multitask_feeds(data_dir, split=(0.8, 0.1, 0.1), seed=2,
                          angular_dft=True, n_taps=None, use_magnitude=True,
                          pos_norm=(0.0, 1.0), return_flags=False,
                          min_norm_frac=1e-3, split_mode="random",
                          split_block_m=25.0, split_margin_m=5.0,
                          csi_repr="explicit", est_snr_db=None, est_seed=0):
    """Load RT shards and return (train, val, test) MultiTaskDataFeed splits.

    Preprocessing order: drop degenerate (near-zero) channels -> optional delay
    truncation -> optional UPA angular DFT -> per-sample CSI normalization
    (+ log-mag) -> position min-max to scene bounds -> log-mag standardization
    using TRAIN stats only (no leakage).

    `min_norm_frac`: drop UEs whose raw Frobenius norm is below this fraction of
    the median norm. Such samples are fully-blocked/no-path UEs (common for
    deep-indoor positions); their normalized CSI is ~0, which is meaningless to
    reconstruct (NMSE divides by ~0 -> divergence) and impossible to localize.
    Set to 0 to disable.

    `csi_repr`: "explicit" (default, byte-identical) reconstructs the explicit channel
    matrix in angular-delay (TR 38.843 sec 7.1.2 Option 2b). "precoding" feeds back /
    reconstructs the per-subcarrier PRECODING MATRIX (Option 1b) via
    `precoding_matrix_repr` -- the precoding-subspace target a faithful eType-II
    quantizes. The localization log-magnitude cue is taken from the ORIGINAL channel
    energy in both modes, so the loc head is unaffected by the representation switch.

    `est_snr_db`: if not None, inject realistic channel-ESTIMATION noise (38.843 EVM) on
    the raw channel at this per-UE effective CSI-RS SNR (dB) via `add_estimation_noise`,
    BEFORE the precoding/DFT/normalize block -- so both the recon target and the loc
    log-mag cue see the noisy estimate. None (default) = ideal CSI, byte-identical.
    """
    assert csi_repr in ("explicit", "precoding"), f"bad csi_repr {csi_repr!r}"
    H, xy, los, indoor, meta = load_rt_shards(data_dir)
    if n_taps is not None:
        H = H[..., :n_taps]
    if min_norm_frac and min_norm_frac > 0:
        fro = np.linalg.norm(H.reshape(H.shape[0], -1), axis=1)
        thresh = min_norm_frac * np.median(fro)
        keep = fro >= thresh
        n_drop = int((~keep).sum())
        if n_drop:
            print(f"[data_feed] dropped {n_drop}/{len(keep)} degenerate "
                  f"near-zero-norm UEs (norm < {min_norm_frac:g} x median)")
            H, xy, los, indoor = H[keep], xy[keep], los[keep], indoor[keep]
    # realistic channel estimation (38.843 EVM): noisy pilot estimate BEFORE any
    # normalization, so recon target AND loc log-mag cue both see the corrupted channel.
    if est_snr_db is not None:
        H = add_estimation_noise(H, float(est_snr_db), seed=est_seed)
        print(f"[data_feed] injected channel-estimation noise at {est_snr_db} dB "
              f"per-UE effective SNR (38.843 realistic CE)")
    # Option-1b precoding-matrix target: convert the explicit channel to its
    # per-subcarrier precoding rep BEFORE the (unitary) angular DFT. The per-subcarrier
    # normalization commutes with the unitary antenna transform, so the result is
    # equivalent either side; we do it here to honour precoding_matrix_repr's
    # delay-domain contract. log_mag (the loc path-loss cue) must come from the ORIGINAL
    # channel energy -- the precoding rep is per-subcarrier unit norm (~constant Frobenius).
    orig_fro = None
    if csi_repr == "precoding":
        orig_fro = np.linalg.norm(H.reshape(H.shape[0], -1), axis=1)
        H = precoding_matrix_repr(H)
    if angular_dft:
        H = angular_dft_upa(H, int(meta["n_tx_rows"]), int(meta["n_tx_cols"]))
    Hn, log_mag = normalize_csi(H)
    if csi_repr == "precoding":
        log_mag = np.log10(orig_fro + 1e-12).astype(np.float32)

    xy_min = np.asarray(meta["xy_min"], np.float32)
    xy_max = np.asarray(meta["xy_max"], np.float32)
    lo, hi = pos_norm
    xy_norm = (xy - xy_min) / (xy_max - xy_min + 1e-12)
    xy_norm = (xy_norm * (hi - lo) + lo).astype(np.float32)

    if split_mode == "geographic":
        tr, va, te = _split_indices_geo(xy, split, seed, split_block_m, split_margin_m)
    else:
        tr, va, te = _split_indices(len(Hn), split, seed)

    # standardize log-magnitude on TRAIN split only
    mag_mean = float(log_mag[tr].mean())
    mag_std = float(log_mag[tr].std() + 1e-8)
    mag_std_arr = ((log_mag - mag_mean) / mag_std).astype(np.float32)

    common = dict(channel=Hn, xy=xy_norm, mag=mag_std_arr, los=los, indoor=indoor,
                  use_magnitude=use_magnitude, return_flags=return_flags,
                  xy_min=xy_min, xy_max=xy_max, pos_norm=pos_norm,
                  mag_mean=mag_mean, mag_std=mag_std)
    return (MultiTaskDataFeed(indices=tr, **common),
            MultiTaskDataFeed(indices=va, **common),
            MultiTaskDataFeed(indices=te, **common))


def _split_indices(n, split=(0.8, 0.1, 0.1), seed=2):
    """Reproducible train/val/test index split (no external deps)."""
    rng = np.random.default_rng(seed)
    idx = rng.permutation(n)
    n_tr = int(n * split[0])
    n_va = int(n * split[1])
    return idx[:n_tr], idx[n_tr:n_tr + n_va], idx[n_tr + n_va:]


def _min_dist_to(points, ref, chunk=500):
    """Min Euclidean distance from each point to the set `ref` (chunked, no scipy)."""
    out = np.empty(len(points))
    for i in range(0, len(points), chunk):
        p = points[i:i + chunk]
        d = np.sqrt(((p[:, None, :] - ref[None, :, :]) ** 2).sum(-1))
        out[i:i + chunk] = d.min(1)
    return out


def _split_indices_geo(xy, split=(0.8, 0.1, 0.1), seed=2, block_m=25.0, margin_m=5.0):
    """Spatially-BLOCKED train/val/test split (audit for dense-grid spatial leakage).

    Whole `block_m`-metre grid cells are assigned to one split, so a test UE never
    shares its cell with a training UE (unlike a random split, where ~1 m UE spacing
    puts ~8 train neighbours within 1-2 m of every test UE and the model can just
    interpolate). `margin_m` then DROPS test UEs within margin_m of ANY train UE, to
    remove residual cross-cell boundary leakage. Returns (tr, va, te) index arrays.
    """
    xy = np.asarray(xy, np.float64)
    cell = np.floor(xy / block_m).astype(np.int64)                 # (n,2) block coords
    uniq, inv = np.unique(cell, axis=0, return_inverse=True)
    rng = np.random.default_rng(seed)
    score = rng.random(len(uniq))[inv]                             # per-UE block score
    c0, c1 = split[0], split[0] + split[1]
    tr = np.where(score < c0)[0]
    va = np.where((score >= c0) & (score < c1))[0]
    te = np.where(score >= c1)[0]
    if margin_m and margin_m > 0 and len(te) and len(tr):
        d = _min_dist_to(xy[te], xy[tr])
        kept = te[d >= margin_m]
        print(f"[data_feed] geographic split (block={block_m:g}m, margin={margin_m:g}m): "
              f"train {len(tr)} | val {len(va)} | test {len(te)} -> {len(kept)} "
              f"after guard band ({len(te)-len(kept)} dropped near train)")
        te = kept
    else:
        print(f"[data_feed] geographic split (block={block_m:g}m): "
              f"train {len(tr)} | val {len(va)} | test {len(te)}")
    return tr, va, te


# =====================================================================
# Multi-gNB (cooperative-localization) feed. Same Sionna-RT shards but
# H is (M, n_gnb, n_ant, n_taps) and los is (M, n_gnb). Each anchor's CSI
# is preprocessed exactly like the single-gNB path (angular DFT + per-sample
# normalize + log-mag side-info); a per-anchor REACH MASK marks which UEs
# actually see each gNB so the model can fuse partial coverage. The single-gNB
# build_multitask_feeds / MultiTaskAE paths above are left byte-identical.
# =====================================================================


class MultiAnchorDataFeed(Dataset):
    """Dataset yielding per-anchor stacks for cooperative localization:

      channels (G, 2, Na, Nt)  — real/imag CSI per anchor (processed)
      xy       (2,)            — UE [X, Y] normalized
      mag      (G,)            — standardized per-anchor log-Frobenius (0 where unreached)
      mask     (G,) bool       — anchor reach (True = UE sees this gNB)
      [flags   (2,) bool]      — [los@gNB0, indoor] when return_flags

    Heavy preprocessing is done once by `build_multignb_feeds`; each split just
    indexes the shared arrays.
    """

    def __init__(self, channel, xy, mag, mask, los, indoor, indices,
                 use_magnitude=True, return_flags=False,
                 xy_min=None, xy_max=None, pos_norm=(0.0, 1.0),
                 mag_mean=None, mag_std=None):
        self.channel = channel          # complex64 (M, G, Na, Nt) processed
        self.xy = xy                    # float32   (M, 2) normalized
        self.mag = mag                  # float32   (M, G) standardized log-mag
        self.mask = mask                # bool      (M, G) reach
        self.los = los                  # bool      (M, G)
        self.indoor = indoor            # bool      (M,)
        self.indices = np.asarray(indices)
        self.use_magnitude = use_magnitude
        self.return_flags = return_flags
        self.xy_min, self.xy_max, self.pos_norm = xy_min, xy_max, pos_norm
        self.mag_mean, self.mag_std = mag_mean, mag_std   # per-anchor (G,) arrays

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        j = self.indices[i]
        ch = torch.from_numpy(self.channel[j])                       # complex (G, Na, Nt)
        ch = torch.view_as_real(ch).permute(0, 3, 1, 2).contiguous().float()  # (G, 2, Na, Nt)
        xy = torch.from_numpy(self.xy[j]).float()                    # (2,)
        mask = torch.from_numpy(self.mask[j])                        # (G,) bool
        out = [ch, xy]
        if self.use_magnitude:
            out.append(torch.from_numpy(self.mag[j]).float())        # (G,)
        out.append(mask)
        if self.return_flags:
            los0 = bool(self.los[j, 0])
            out.append(torch.tensor([los0, self.indoor[j]], dtype=torch.bool))
        return tuple(out)


def build_multignb_feeds(data_dir, n_gnb_use=2, split_mode="geographic",
                         split=(0.8, 0.1, 0.1), seed=42, angular_dft=True,
                         n_taps=None, use_magnitude=True, pos_norm=(0.0, 1.0),
                         return_flags=False, min_norm_frac=1e-3,
                         split_block_m=25.0, split_margin_m=5.0,
                         keep_population="primary"):
    """Load multi-gNB RT shards -> (train, val, test) MultiAnchorDataFeed splits.

    n_gnb_use=1 -> gNB0 only (the single-gNB CONTROL on the same UEs/split);
    n_gnb_use=2 -> both anchors (the dual-gNB arm). G = n_gnb_use.

    `keep_population` decides which UEs survive, INDEPENDENT of n_gnb_use, so the
    1-vs-2-anchor A/B compares the SAME UEs/split (only gNB1's observation varies):
      "primary" (default) -> keep UEs that reach the primary anchor gNB0 (== the
        single-gNB los15 domain; the control reproduces the §3 number, and the dual
        arm adds gNB1 info for those same UEs).
      "any" -> keep UEs reaching ANY of the first n_gnb_use anchors (full-system
        coverage incl. gNB0-blocked UEs that only gNB1 sees; populations then differ
        across arms, so use only for a coverage study, not the controlled A/B).

    Per-anchor preprocessing mirrors build_multitask_feeds exactly: angular DFT
    -> per-sample Frobenius normalize + global-phase removal -> log-mag side-info,
    standardized on TRAIN reached-UEs only (no leakage). The per-anchor REACH MASK
    is raw-Frobenius > min_norm_frac * (median over UEs reached by that anchor).
    Positions are shared (one UE), min-maxed to the scene bounds in meta.
    """
    assert keep_population in ("primary", "any")
    H, xy, los, indoor, meta = load_rt_shards(data_dir)
    if H.ndim != 4:
        raise ValueError(f"expected multi-gNB H (M,G,Na,Nt); got {H.shape}. "
                         "Use build_multitask_feeds for single-gNB data.")
    if los.ndim == 1:                                   # tolerate (M,) los -> broadcast
        los = np.repeat(los[:, None], H.shape[1], axis=1)
    G_avail = H.shape[1]
    if not 1 <= n_gnb_use <= G_avail:
        raise ValueError(f"n_gnb_use={n_gnb_use} out of range 1..{G_avail}")
    G = n_gnb_use
    H = H[:, :G]                                        # (M, G, Na, Nt)
    los = los[:, :G]
    if n_taps is not None:
        H = H[..., :n_taps]
    M = H.shape[0]

    # per-anchor reach mask from RAW Frobenius norm (DFT is unitary -> norm-preserving,
    # but compute before processing so the threshold is on physical channel energy).
    fro = np.linalg.norm(H.reshape(M, G, -1), axis=2)  # (M, G)
    mask = np.zeros((M, G), dtype=bool)
    for g in range(G):
        reached = fro[:, g] > 0
        med = np.median(fro[reached, g]) if reached.any() else 0.0
        mask[:, g] = fro[:, g] >= (min_norm_frac * med if med > 0 else 0.0)

    # keep-set is INDEPENDENT of n_gnb_use so the A/B compares identical UEs:
    #  "primary" -> reaches gNB0 (control domain); "any" -> reaches any used anchor.
    keep = mask[:, 0] if keep_population == "primary" else mask.any(axis=1)
    n_drop = int((~keep).sum())
    if n_drop:
        why = "gNB0 (primary)" if keep_population == "primary" else "no anchor"
        print(f"[data_feed/mgnb] dropped {n_drop}/{M} UEs not reaching {why} "
              f"(G={G}, keep={keep_population})")
        H, xy, los, indoor, mask, fro = (H[keep], xy[keep], los[keep],
                                         indoor[keep], mask[keep], fro[keep])
        M = H.shape[0]
    reach_frac = mask.mean(axis=0)
    print(f"[data_feed/mgnb] kept {M} UEs | per-anchor reach "
          f"{', '.join(f'gNB{g}={reach_frac[g]*100:.0f}%' for g in range(G))} | "
          f"both/all={float((mask.all(axis=1)).mean())*100:.0f}%")

    # per-anchor angular DFT + per-sample normalize + log-mag (in place to bound RAM)
    n_rows, n_cols = int(meta["n_tx_rows"]), int(meta["n_tx_cols"])
    log_mag = np.zeros((M, G), dtype=np.float32)
    for g in range(G):
        Hg = H[:, g]
        if angular_dft:
            Hg = angular_dft_upa(Hg, n_rows, n_cols)
        Hn_g, lm_g = normalize_csi(Hg)
        # unreached anchors have ~zero raw channels -> normalize's phase ref is 0/0
        # = NaN; force them to a finite zero so the model's mask-zeroing (z * mask)
        # stays NaN-safe (NaN*0 = NaN). The reach mask excludes them from loss anyway.
        unreached = ~mask[:, g]
        if unreached.any():
            Hn_g[unreached] = 0
            lm_g[unreached] = 0.0
        H[:, g] = Hn_g
        log_mag[:, g] = lm_g

    # positions: min-max to scene bounds (shared across anchors)
    xy_min = np.asarray(meta["xy_min"], np.float32)
    xy_max = np.asarray(meta["xy_max"], np.float32)
    lo, hi = pos_norm
    xy_norm = (xy - xy_min) / (xy_max - xy_min + 1e-12)
    xy_norm = (xy_norm * (hi - lo) + lo).astype(np.float32)

    if split_mode == "geographic":
        tr, va, te = _split_indices_geo(xy, split, seed, split_block_m, split_margin_m)
    else:
        tr, va, te = _split_indices(M, split, seed)

    # standardize log-mag per anchor on TRAIN reached-UEs only; unreached UEs get
    # the anchor mean (standardized 0 = neutral), and mag is zeroed by the mask too.
    mag_mean = np.zeros(G, np.float32)
    mag_std = np.ones(G, np.float32)
    mag_arr = np.zeros((M, G), np.float32)
    for g in range(G):
        tr_reached = tr[mask[tr, g]]
        if len(tr_reached):
            mag_mean[g] = float(log_mag[tr_reached, g].mean())
            mag_std[g] = float(log_mag[tr_reached, g].std() + 1e-8)
        std = (log_mag[:, g] - mag_mean[g]) / mag_std[g]
        mag_arr[:, g] = np.where(mask[:, g], std, 0.0).astype(np.float32)

    common = dict(channel=H, xy=xy_norm, mag=mag_arr, mask=mask, los=los,
                  indoor=indoor, use_magnitude=use_magnitude, return_flags=return_flags,
                  xy_min=xy_min, xy_max=xy_max, pos_norm=pos_norm,
                  mag_mean=mag_mean, mag_std=mag_std)
    return (MultiAnchorDataFeed(indices=tr, **common),
            MultiAnchorDataFeed(indices=va, **common),
            MultiAnchorDataFeed(indices=te, **common))


if __name__ == "__main__":
    # Example usage with direct data (original DataFeed)
    data = np.random.randn(100, 1, 32, 64) + 1j * np.random.randn(100, 1, 32, 64)
    train_indices = np.arange(80)  # Use first 80 samples for training

    train_loader = DataLoader(
        DataFeed(direct_data=data, indices=train_indices),
        batch_size=64
    )
    channel_ad_clip, data_idx = next(iter(train_loader))

    print('done')


  