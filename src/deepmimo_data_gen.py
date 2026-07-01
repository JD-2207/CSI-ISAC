"""DeepMIMO channel generator paired with UE ground-truth [X, Y] -- cross-simulator
arm of the multi-task CSI-feedback + localization thesis.

This is a drop-in, BYTE-COMPATIBLE alternative to `sionna_rt_gen.py`: it emits the
exact same shard contract (H (M,64,64) complex64 delay-domain, xy (M,2) float32,
los (M,) bool, indoor (M,) bool + a meta.json sidecar) so the *unchanged* training
and eval pipeline (`data_feed.load_rt_shards` -> `build_multitask_feeds`) consumes
DeepMIMO data with zero code changes. Running the pipeline on a second, public ray
tracer (Remcom Wireless InSite via DeepMIMO) shows the model is not overfit to
Sionna RT quirks and gives a recognized public benchmark.

Key fidelity choices (mirrors the Sionna generator so results are comparable):
  * Wideband CFR (bandwidth/n_sub) -> IFFT to delay -> keep n_taps (compact, sparse).
  * First path anchored at delay tap 0 (de-ramp each UE's CFR by its min path delay),
    matching Sionna's paths.cfr(normalize_delays=True). Without it the leading-tap
    truncation would clip the useful energy.
  * NO path-loss normalization -> keeps absolute magnitude (the localization distance
    cue). `build_multitask_feeds` does per-sample Frobenius norm + zero-norm filtering.

UNLIKE the Sionna generator, this module imports NO Sionna and needs NO GPU, so it
runs in the `venv` env on CPU (DeepMIMO's `compute_channels` is numpy/torch).

Scene-parametrized: change `DeepMIMOConfig.scenario` to add scenes (asu_campus_3p5,
city_*_3p5, ...) -- no other code change. Cell-style (#%%) like the rest of the repo.
"""
from dataclasses import dataclass, field
from typing import List, Tuple, Iterator

import numpy as np
import deepmimo as dm


@dataclass
class DeepMIMOConfig:
    """Configuration for DeepMIMO dataset generation (analogous to RTSceneConfig)."""
    scenario: str = "asu_campus_3p5"      # any DeepMIMO scenario name (3.5 GHz family)
    fc: float = 3.5e9                      # carrier [Hz] (asu_campus_3p5 is 3.5 GHz)

    # --- Wideband OFDM (matches the Sionna generator: 100 MHz, 1024 subcarriers) ---
    bandwidth: float = 100e6              # total OFDM bandwidth [Hz]
    n_sub: int = 1024                     # CFR subcarriers (contiguous)
    n_taps: int = 64                      # delay taps kept after IFFT

    # --- Arrays (8x8 UPA -> 64 ports single-pol V; single omni UE) ---
    n_tx_rows: int = 8
    n_tx_cols: int = 8
    n_rx: int = 1                         # UE antenna ELEMENTS
    rx_polarization: str = "V"            # single-pol (rank-1), for parity with the V Sionna set
    ue_height: float = 1.5                # [m] (informational; positions come from the scenario)

    # --- Dataset ---
    n_ue_total: int = 10000               # target number of KEPT UEs (after active-filter + subsample)
    batch_size: int = 500                 # UEs per compute_channels call
    uniform_steps: List[int] = field(default_factory=lambda: [1, 1])  # grid downsample before subsample
    seed: int = 40

    # --- Debug / teaching ---
    didactic: bool = False                # print one fully worked UE example (once per run)

    @property
    def n_tx(self) -> int:
        return self.n_tx_rows * self.n_tx_cols

    @property
    def n_rx_ant(self) -> int:
        return self.n_rx * (2 if self.rx_polarization in ("cross", "VH") else 1)

    @property
    def subcarrier_spacing(self) -> float:
        return self.bandwidth / self.n_sub


# ----------------------------------------------------------------------------- #
# Channel / delay helpers
# ----------------------------------------------------------------------------- #

def build_channel_params(cfg: DeepMIMOConfig) -> "dm.ChannelParameters":
    """DeepMIMO ChannelParameters matching the thesis array + wideband OFDM grid."""
    cp = dm.ChannelParameters()
    cp.bs_antenna.shape = np.array([cfg.n_tx_rows, cfg.n_tx_cols])
    cp.ue_antenna.shape = np.array([cfg.n_rx, 1])
    cp.ofdm.bandwidth = cfg.bandwidth
    cp.ofdm.subcarriers = cfg.n_sub
    cp.ofdm.selected_subcarriers = np.arange(cfg.n_sub)
    cp.freq_domain = True                 # frequency-domain CFR (we IFFT to delay ourselves)
    return cp


def cfr_to_delay(h: np.ndarray, n_taps: int) -> np.ndarray:
    """Wideband CFR (..., n_sub) -> delay domain via IFFT over subcarriers, keep n_taps.

    Identical convention to sionna_rt_gen.cfr_to_delay (copied so this module stays
    Sionna-free). Energy concentrates in the leading taps once the CFR is delay-anchored.
    """
    h_delay = np.fft.ifft(h, axis=-1)
    return h_delay[..., :n_taps].astype(np.complex64)


def _anchor_delays_inplace(sub, cfg: DeepMIMOConfig) -> np.ndarray:
    """Subtract each UE's first-path (bulk propagation) delay from the `delay` ray
    matrix IN PLACE, so compute_channels places the first path at delay tap 0.

    This is the DeepMIMO analogue of Sionna paths.cfr(normalize_delays=True). It is
    essential, not cosmetic: DeepMIMO synthesizes the CFR from ABSOLUTE delays, and
    in a macro scene the bulk propagation delay (~1.5 us at ~465 m) exceeds the OFDM
    symbol duration -> every path is clipped to ZERO. Removing the per-UE bulk delay
    leaves only the excess delay spread (~hundreds of ns), which fits the delay window
    and concentrates energy in the leading taps.

    Returns tau_min (m,) seconds for reporting. UEs with no valid path keep tau_min=0
    (their channel stays ~0 and is dropped downstream)."""
    d = np.asarray(sub.delay).astype(np.float64)                # (m, n_paths)
    valid = np.isfinite(d) & (d > 0)
    dfin = np.where(valid, d, np.inf)
    tau_min = dfin.min(axis=1)
    tau_min[~np.isfinite(tau_min)] = 0.0
    rel = d.copy()
    rel[valid] = (d - tau_min[:, None])[valid]                  # anchor only real paths
    sub.delay = rel.astype(np.asarray(sub.delay).dtype)
    return tau_min


# ----------------------------------------------------------------------------- #
# Scenario loading
# ----------------------------------------------------------------------------- #

# Ray matrices compute_channels needs, plus delay (for anchoring) and rx/tx positions.
_MATRICES = ["aoa_az", "aoa_el", "aod_az", "aod_el",
             "power", "phase", "delay", "rx_pos", "tx_pos", "inter"]


def load_scenario(cfg: DeepMIMOConfig):
    """Download (if needed) + load the scenario, active-filter and uniform/random
    subsample down to ~n_ue_total UEs. Returns the trimmed DeepMIMO dataset.

    DeepMIMO v4 API: `get_idxs(mode, ...)` selects user indices and `trim(idxs=...)`
    returns the subset dataset (replacing the v3-era subset/get_active_idxs)."""
    available = []
    try:
        available = list(dm.get_available_scenarios())
    except Exception:
        pass
    if cfg.scenario not in available:
        print(f"downloading DeepMIMO scenario '{cfg.scenario}' ...", flush=True)
        dm.download(cfg.scenario)

    dataset = dm.load(cfg.scenario, matrices=_MATRICES)
    # Multi-BS scenarios return a MacroDataset / list (one Dataset per BS, so n_ue is a
    # per-BS array, not a scalar). Index down to the first single-BS Dataset.
    n_bs = len(dataset) if not np.isscalar(getattr(dataset, "n_ue", 0)) else 1
    while not np.isscalar(getattr(dataset, "n_ue", 0)):
        dataset = dataset[0]
    if n_bs > 1:
        print(f"  ({n_bs} BS in scenario; using BS 0)", flush=True)
    print(f"loaded '{cfg.scenario}': {dataset.n_ue} UE grid points", flush=True)

    # Grid downsample (no-op for steps [1,1]), then keep only ACTIVE users (paths > 0).
    if tuple(cfg.uniform_steps) != (1, 1):
        dataset = dataset.trim(idxs=dataset.get_idxs("uniform", steps=cfg.uniform_steps))
    dataset = dataset.trim(idxs=dataset.get_idxs("active"))
    print(f"after uniform({cfg.uniform_steps}) + active filter: {dataset.n_ue} UE", flush=True)

    # Random subsample to the target count (reproducible).
    if dataset.n_ue > cfg.n_ue_total:
        rng = np.random.default_rng(cfg.seed)
        sel = rng.choice(dataset.n_ue, size=cfg.n_ue_total, replace=False)
        dataset = dataset.trim(idxs=np.sort(sel))
        print(f"after random subsample: {dataset.n_ue} UE", flush=True)
    return dataset


# ----------------------------------------------------------------------------- #
# Generation
# ----------------------------------------------------------------------------- #

def _squeeze_to_ant_sub(h: np.ndarray, n_ant: int, n_sub: int) -> np.ndarray:
    """Coerce a DeepMIMO compute_channels block to (m, n_ant, n_sub) complex.

    compute_channels returns ~(m, n_rx_ant, n_tx_ant, n_sub); for single-pol UE the
    rx-antenna axis is 1. Drop singleton axes other than the antenna/subcarrier ones."""
    h = np.asarray(h)
    # Collapse any rx-antenna / extra singleton dims, keep the (n_ant, n_sub) tail.
    while h.ndim > 3:
        # find a singleton axis among the middle axes (not batch=0, not last two)
        ax = next((a for a in range(1, h.ndim - 2) if h.shape[a] == 1), None)
        if ax is None:
            ax = 1  # last resort: squeeze axis 1
        h = np.squeeze(h, axis=ax)
    if h.ndim == 2:                       # (m, n_sub) -- single antenna edge case
        h = h[:, None, :]
    assert h.shape[1] == n_ant and h.shape[2] == n_sub, \
        f"unexpected channel block shape {h.shape}, want (m,{n_ant},{n_sub})"
    return h.astype(np.complex64)


def generate_dataset(cfg: DeepMIMOConfig) -> Iterator[Tuple[np.ndarray, np.ndarray,
                                                            np.ndarray, np.ndarray]]:
    """Yield (H, xy, los, indoor) per shard.

      H      complex64 (m, 64, 64)  delay-domain, first path at tap 0, path loss KEPT
      xy     float32   (m, 2)       UE [X, Y] meters (absolute scene coords)
      los    bool      (m,)         True = LOS
      indoor bool      (m,)         all False for outdoor scenarios (asu_campus, city_*)
    """
    dataset = load_scenario(cfg)
    cp = build_channel_params(cfg)
    n_ant = cfg.n_tx

    rx_pos = np.asarray(dataset.rx_pos)                          # (N, 3)
    los_raw = np.asarray(dataset.los)                            # (N,) 1/0/-1
    N = dataset.n_ue

    didactic_done = not cfg.didactic
    for s in range(0, N, cfg.batch_size):
        idxs = np.arange(s, min(s + cfg.batch_size, N))
        sub = dataset.trim(idxs=idxs)

        tau_min = _anchor_delays_inplace(sub, cfg)                                # (m,) seconds
        h_cfr = _squeeze_to_ant_sub(sub.compute_channels(cp), n_ant, cfg.n_sub)  # (m,64,n_sub)
        H = cfr_to_delay(h_cfr, cfg.n_taps)                                       # (m,64,64)

        xy = rx_pos[idxs, :2].astype(np.float32)
        los = (los_raw[idxs] == 1)
        indoor = np.zeros(len(idxs), dtype=bool)                 # outdoor scenarios

        # Drop zero-power UEs (no valid path) so build_multitask_feeds keeps ~all.
        power = np.sum(np.abs(H) ** 2, axis=(1, 2))
        keep = power > 0
        H, xy, los, indoor = H[keep], xy[keep], los[keep], indoor[keep]

        if not didactic_done and len(xy):
            _didactic_dump(cfg, H[0], xy[0], los[0], tau_min[keep][0])
            didactic_done = True

        if len(xy):
            yield H, xy, los, indoor


def _didactic_dump(cfg: DeepMIMOConfig, H0, xy0, los0, tau0) -> None:
    """Print ONE fully worked UE example of the key transforms (teaching aid)."""
    print("\n=== DeepMIMO didactic dump (one UE) ===")
    print(f"  scenario           : {cfg.scenario}  fc={cfg.fc/1e9:.2f} GHz")
    print(f"  UE [X,Y]           : {xy0}  LOS={bool(los0)}")
    print(f"  first-path delay   : {tau0*1e9:.2f} ns (anchored to tap 0)")
    print(f"  H shape/dtype      : {H0.shape} {H0.dtype}  (antennas x delay taps)")
    print(f"  ||H||_F            : {np.linalg.norm(H0):.3e}  (path loss kept)")
    lead = np.sum(np.abs(H0[:, :8]) ** 2) / (np.sum(np.abs(H0) ** 2) + 1e-12)
    print(f"  energy in taps 0-7 : {lead*100:.1f}%  (should be high if anchoring works)")
    print("=======================================\n", flush=True)


def meta_dict(cfg: DeepMIMOConfig, dataset) -> dict:
    """JSON-serializable metadata sidecar; mirrors sionna_rt_gen.meta_dict keys so the
    training/eval code reads it unchanged. The runner fills n_kept/n_los/n_indoor and
    the actual xy_min/xy_max extent."""
    try:
        gnb_pos = [float(c) for c in np.asarray(dataset.tx_pos).reshape(-1, 3)[0]]
    except Exception:
        gnb_pos = None
    return {
        "source": "deepmimo",
        "scenario": cfg.scenario,
        "deepmimo_version": getattr(dm, "__version__", "unknown"),
        "fc": cfg.fc,
        "bandwidth": cfg.bandwidth,
        "n_sub": cfg.n_sub,
        "n_taps": cfg.n_taps,
        "subcarrier_spacing": cfg.subcarrier_spacing,
        "n_tx_rows": cfg.n_tx_rows,
        "n_tx_cols": cfg.n_tx_cols,
        "n_tx": cfg.n_tx,
        "n_rx": cfg.n_rx,
        "rx_polarization": cfg.rx_polarization,
        "n_rx_ant": cfg.n_rx_ant,
        "gnb_pos": gnb_pos,
        "n_gnb": 1,
        "ue_height": cfg.ue_height,
        "normalize_cfr": False,
        "uniform_steps": list(cfg.uniform_steps),
        "seed": cfg.seed,
        "units": "meters, Hz",
    }


# ----------------------------------------------------------------------------- #
# Multi-gNB (cooperative localization) — emit (M, G, 64, 64) stacks from a
# multi-BS scenario, the format build_multignb_feeds / exp_multignb.py consume.
# Cross-simulator analogue of the Munich rt_munich_*_3gnb datasets: SAME UE seen
# by every BS from a different bearing -> triangulation diversity. No new ray
# tracing — the BS already co-exist in one DeepMIMO scene (e.g. city_0_newyork
# has 3). Each anchor's CSI is delay-anchored INDEPENDENTLY (per-BS bulk delay),
# exactly like the single-gNB path (and like Sionna's per-anchor normalize_delays).
# ----------------------------------------------------------------------------- #

def load_macro(cfg: DeepMIMOConfig):
    """Load a multi-BS scenario as a list of per-BS Datasets sharing one rx grid,
    plus the keep-indices = UEs active at the PRIMARY BS0 (subsampled to n_ue_total).

    Returns (bs_list, keep_idxs). All BS index the same UE grid, so a global index
    refers to the same physical UE position across anchors (the triangulation premise)."""
    available = []
    try:
        available = list(dm.get_available_scenarios())
    except Exception:
        pass
    if cfg.scenario not in available:
        print(f"downloading DeepMIMO scenario '{cfg.scenario}' ...", flush=True)
        dm.download(cfg.scenario)

    macro = dm.load(cfg.scenario, matrices=_MATRICES)
    # Multi-BS scenarios return a MacroDataset (per-BS n_ue array); single-BS is scalar.
    if np.isscalar(getattr(macro, "n_ue", 0)):
        raise ValueError(f"'{cfg.scenario}' is single-BS; use generate_dataset (1 gNB).")
    n_bs = len(macro)
    if n_bs < 2:
        raise ValueError(f"'{cfg.scenario}' has {n_bs} BS; need >=2 for multi-gNB.")
    bs_list = [macro[b] for b in range(n_bs)]
    print(f"loaded '{cfg.scenario}': {n_bs} BS, {bs_list[0].n_ue} UE grid points each",
          flush=True)

    # Primary-BS active UEs define the population (matches keep_population='primary').
    keep = bs_list[0].get_idxs("active")
    print(f"active at primary BS0: {len(keep)} UE", flush=True)
    if len(keep) > cfg.n_ue_total:
        rng = np.random.default_rng(cfg.seed)
        keep = np.sort(rng.choice(keep, size=cfg.n_ue_total, replace=False))
        print(f"after random subsample: {len(keep)} UE", flush=True)
    return bs_list, keep


def generate_multignb_dataset(cfg: DeepMIMOConfig):
    """Yield (H, xy, los, indoor) per shard for the multi-gNB pipeline.

      H      complex64 (m, G, 64, 64)  per-anchor delay-domain CSI, path loss KEPT
      xy     float32   (m, 2)          shared UE [X, Y] meters
      los    bool      (m, G)          per-anchor LOS
      indoor bool      (m,)            all False (outdoor scenarios)
    """
    bs_list, keep = load_macro(cfg)
    G = len(bs_list)
    cp = build_channel_params(cfg)
    n_ant = cfg.n_tx
    rx_pos = np.asarray(bs_list[0].rx_pos)
    los_raw = [np.asarray(bs.los) for bs in bs_list]
    didactic_done = not cfg.didactic

    for s in range(0, len(keep), cfg.batch_size):
        idxs = keep[s:s + cfg.batch_size]
        H_g, los_g, toa_g = [], [], []
        for b, bs in enumerate(bs_list):
            sub = bs.trim(idxs=idxs)
            tau = _anchor_delays_inplace(sub, cfg)               # (m,) absolute 1st-path delay [s]
            h_cfr = _squeeze_to_ant_sub(sub.compute_channels(cp), n_ant, cfg.n_sub)
            H_g.append(cfr_to_delay(h_cfr, cfg.n_taps))          # (m,64,64)
            los_g.append(los_raw[b][idxs] == 1)                  # (m,)
            toa_g.append(tau)                                    # (m,) seconds
        H = np.stack(H_g, axis=1)                                # (m,G,64,64)
        los = np.stack(los_g, axis=1)                            # (m,G)
        toa = np.stack(toa_g, axis=1).astype(np.float64)         # (m,G) absolute ToA [s]
        xy = rx_pos[idxs, :2].astype(np.float32)
        indoor = np.zeros(len(idxs), dtype=bool)

        # Keep UEs with valid power at the PRIMARY anchor (others handled by reach mask).
        p0 = np.sum(np.abs(H[:, 0]) ** 2, axis=(1, 2))
        km = p0 > 0
        H, xy, los, indoor, toa = H[km], xy[km], los[km], indoor[km], toa[km]

        if not didactic_done and len(xy):
            reach = (np.sum(np.abs(H[0]) ** 2, axis=(1, 2)) > 0)
            print(f"\n=== DeepMIMO multi-gNB didactic (one UE, G={G}) ===")
            print(f"  scenario     : {cfg.scenario}   anchors reached: {reach.tolist()}")
            print(f"  UE [X,Y]     : {xy[0]}   per-anchor LOS: {los[0].tolist()}")
            print(f"  abs ToA [ns] : {(toa[0]*1e9).round(1).tolist()}")
            print(f"  H shape       : {H.shape[1:]} (G x ant x taps)")
            print("===================================================\n", flush=True)
            didactic_done = True

        if len(xy):
            yield H, xy, los, indoor, toa


def meta_dict_multignb(cfg: DeepMIMOConfig, bs_list) -> dict:
    """meta.json for a multi-gNB DeepMIMO dataset; adds n_gnb + per-BS gnb specs."""
    meta = meta_dict(cfg, bs_list[0])
    gnbs = []
    for bs in bs_list:
        try:
            pos = [float(c) for c in np.asarray(bs.tx_pos).reshape(-1, 3)[0]]
        except Exception:
            pos = None
        # DeepMIMO BS orientation (deg): [azimuth, elevation/downtilt, roll]. Used by
        # classical_loc_baseline.gnb_boresight to build the AoA steering manifold.
        try:
            ori = np.asarray(bs.tx_ori).reshape(-1)
            az, dt = float(ori[0]), float(-ori[1])   # downtilt = -elevation (look below horizon)
        except Exception:
            az, dt = 0.0, 0.0
        gnbs.append({"pos": pos, "azimuth_deg": az, "downtilt_deg": dt, "look_at": None})
    meta["n_gnb"] = len(bs_list)
    meta["gnbs"] = gnbs
    meta["gnb_pos"] = gnbs[0]["pos"]
    return meta
