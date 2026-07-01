"""Sionna 2.0.1 RT channel generator paired with UE ground-truth [X, Y].

Ray-tracing replacement for the stochastic `sionna_ch_gen.py`, producing paired
(CSI, [X,Y], LOS, indoor) samples for the multi-task CSI-feedback + localization
thesis. Config is aligned with the SOTA reference FLnet (Guo et al., IEEE TWC
2024): 3.5 GHz DL, ~100 MHz / 1024 subcarriers, delay-truncated angle-delay CSI.

Deliberate upgrades over FLnet: 64-element 8x8 UPA (vs 32 ULA), 27 m macro gNB,
Sionna RT with enabled diffuse scattering, and inclusion of indoor UEs.

Key fidelity choices (see memory flnet-reference-config / rt-datagen-progress):
  * Wideband CFR (bandwidth/n_sub) -> FFT to delay -> keep n_taps (compact, sparse).
  * Diffuse scattering ENABLED (Sionna defaults scattering_coefficient=0 -> inert).
  * Single illuminated SECTOR: directional gNB (azimuth + downtilt via look_at) and
    UEs sampled in the wedge it covers (realistic macro cell, no front/back bias).
  * normalize_cfr=False -> keeps absolute path loss (localization distance cue).

Run inside the `venv` env (sionna 2.0.1, driver 560.94 / CUDA 12.6).
"""
from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np
import drjit as dr
import mitsuba as mi
import sionna
from sionna.rt import (load_scene, PlanarArray, Transmitter, Receiver,
                       PathSolver, subcarrier_frequencies)

C = 299_792_458.0                 # speed of light [m/s]


@dataclass
class RTSceneConfig:
    """Configuration for RT dataset generation (analogous to DataConfig)."""
    scene_name: str = "munich"            # any name in sionna.rt.scene.*
    fc: float = 3.5e9                      # FDD DL carrier [Hz]

    # --- Wideband OFDM (FLnet-aligned: 100 MHz, 1024 subcarriers) ---
    bandwidth: float = 100e6              # total OFDM bandwidth [Hz]
    n_sub: int = 1024                     # CFR subcarriers (contiguous)
    n_taps: int = 64                      # delay taps kept after FFT (~93% energy at 100 MHz urban)
    cfr_chunk: int = 64                   # subcarriers per cfr() call (bounds Dr.Jit tensor size)

    # --- Arrays ---
    n_tx_rows: int = 8                    # gNB UPA rows
    n_tx_cols: int = 8                    # gNB UPA cols -> 64 ports (single-pol V)
    n_rx: int = 1                         # UE antenna ELEMENTS (omni); ports = n_rx * (2 if dual-pol)
    rx_polarization: str = "V"            # UE pol: "V" single-pol (rank-1) | "cross"/"VH" dual-pol
                                          # (2 ports/elem -> rank-2 source, Tier-4). See diag_rank2_feasibility.

    # --- gNB placement + sectorization ---
    gnb_pos: Tuple[float, float, float] = (8.5, 21.0, 27.0)  # rooftop -> macro NLOS
    gnb_azimuth_deg: float = 235.0        # boresight azimuth (toward scene interior)
    gnb_downtilt_deg: float = 10.0        # mechanical downtilt
    sector_span_deg: float = 120.0        # UEs sampled within this azimuth wedge
    sector_r_min: float = 30.0            # [m] inner radius of UE wedge
    sector_r_max: float = 300.0           # [m] outer radius of UE wedge
    ue_height: float = 1.5                # [m]
    roof_zmax: float = 100.0              # indoor test: roof within this height above UE

    # --- Multi-gNB cooperative localization (default None = the single gNB above) ---
    # When set, OVERRIDES the single-gNB fields. Each entry is a dict:
    #   {"pos": (x,y,z), "azimuth_deg": float, "downtilt_deg": float}   OR
    #   {"pos": (x,y,z), "look_at": (x,y,z)}   (explicit boresight target — handy for a
    #   secondary gNB aimed at the primary UE region). UEs are sampled in the PRIMARY
    #   (gnb_specs[0]) sector, so every UE is in gNB0 coverage and seen by the others
    #   from a different bearing = triangulation diversity (roadmap multi-gNB lever).
    gnbs: Optional[list] = None

    # --- UE sampling geometry ---
    sampling: str = "wedge"               # "wedge" (macro sector) | "corridor" (street strip)
    corridor_x: Tuple[float, float] = (-65.0, 80.0)  # UE x-range  (corridor mode only)
    corridor_y: Tuple[float, float] = (-8.0, 8.0)    # UE y-range / road half-width (corridor)

    # --- Diffuse scattering (Sionna default is 0 -> no diffuse; enable for realism) ---
    enable_scattering: bool = True
    scattering_coefficient: float = 0.5   # S in [0,1]; Lambertian pattern (Sionna default)

    # --- Ray solver ---
    max_depth: int = 10                   # interaction depth (higher -> captures indoor UEs)
    synthetic_array: bool = True          # far-field array response (fast; ok for our aperture)
    specular_reflection: bool = True
    diffuse_reflection: bool = True
    refraction: bool = True

    # --- Dataset ---
    n_ue_total: int = 200                 # target number of KEPT UEs (oversampled to reach)
    max_attempts_factor: int = 6          # cap attempts at factor * n_ue_total
    batch_size: int = 25                  # UEs per PathSolver call (smaller -> bounds path tensor)
    nlos_only: bool = False               # drop LOS UEs if True
    normalize_cfr: bool = False           # KEEP path loss (localization cue)
    los_tol_ns: float = 2.0               # |first-path delay - geom delay| < tol -> LOS
    save_toa: bool = False                # also emit absolute first-path delay (M,n_gnb)
                                          # for classical ToA/RTT/TDoA baselines. Opt-in:
                                          # leaves the delay-normalized CSI (H) untouched.
    seed: int = 40

    # --- Debug / teaching ---
    didactic: bool = False                # print one fully worked UE example (once per run)

    @property
    def n_tx(self) -> int:
        return self.n_tx_rows * self.n_tx_cols

    @property
    def subcarrier_spacing(self) -> float:
        return self.bandwidth / self.n_sub

    @property
    def gnb_specs(self) -> list:
        """Normalized gNB list (always >=1). The single-gNB default reproduces the
        legacy (gnb_pos, gnb_azimuth_deg, gnb_downtilt_deg) transmitter byte-for-byte."""
        if self.gnbs:
            return [dict(s) for s in self.gnbs]
        return [{"pos": tuple(self.gnb_pos), "azimuth_deg": self.gnb_azimuth_deg,
                 "downtilt_deg": self.gnb_downtilt_deg}]

    @property
    def n_gnb(self) -> int:
        return len(self.gnb_specs)


def canyon_with_cars_config(**overrides) -> RTSceneConfig:
    """Toy `simple_street_canyon_with_cars` preset for clean RT visualization.

    Scene (probed): ~186 m (x) x 121 m (y); an open E-W road corridor at y~[-10,10]
    (cars on it) flanked by two building rows at y~[+/-15, +/-35], heights 21/50/29 m.
    The gNB sits at the canyon mouth (open cross-street gap x<-70), elevated below the
    rooftops and looking straight down the street, so paths show LOS + symmetric wall
    reflections + ground/car scattering — each ray cleanly distinguishable.

    Smaller than the Munich macro cell, so: corridor UE sampling on the road, lower
    interaction depth, and a small toy UE count. Pass keyword overrides as needed.
    """
    cfg = RTSceneConfig(
        scene_name="simple_street_canyon_with_cars",
        gnb_pos=(-80.0, 0.0, 15.0),       # canyon mouth, centered, below rooftops
        gnb_azimuth_deg=0.0,              # boresight down the street (+x)
        gnb_downtilt_deg=5.0,
        sampling="corridor",
        corridor_x=(-65.0, 80.0),         # along the open road
        corridor_y=(-8.0, 8.0),           # road half-width (between building rows)
        max_depth=8,                      # canyon is small; fewer bounces -> cleaner rays
        n_ue_total=2000,                  # toy dataset
        # Cars + diffuse scattering at depth 8 yield ~50k paths/UE, so the
        # (paths x ant x sc) CFR tensor hits Dr.Jit's 2^32 limit. Keep batch x chunk
        # small to bound it (more, smaller solver calls -- fine for a toy set).
        batch_size=5,
        cfr_chunk=16,
        roof_zmax=5.0,                    # no roof over the road -> indoor ~ False
        seed=40,
    )
    for k, v in overrides.items():
        setattr(cfg, k, v)
    return cfg


def munich_2gnb_config(separation_m: float = 150.0,
                       gnb2_pos: Optional[Tuple[float, float, float]] = None,
                       **overrides) -> RTSceneConfig:
    """Two-gNB Munich preset for cooperative localization (geometric diversity).

    gNB0 = the los15 primary (rooftop, azimuth 170 deg). gNB1 is placed `separation_m`
    metres PERPENDICULAR to gNB0's boresight (same height) and aimed (look_at) at the
    primary UE-region centroid, so it observes the same UEs from a ~side-on bearing =
    a triangulation baseline. Pass an explicit `gnb2_pos` to override the placement.

    Rationale: the 2nd vantage point gives the deep-indoor/NLOS tail an INDEPENDENT
    channel — the lever the identifiability diagnostic flagged for the tail (single-gNB
    ambiguity is ~0, so a 2nd gNB pays off on the hard/unreached UEs, not the median).
    PLACEMENT IS A GEOMETRY GUESS until checked against the Munich buildings: preview
    with scene_render / scene_explore and adjust gnb2_pos before the full 100k run.
    """
    cfg = RTSceneConfig(scene_name="munich", fc=3.5e9, bandwidth=100e6, n_sub=1024,
                        n_taps=64, n_tx_rows=8, n_tx_cols=8, n_rx=1,
                        gnb_azimuth_deg=170.0, gnb_downtilt_deg=10.0,
                        sector_span_deg=120.0, sector_r_min=30.0, sector_r_max=300.0,
                        enable_scattering=True, scattering_coefficient=0.5,
                        n_ue_total=100000, max_depth=10,
                        # 2 gNBs double the CFR (paths x TX x ant x freq) tensor -> a
                        # high-scattering batch overflows Dr.Jit's 2^32 limit at the
                        # single-gNB chunking. Smaller batch + freq chunk bound it
                        # (output-identical; chunks are concatenated). ~4x headroom.
                        batch_size=20, cfr_chunk=16,
                        synthetic_array=True, diffuse_reflection=True, refraction=True,
                        normalize_cfr=False, seed=40)
    az0 = np.deg2rad(cfg.gnb_azimuth_deg)
    rmid = 0.5 * (cfg.sector_r_min + cfg.sector_r_max)
    centroid = (cfg.gnb_pos[0] + rmid * np.cos(az0),
                cfg.gnb_pos[1] + rmid * np.sin(az0), cfg.ue_height)
    if gnb2_pos is None:                       # perpendicular offset = triangulation baseline
        perp = az0 + np.pi / 2.0
        gnb2_pos = (cfg.gnb_pos[0] + separation_m * np.cos(perp),
                    cfg.gnb_pos[1] + separation_m * np.sin(perp),
                    cfg.gnb_pos[2])
    cfg.gnbs = [
        {"pos": tuple(cfg.gnb_pos), "azimuth_deg": cfg.gnb_azimuth_deg,
         "downtilt_deg": cfg.gnb_downtilt_deg},
        {"pos": tuple(float(c) for c in gnb2_pos),
         "look_at": tuple(float(c) for c in centroid)},
    ]
    for k, v in overrides.items():
        setattr(cfg, k, v)
    return cfg


def munich_3gnb_config(separation_m: float = 150.0,
                       gnb3_pos: Optional[Tuple[float, float, float]] = None,
                       **overrides) -> RTSceneConfig:
    """Three-gNB Munich preset = munich_2gnb_config + a 3rd anchor that BRACKETS the
    UE cloud (mirror of gNB1 on the OPPOSITE perpendicular side of gNB0's boresight).

    gNB0/gNB1 placements are byte-identical to munich_2gnb_config (same seed/UE
    sampling), so a 1/2/3-anchor sweep on this dataset reproduces the 1/2 numbers and
    adds the 3rd cleanly. gNB2 on the far perpendicular side turns the two-anchor
    baseline into a triangle straddling the UE centroid -> better GDOP and a 3rd look
    angle for UEs still in deep shadow to both gNB0 and gNB1 (the residual tail).

    A 3rd TX makes the Dr.Jit CFR tensor 1.5x the 2-gNB size; batch_size/cfr_chunk are
    scaled down so the peak tensor stays <= the validated 2-gNB peak (output-identical,
    chunks concatenated). PLACEMENT IS A GEOMETRY GUESS -- preview before the full run.
    """
    cfg = munich_2gnb_config(separation_m=separation_m)
    az0 = np.deg2rad(cfg.gnb_azimuth_deg)
    rmid = 0.5 * (cfg.sector_r_min + cfg.sector_r_max)
    centroid = (cfg.gnb_pos[0] + rmid * np.cos(az0),
                cfg.gnb_pos[1] + rmid * np.sin(az0), cfg.ue_height)
    if gnb3_pos is None:                       # mirror of gNB1: opposite perpendicular side
        perp = az0 - np.pi / 2.0
        gnb3_pos = (cfg.gnb_pos[0] + separation_m * np.cos(perp),
                    cfg.gnb_pos[1] + separation_m * np.sin(perp),
                    cfg.gnb_pos[2])
    cfg.gnbs = cfg.gnbs + [
        {"pos": tuple(float(c) for c in gnb3_pos),
         "look_at": tuple(float(c) for c in centroid)},
    ]
    # 3 TX -> 1.5x CFR tensor; keep batch*n_gnb and batch*n_gnb*chunk <= 2-gNB peak
    cfg.batch_size = 13
    cfg.cfr_chunk = 10
    for k, v in overrides.items():
        setattr(cfg, k, v)
    return cfg


def munich_3gnb_tri_config(radius_m: Optional[float] = None, **overrides) -> RTSceneConfig:
    """Three-gNB Munich preset with a NON-COLLINEAR (equilateral) triangle layout — fixes GDOP.

    The legacy `munich_3gnb_config` puts gNB1/gNB2 as opposite-side perpendicular MIRRORS of
    gNB0, so all three are EXACTLY COLLINEAR (gNB0 the midpoint). Collinear anchors make
    range-only / TDOA multilateration rank-deficient (see classical_loc_baseline
    `_toa_trilaterate` + the CRLB ToA-only-unobservable finding) -> classical TDOA/RTT look
    terrible from degenerate geometry, not inherent inferiority (the strawman 38.843 §1/§8.4
    warn against). This preset keeps gNB0 = the established los15 primary (it defines UE
    sampling) and places gNB1, gNB2 at +120deg / +240deg around the UE-region CENTROID
    (relative to the centroid->gNB0 bearing), at the same radius as gNB0, so the three anchors
    form a triangle straddling the UE cloud (good GDOP, 3 independent look angles). All anchors
    look_at the centroid. PLACEMENT IS A GEOMETRY GUESS — smoke/preview before the full run.
    """
    cfg = munich_2gnb_config()                       # base radio + gNB0-primary UE sampling
    az0 = np.deg2rad(cfg.gnb_azimuth_deg)
    rmid = 0.5 * (cfg.sector_r_min + cfg.sector_r_max)
    G0 = np.asarray(cfg.gnb_pos, float)
    C = np.array([G0[0] + rmid * np.cos(az0), G0[1] + rmid * np.sin(az0), cfg.ue_height])
    r = float(radius_m) if radius_m else float(np.hypot(G0[0] - C[0], G0[1] - C[1]))
    base = np.arctan2(G0[1] - C[1], G0[0] - C[0])    # centroid -> gNB0 bearing (anchor 0)
    centroid = tuple(float(c) for c in C)
    gnbs = [{"pos": tuple(float(c) for c in cfg.gnb_pos), "azimuth_deg": cfg.gnb_azimuth_deg,
             "downtilt_deg": cfg.gnb_downtilt_deg}]
    for k in (1, 2):                                 # +120deg, +240deg around the centroid
        ang = base + k * 2.0 * np.pi / 3.0
        pos = (float(C[0] + r * np.cos(ang)), float(C[1] + r * np.sin(ang)), float(G0[2]))
        gnbs.append({"pos": pos, "look_at": centroid})
    cfg.gnbs = gnbs
    cfg.batch_size = 13                              # 3 TX -> 1.5x CFR tensor (== munich_3gnb)
    cfg.cfr_chunk = 10
    for k, v in overrides.items():
        setattr(cfg, k, v)
    return cfg


def munich_dualpol_config(n_ue: int = 10000, **overrides) -> RTSceneConfig:
    """Single-gNB Munich preset with a DUAL-POLARIZED UE (rank-2 source) — Tier-4 rank>1 CSI.

    Mirrors the production single-gNB rank-1 dataset (`rt_localization_data_gen.py`: az 235deg,
    span 120deg, r 30-300 m, 8x8 V gNB, 100 MHz / 1024 sub, scattering on, normalize_cfr off) but
    sets a CROSS-POLARIZED UE antenna (`rx_polarization="cross"` -> 2 ports). The per-subcarrier
    channel is then C^{2 x 64} with up to 2 spatial layers (feasibility: NLOS layer-2 capacity-share
    ~0.21, see diag_rank2_feasibility). Output channel shape gains the port axis: (B, 2, 64, n_taps).
    batch_size/cfr_chunk halved vs rank-1 because the 2-port CFR doubles the (paths x ant x freq)
    Dr.Jit tensor. Keep `didactic=False` (the one-UE dump is single-port only).
    """
    cfg = RTSceneConfig(
        scene_name="munich", fc=3.5e9, bandwidth=100e6, n_sub=1024, n_taps=64,
        n_tx_rows=8, n_tx_cols=8, n_rx=1, rx_polarization="cross",
        gnb_azimuth_deg=235.0, gnb_downtilt_deg=10.0, sector_span_deg=120.0,
        sector_r_min=30.0, sector_r_max=300.0, enable_scattering=True,
        scattering_coefficient=0.5, n_ue_total=n_ue, batch_size=12, cfr_chunk=8,
        max_depth=10, synthetic_array=True, diffuse_reflection=True, refraction=True,
        nlos_only=False, normalize_cfr=False, seed=40, didactic=False)
    for k, v in overrides.items():
        setattr(cfg, k, v)
    return cfg


def _set_scattering(scene, coeff: float) -> None:
    """Enable diffuse scattering by setting a non-zero scattering coefficient on all
    materials (Sionna defaults to 0 -> diffuse_reflection flag would otherwise be inert).
    The default per-material scattering pattern (Lambertian) is kept."""
    for _, mat in scene.radio_materials.items():
        mat.scattering_coefficient = coeff


def _gnb_target_from_spec(spec: dict) -> list:
    """Boresight target point for one gNB spec: an explicit 'look_at' point, or the
    ground point implied by 'azimuth_deg' + 'downtilt_deg' (boresight hits the ground)."""
    pos = spec["pos"]
    if spec.get("look_at") is not None:
        return [float(c) for c in spec["look_at"]]
    az = np.deg2rad(spec["azimuth_deg"])
    dt = np.deg2rad(spec["downtilt_deg"])
    d = pos[2] / np.tan(dt)               # horizontal distance where boresight hits ground
    return [float(pos[0] + d * np.cos(az)), float(pos[1] + d * np.sin(az)), 0.0]


def _gnb_look_at_target(cfg: RTSceneConfig) -> list:
    """Legacy single-gNB boresight target (kept for external callers) = primary spec."""
    return _gnb_target_from_spec(cfg.gnb_specs[0])


def build_scene(cfg: RTSceneConfig) -> Tuple["sionna.rt.Scene", PathSolver, np.ndarray]:
    """Load scene, enable scattering, configure arrays + oriented gNB, return (scene, solver, freqs)."""
    scene_path = getattr(sionna.rt.scene, cfg.scene_name)
    scene = load_scene(scene_path, merge_shapes=True)
    scene.frequency = cfg.fc

    if cfg.enable_scattering:
        _set_scattering(scene, cfg.scattering_coefficient)

    # gNB = transmitter (downlink). 8x8 UPA, single-pol V -> exactly 64 ports.
    scene.tx_array = PlanarArray(num_rows=cfg.n_tx_rows, num_cols=cfg.n_tx_cols,
                                 vertical_spacing=0.5, horizontal_spacing=0.5,
                                 pattern="tr38901", polarization="V")
    scene.rx_array = PlanarArray(num_rows=1, num_cols=cfg.n_rx,
                                 vertical_spacing=0.5, horizontal_spacing=0.5,
                                 pattern="iso", polarization=cfg.rx_polarization)

    # One or more gNBs (transmitters). All share the identical 8x8 UPA geometry
    # (scene.tx_array); each gets its own position + boresight. Single-gNB keeps the
    # legacy name "gnb" so existing datasets/tools are byte-unaffected.
    for k, spec in enumerate(cfg.gnb_specs):
        name = "gnb" if cfg.n_gnb == 1 else f"gnb{k}"
        tx = Transmitter(name, position=[float(c) for c in spec["pos"]])
        scene.add(tx)
        tx.look_at(_gnb_target_from_spec(spec))   # azimuth+downtilt or explicit look_at

    solver = PathSolver()
    # Contiguous wideband subcarrier grid (no PRB decimation), as numpy for chunking.
    freqs = np.array(subcarrier_frequencies(num_subcarriers=cfg.n_sub,
                                            subcarrier_spacing=cfg.subcarrier_spacing))
    return scene, solver, freqs


def scene_xy_bounds(scene) -> Tuple[np.ndarray, np.ndarray]:
    """Return (xy_min, xy_max) of the scene from its Mitsuba bounding box."""
    bbox = scene.mi_scene.bbox()
    lo = np.array([bbox.min.x, bbox.min.y], dtype=np.float64)
    hi = np.array([bbox.max.x, bbox.max.y], dtype=np.float64)
    return lo, hi


def sample_positions(cfg: RTSceneConfig, scene, n: int,
                     rng: np.random.Generator) -> np.ndarray:
    """Uniformly sample n UE [X,Y] over the gNB's illuminated region.

    Two modes (cfg.sampling):
      "wedge"    : macro sector — azimuth uniform in [boresight +/- span/2],
                   radius area-uniform in [r_min, r_max] (Munich-style).
      "corridor" : street strip — x,y uniform in [corridor_x] x [corridor_y]
                   (street-canyon-style; keeps UEs on the road, not in buildings).
    Clipped to scene extent. Building/blocked positions are dropped downstream.
    """
    if cfg.sampling == "corridor":
        x = rng.uniform(cfg.corridor_x[0], cfg.corridor_x[1], size=n)
        y = rng.uniform(cfg.corridor_y[0], cfg.corridor_y[1], size=n)
        xy = np.stack([x, y], axis=1).astype(np.float32)
        lo, hi = scene_xy_bounds(scene)
        xy[:, 0] = np.clip(xy[:, 0], lo[0], hi[0])
        xy[:, 1] = np.clip(xy[:, 1], lo[1], hi[1])
        return xy

    az0 = np.deg2rad(cfg.gnb_azimuth_deg)
    half = np.deg2rad(cfg.sector_span_deg / 2.0)
    az = rng.uniform(az0 - half, az0 + half, size=n)
    r = np.sqrt(rng.uniform(cfg.sector_r_min ** 2, cfg.sector_r_max ** 2, size=n))
    x = cfg.gnb_pos[0] + r * np.cos(az)
    y = cfg.gnb_pos[1] + r * np.sin(az)
    xy = np.stack([x, y], axis=1).astype(np.float32)
    lo, hi = scene_xy_bounds(scene)
    xy[:, 0] = np.clip(xy[:, 0], lo[0], hi[0])
    xy[:, 1] = np.clip(xy[:, 1], lo[1], hi[1])
    return xy


def indoor_flags(scene, ue_xy: np.ndarray, ue_height: float,
                 zmax: float = 100.0) -> np.ndarray:
    """Geometric indoor/outdoor label: True iff a roof/geometry is directly above the UE."""
    n = ue_xy.shape[0]
    o = mi.Point3f(ue_xy[:, 0], ue_xy[:, 1], np.full(n, ue_height, np.float32))
    d = mi.Vector3f(np.zeros(n, np.float32), np.zeros(n, np.float32), np.ones(n, np.float32))
    si = scene.mi_scene.ray_intersect(mi.Ray3f(o, d))
    hit = np.array(si.is_valid())
    dist = np.array(si.t)
    return hit & (dist < zmax)


def _los_flags(paths, gnb_positions, ue_xy: np.ndarray,
               ue_height: float, tol_s: float) -> np.ndarray:
    """Per-(UE, gNB) LOS flag: True iff first-path delay ~= geometric ||gnb-ue||/c.

    paths.cir delays are (num_rx=UE, num_tx=gNB, max_paths). Returns (n_ue, n_gnb)
    bool, squeezed to (n_ue,) for a single gNB so legacy datasets are unchanged.
    `gnb_positions` is the list of gNB (x,y,z) (cfg.gnb_specs order).
    """
    _, tau = paths.cir(normalize_delays=False, out_type="numpy")
    tau = np.asarray(tau)
    n_ue = ue_xy.shape[0]
    n_gnb = len(gnb_positions)
    los = np.zeros((n_ue, n_gnb), dtype=bool)
    for i in range(n_ue):
        ue_xyz = np.array([ue_xy[i, 0], ue_xy[i, 1], ue_height], dtype=np.float64)
        for g in range(n_gnb):
            geo_delay = np.linalg.norm(np.asarray(gnb_positions[g], np.float64) - ue_xyz) / C
            tg = np.asarray(tau[i, g]).ravel()
            tg = tg[np.isfinite(tg) & (tg > 0)]
            if tg.size:
                los[i, g] = abs(tg.min() - geo_delay) < tol_s
    return los[:, 0] if n_gnb == 1 else los


def _first_path_toa(paths, n_ue: int, n_gnb: int) -> np.ndarray:
    """Per-(UE, gNB) absolute first-arriving-path delay [s] -> (n_ue, n_gnb) float64.

    This is the ACTUAL earliest path (LOS direct OR, in NLOS, the first reflection),
    so the NLOS positive bias is preserved on purpose — that bias is exactly what
    makes classical ToA/RTT/TDoA localization degrade, the effect a baseline must show.
    Unreached anchors (no finite positive delay) are NaN. Independent of the
    delay-normalization applied to the stored CSI (that only shifts the time axis).
    """
    _, tau = paths.cir(normalize_delays=False, out_type="numpy")
    tau = np.asarray(tau)                              # (n_ue, n_gnb, max_paths)
    toa = np.full((n_ue, n_gnb), np.nan, dtype=np.float64)
    for i in range(n_ue):
        for g in range(n_gnb):
            tg = np.asarray(tau[i, g]).ravel()
            tg = tg[np.isfinite(tg) & (tg > 0)]
            if tg.size:
                toa[i, g] = float(tg.min())
    return toa


def _cfr_chunked(paths, freqs_np: np.ndarray, normalize: bool, chunk: int) -> np.ndarray:
    """Evaluate paths.cfr() over the wideband grid in subcarrier chunks and concatenate.

    Diffuse scattering can produce huge path counts; computing all subcarriers at once
    makes the (paths x freqs) tensor exceed Dr.Jit's 2^32-element limit. Chunking the
    frequency axis bounds the per-call tensor regardless of path count.
    """
    cols = []
    for s in range(0, len(freqs_np), chunk):
        fc = dr.cuda.ad.Float(freqs_np[s:s + chunk])
        h = paths.cfr(frequencies=fc, normalize=normalize,
                      normalize_delays=True, out_type="numpy")
        cols.append(h)
    return np.concatenate(cols, axis=-1)


def cfr_to_delay(h: np.ndarray, n_taps: int) -> np.ndarray:
    """Wideband CFR (..., n_sub) -> delay domain via IFFT over subcarriers, keep n_taps.

    With normalize_delays=True the first path sits at tap 0, so energy concentrates in
    the leading taps (CsiNet-style truncation). Returns complex64 (..., n_taps).
    """
    h_delay = np.fft.ifft(h, axis=-1)
    return h_delay[..., :n_taps].astype(np.complex64)


_DIDACTIC_DONE = False


def _didactic_dump(cfg: RTSceneConfig, paths, h_freq: np.ndarray, h_delay: np.ndarray,
                   ue_xy: np.ndarray, los: np.ndarray, indoor: np.ndarray) -> None:
    """Print ONE fully worked UE example of the key RT objects and transforms.

    Didactic + debugging aid: shows how a single UE's geometry maps to the ray-traced
    paths, the frequency-domain CFR, the IFFT to the delay-domain channel matrix (and
    why truncating to n_taps is safe), and the per-antenna 8x8 UPA response. Runs once
    per process (guarded by the module flag) so it never spams the batch loop.
    """
    global _DIDACTIC_DONE
    if _DIDACTIC_DONE:
        return
    power = np.sum(np.abs(h_delay) ** 2, axis=(1, 2))
    valid = np.where(power > 0)[0]
    if valid.size == 0:
        return                                  # wait for a batch with a usable UE
    i = int(valid[0])
    _DIDACTIC_DONE = True

    gnb = np.array(cfg.gnb_pos, dtype=np.float64)
    ue = np.array([ue_xy[i, 0], ue_xy[i, 1], cfg.ue_height], dtype=np.float64)
    dist = float(np.linalg.norm(gnb - ue))
    geo_delay = dist / C

    # Path geometry for this UE (un-normalized delays).
    _, tau = paths.cir(normalize_delays=False, out_type="numpy")
    tau_i = np.asarray(tau[i]).ravel()
    tau_i = tau_i[np.isfinite(tau_i) & (tau_i > 0)]
    n_paths = int(tau_i.size)
    first_delay = float(tau_i.min()) if n_paths else float("nan")

    Hf = h_freq[i]                              # (64, n_sub) frequency-domain CFR
    Hd = h_delay[i]                             # (64, n_taps) delay-domain (truncated, stored)

    # Full-resolution delay response -> how much energy the n_taps truncation keeps.
    full_delay = np.fft.ifft(Hf, axis=-1)       # (64, n_sub)
    e_total = float(np.sum(np.abs(full_delay) ** 2))
    e_kept = float(np.sum(np.abs(full_delay[:, :cfg.n_taps]) ** 2))
    frac_kept = e_kept / e_total if e_total > 0 else float("nan")

    opts = np.get_printoptions()
    # suppress=False -> keep scientific notation: absolute channel gains are ~1e-6
    # (path loss retained when normalize_cfr=False); suppress=True rounds them to 0.000.
    np.set_printoptions(precision=3, suppress=False, linewidth=110)
    line = "-" * 78
    print("\n" + "=" * 78)
    print("DIDACTIC EXAMPLE  -  one fully worked UE (printed once per run)")
    print("=" * 78)
    print(f"UE index in batch  : {i}")
    print(f"UE position [X,Y,z]: {ue}  (m)")
    print(f"gNB position       : {gnb}  (m)")
    print(f"Euclid. distance   : {dist:8.2f} m     geometric delay = {geo_delay*1e9:7.2f} ns")
    print(f"LOS flag           : {bool(los[i])}     indoor flag = {bool(indoor[i])}")
    print(line)
    print(f"RT paths found     : {n_paths}")
    if n_paths:
        print(f"first-path delay   : {first_delay*1e9:7.2f} ns   "
              f"(delta vs geom = {(first_delay-geo_delay)*1e9:+.2f} ns; LOS tol = +/-{cfg.los_tol_ns} ns)")
        print(f"max delay (spread) : {tau_i.max()*1e9:7.2f} ns")
    print(line)
    print(f"[1] CFR  H_freq  (frequency domain)   shape={Hf.shape}  dtype={Hf.dtype}")
    print(f"    downlink channel per (antenna port, subcarrier); complex gain.")
    print(f"    absolute gains (path loss retained, normalize_cfr={cfg.normalize_cfr}); "
          f"peak |H_freq| = {float(np.abs(Hf).max()):.3e}")
    print(f"    H_freq[ant0, sc0:4]       = {Hf[0, :4]}")
    print(f"    |H_freq[ant0, sc0:4]|     = {np.abs(Hf[0, :4])}")
    print(f"    angle(.) [deg]            = {np.angle(Hf[0, :4], deg=True)}")
    print(line)
    print(f"[2] H_delay = IFFT_sc(H_freq), truncated to n_taps={cfg.n_taps}   "
          f"shape={Hd.shape}  dtype={Hd.dtype}")
    print(f"    this is the stored angle/delay CSI fed to the model.")
    print(f"    energy in first {cfg.n_taps} taps = {frac_kept*100:6.2f}% "
          f"of the full {cfg.n_sub}-tap response  (truncation loss = {(1-frac_kept)*100:.2f}%)")
    tap_e = np.sum(np.abs(Hd) ** 2, axis=0)     # energy per tap (summed over antennas)
    tap_e_db = 10 * np.log10(tap_e / (tap_e.max() + 1e-30) + 1e-12)
    print(f"    per-tap energy, first 12 (dB rel. peak): {tap_e_db[:12]}")
    print(line)
    print(f"[3] Array response at tap 0 over the {cfg.n_tx_rows}x{cfg.n_tx_cols} UPA "
          f"(|H_delay[:,0]| reshaped, dB rel. peak):")
    g = np.abs(Hd[:, 0]).reshape(cfg.n_tx_rows, cfg.n_tx_cols)
    g_db = 20 * np.log10(g / (g.max() + 1e-30) + 1e-12)
    print(np.array2string(g_db, precision=1, floatmode="fixed"))
    print(f"    cols = azimuth, rows = elevation  -> the 3D-beamforming spatial signature.")
    print(f"total channel power ||H_delay||_F^2 = {power[i]:.3e} (linear) = "
          f"{10 * np.log10(power[i] + 1e-30):.1f} dB  [absolute path gain]")
    print("=" * 78 + "\n", flush=True)
    np.set_printoptions(**opts)                 # restore caller's print settings


def generate_batch(scene, solver, freqs, ue_xy: np.ndarray,
                   cfg: RTSceneConfig) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Ray-trace one batch of UEs.

    Returns (H, xy, los, indoor) AFTER dropping zero-power UEs:
        H:      (M, 64, n_taps) complex64   delay-domain, M <= B
        xy:     (M, 2)          float32
        los:    (M,)            bool
        indoor: (M,)            bool         (roof above UE)
    """
    indoor = indoor_flags(scene, ue_xy, cfg.ue_height, cfg.roof_zmax)

    rx_names = []
    for i, (x, y) in enumerate(ue_xy):
        scene.add(Receiver(f"rx{i}", position=[float(x), float(y), cfg.ue_height]))
        rx_names.append(f"rx{i}")

    paths = solver(scene, max_depth=cfg.max_depth, los=True,
                   specular_reflection=cfg.specular_reflection,
                   diffuse_reflection=cfg.diffuse_reflection,
                   refraction=cfg.refraction,
                   synthetic_array=cfg.synthetic_array, seed=cfg.seed)

    h = _cfr_chunked(paths, freqs, cfg.normalize_cfr, cfg.cfr_chunk)
    # h: (num_rx=B, num_rx_ant, num_tx=n_gnb, num_tx_ant=64, num_time=1, n_sub)
    n_rx_ant = h.shape[1]                           # 1 (single-pol) or 2*n_rx (dual-pol), Tier-4
    h_freq = h[:, :, :, :, 0, :]                    # -> (B, n_rx_ant, n_gnb, 64, n_sub)
    h = cfr_to_delay(h_freq, cfg.n_taps)            # -> (B, n_rx_ant, n_gnb, 64, n_taps)
    # Squeeze STRUCTURAL singletons to match conventions. n_rx_ant==1 -> drop the port axis
    # (legacy single-port UE); n_gnb==1 -> drop the gNB axis (legacy single-gNB). The n_rx_ant==1
    # branch is BYTE-IDENTICAL to the pre-Tier-4 code (every existing dataset shape unchanged);
    # dual-pol KEEPS the port axis: single-gNB -> (B, n_rx_ant, 64, *), multi -> (B, n_rx_ant, n_gnb, 64, *).
    if n_rx_ant == 1:
        h_freq, h = h_freq[:, 0], h[:, 0]           # (B, n_gnb, 64, *)
        if cfg.n_gnb == 1:
            h_freq, h = h_freq[:, 0], h[:, 0]       # (B, 64, *)  legacy single-gNB single-port
    elif cfg.n_gnb == 1:
        h_freq, h = h_freq[:, :, 0], h[:, :, 0]     # (B, n_rx_ant, 64, *)  dual-pol single-gNB

    gnb_positions = [s["pos"] for s in cfg.gnb_specs]
    los = _los_flags(paths, gnb_positions, ue_xy, cfg.ue_height, cfg.los_tol_ns * 1e-9)
    # Absolute first-path delay (for classical ToA/RTT/TDoA) while `paths` is still
    # the live solver result (must precede scene.remove of the receivers).
    toa = (_first_path_toa(paths, ue_xy.shape[0], len(gnb_positions))
           if cfg.save_toa else None)

    if cfg.didactic and cfg.n_gnb == 1 and n_rx_ant == 1:   # one-UE dump: single-gNB single-port only
        _didactic_dump(cfg, paths, h_freq, h, ue_xy, los, indoor)

    for n in rx_names:
        scene.remove(n)

    # Drop UEs with no valid path to ANY gNB (deeply shielded / blocked) — zero power.
    # Multi-gNB: a UE reached by >=1 gNB is kept; unreached anchors stay ~0 (the feed
    # masks them by per-anchor norm). axis 0 = UE; sum over remaining (gNB/ant/tap) dims.
    power = np.sum(np.abs(h) ** 2, axis=tuple(range(1, h.ndim)))
    keep = power > 0
    if cfg.save_toa:
        return (h[keep], ue_xy[keep].astype(np.float32), los[keep],
                indoor[keep], toa[keep])
    return h[keep], ue_xy[keep].astype(np.float32), los[keep], indoor[keep]


def generate_dataset(cfg: RTSceneConfig):
    """Generate the dataset batch-by-batch, sampling until n_ue_total *kept* UEs.

    Yields (H, xy, los, indoor) per shard. Oversamples to compensate for dropped
    (blocked) UEs, capped at max_attempts_factor * n_ue_total attempts.
    """
    scene, solver, freqs = build_scene(cfg)
    rng = np.random.default_rng(cfg.seed)

    n_kept = 0
    n_attempts = 0
    max_attempts = cfg.max_attempts_factor * cfg.n_ue_total
    shard = 0
    while n_kept < cfg.n_ue_total and n_attempts < max_attempts:
        b = cfg.batch_size
        ue_xy = sample_positions(cfg, scene, b, rng)
        batch = generate_batch(scene, solver, freqs, ue_xy, cfg)
        if cfg.save_toa:
            H, xy, los, indoor, toa = batch
        else:
            H, xy, los, indoor = batch
            toa = None
        if cfg.nlos_only:
            keep = ~los
            H, xy, los, indoor = H[keep], xy[keep], los[keep], indoor[keep]
            if toa is not None:
                toa = toa[keep]
        n_attempts += b
        n_kept += len(xy)
        shard += 1
        print(f"shard {shard}: attempted {b}, kept {len(xy)} "
              f"(LOS={int(los.sum())} NLOS={int((~los).sum())} | "
              f"indoor={int(indoor.sum())} outdoor={int((~indoor).sum())})  "
              f"kept total={n_kept}/{cfg.n_ue_total}")
        yield (H, xy, los, indoor, toa) if cfg.save_toa else (H, xy, los, indoor)

    if n_kept < cfg.n_ue_total:
        print(f"WARNING: hit attempt cap ({max_attempts}); kept {n_kept}/{cfg.n_ue_total}")


def meta_dict(cfg: RTSceneConfig, scene) -> dict:
    """JSON-serializable metadata sidecar (the runner overwrites xy_min/xy_max with
    the actual kept-position extent for position normalization)."""
    return {
        "sionna_version": sionna.__version__,
        "scene": cfg.scene_name,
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
        "n_rx_ant": cfg.n_rx * (2 if cfg.rx_polarization in ("cross", "VH") else 1),
        "gnb_pos": list(cfg.gnb_pos),
        "gnb_azimuth_deg": cfg.gnb_azimuth_deg,
        "gnb_downtilt_deg": cfg.gnb_downtilt_deg,
        "n_gnb": cfg.n_gnb,
        "gnbs": [{"pos": [float(c) for c in s["pos"]],
                  "azimuth_deg": s.get("azimuth_deg"),
                  "downtilt_deg": s.get("downtilt_deg"),
                  "look_at": ([float(c) for c in s["look_at"]]
                              if s.get("look_at") is not None else None)}
                 for s in cfg.gnb_specs],
        "sector_span_deg": cfg.sector_span_deg,
        "sector_r_min": cfg.sector_r_min,
        "sector_r_max": cfg.sector_r_max,
        "sampling": cfg.sampling,
        "corridor_x": list(cfg.corridor_x),
        "corridor_y": list(cfg.corridor_y),
        "ue_height": cfg.ue_height,
        "enable_scattering": cfg.enable_scattering,
        "scattering_coefficient": cfg.scattering_coefficient,
        "max_depth": cfg.max_depth,
        "synthetic_array": cfg.synthetic_array,
        "specular_reflection": cfg.specular_reflection,
        "diffuse_reflection": cfg.diffuse_reflection,
        "refraction": cfg.refraction,
        "normalize_cfr": cfg.normalize_cfr,
        "nlos_only": cfg.nlos_only,
        "seed": cfg.seed,
        "units": "meters, Hz",
    }
