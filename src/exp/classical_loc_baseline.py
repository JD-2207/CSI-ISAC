"""Classical (non-learned) localization baselines for the multi-gNB ISAC study.

The deep model reads the whole angle-delay CSI codeword; this script asks the
complementary question: how far do the TEXTBOOK 5G positioning primitives get on
the SAME UEs / geographic test split, so we can frame "classical vs learned"?

Two tiers, mirroring the real 3GPP NR positioning toolkit:
  Tier 1  UL-AoA  — per-gNB azimuth/elevation from the 8x8 UPA spatial response
                    (vectorized Bartlett beamformer over a world-frame angle grid;
                    the steering manifold is reconstructed from the known gNB
                    pose and auto-calibrated, sign/handedness, on LOS geometry).
                    * single gNB: bearing ray intersected with the UE-height plane
                      (elevation + known gNB/UE height -> range);
                    * multi gNB: least-squares intersection of the bearing rays.
  Tier 2  ToA / Multi-RTT — needs the absolute first-path delay (shard key `toa`,
                    emitted by rt_munich_3gnb_data_gen.py with SAVE_TOA=1). range =
                    c*toa with finite-bandwidth quantization + timing noise; fused
                    with AoA (range along each bearing) and as ToA-only trilateration.

Honest expectation: classical is competitive in LOS and breaks in NLOS (the first
path is a reflection -> biased AoA/ToA), and a 2nd/3rd anchor helps both tiers in
the tail -- the same mechanism the learned model exploits, but the net also
rescues the NLOS UEs classical geometry cannot.

Reports MAE / p50 / p90 over the geo test split, split by LOS-to-gNB0 vs NLOS,
for 1 / 2 / 3 anchors. CPU/numpy only (no GPU, no Sionna).
"""
import os
import sys
import json
import argparse

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from data_feed import load_rt_shards, _split_indices_geo  # noqa: E402

C = 299_792_458.0


# --------------------------------------------------------------------------- #
# data loading (+ optional toa key, which load_rt_shards does not return)
# --------------------------------------------------------------------------- #
def load_with_toa(data_dir):
    import glob
    H, xy, los, indoor, meta = load_rt_shards(data_dir)
    toa = None
    shards = sorted(glob.glob(os.path.join(data_dir, "shard_*.npz")))
    if shards and "toa" in np.load(shards[0]).files:
        toa = np.concatenate([np.load(s)["toa"] for s in shards]).astype(np.float64)
    return H, xy, los, indoor, meta, toa


def gnb_boresight(spec):
    """Unit boresight vector of a gNB from meta `gnbs` entry (look_at or az/downtilt)."""
    pos = np.asarray(spec["pos"], np.float64)
    if spec.get("look_at") is not None:
        b = np.asarray(spec["look_at"], np.float64) - pos
    else:
        az = np.deg2rad(spec["azimuth_deg"])
        el = -np.deg2rad(spec["downtilt_deg"])          # downtilt = look below horizon
        b = np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
    return b / np.linalg.norm(b)


# --------------------------------------------------------------------------- #
# UPA steering manifold (reconstructed from gNB pose; convention auto-calibrated)
# --------------------------------------------------------------------------- #
def upa_elem_positions(boresight, n_rows, n_cols, lam, spacing=0.5, convention="sionna"):
    """World-frame positions (n_ant,3) of the UPA elements, index i = r*n_cols+c.

    EXACT Sionna manifold (verified against scene.tx_array.positions + tx.orientation):
      local element (x=0 plane, boresight=+x): y = (r-(R-1)/2)*d   (slow index -> horiz)
                                               z = -(c-(C-1)/2)*d  (fast index -> vert)
      orientation: Rz(az)Ry(el) with ZERO roll (look_at convention). az/el from boresight.
    No free convention left except the global phase sign (resolved on LOS in run()).

    `convention="deepmimo"`: DeepMIMO's [n_rows,n_cols] UPA maps the two array dims to the
    SWAPPED physical axes vs Sionna (slow/row index -> VERTICAL z, fast/col index -> HORIZONTAL
    y, with a y-handedness flip). Verified empirically against ground-truth gNB->UE geometry on
    LOS UEs (city_0_newyork LOS AoA p50 0.7deg). The global phase sign is still resolved on LOS.
    """
    d = spacing * lam
    i = np.arange(n_rows * n_cols)
    r, c = i // n_cols, i % n_cols
    if convention == "deepmimo":
        local = np.stack([np.zeros_like(i, float),
                          -(c - (n_cols - 1) / 2.0) * d,        # col -> horizontal y (flip)
                          (r - (n_rows - 1) / 2.0) * d], axis=1)  # row -> vertical z
    else:
        local = np.stack([np.zeros_like(i, float),
                          (r - (n_rows - 1) / 2.0) * d,
                          -(c - (n_cols - 1) / 2.0) * d], axis=1)   # (n_ant,3)
    x_ax = boresight / np.linalg.norm(boresight)
    az = np.arctan2(x_ax[1], x_ax[0]); el = np.arcsin(-x_ax[2])
    ca, sa, ce, se = np.cos(az), np.sin(az), np.cos(el), np.sin(el)
    R = np.array([[ca, -sa, 0], [sa, ca, 0], [0, 0, 1.0]]) @ np.array(
        [[ce, 0, se], [0, 1, 0], [-se, 0, ce]])
    return (R @ local.T).T                               # (n_ant,3) world offsets (rel gNB)


def steer_matrix(elem_pos, dirs, lam, sign):
    """Bartlett steering matrix S (n_dir, n_ant) for unit world directions `dirs`."""
    k0 = 2 * np.pi / lam
    phase = sign * k0 * (dirs @ elem_pos.T)             # (n_dir, n_ant)
    return np.exp(1j * phase).astype(np.complex64)


def dir_grid(az_deg, el_deg):
    az = np.deg2rad(az_deg); el = np.deg2rad(el_deg)
    A, E = np.meshgrid(az, el, indexing="ij")
    A = A.ravel(); E = E.ravel()
    d = np.stack([np.cos(E) * np.cos(A), np.cos(E) * np.sin(A), np.sin(E)], axis=1)
    return d, A, E


def snapshot(H_g):
    """Per-UE antenna snapshot (n,64) at the strongest delay tap of each UE."""
    p = (np.abs(H_g) ** 2).sum(axis=1)                  # (n, n_taps) power over antennas
    tap = p.argmax(axis=1)                              # (n,)
    return H_g[np.arange(len(H_g)), :, tap]             # (n, 64)


def aoa_directions(X, elem_pos, lam, sign, grid, boresight=None, front_deg=88.0):
    """Argmax-Bartlett world direction per snapshot row. Returns (n,3) unit dirs.

    A planar array (all elements at local x=0) is front/back AMBIGUOUS: the phase only
    sees the projection onto the panel, so a source and its boresight-mirror are
    indistinguishable. gNBs illuminate only their front sector, so restrict the search
    to the front hemisphere (d.boresight > cos(front_deg)) to resolve the ambiguity.
    """
    dirs, _, _ = grid
    if boresight is not None:
        keep = dirs @ (boresight / np.linalg.norm(boresight)) > np.cos(np.deg2rad(front_deg))
        dirs = dirs[keep]
    S = steer_matrix(elem_pos, dirs, lam, sign)         # (n_dir, 64)
    best = np.empty((len(X), 3))
    Sc = np.conj(S)
    for s in range(0, len(X), 4096):                    # chunk to bound RAM
        P = np.abs(X[s:s + 4096] @ Sc.T) ** 2           # (chunk, n_dir)
        best[s:s + 4096] = dirs[P.argmax(axis=1)]
    return best


# --------------------------------------------------------------------------- #
# geometry: rays -> position
# --------------------------------------------------------------------------- #
def ray_ls_intersect(origins, dirs):
    """Least-squares point closest to a set of rays. origins/dirs: (G,3). -> (3,)."""
    A = np.zeros((3, 3)); b = np.zeros(3)
    for o, d in zip(origins, dirs):
        d = d / np.linalg.norm(d)
        P = np.eye(3) - np.outer(d, d)
        A += P; b += P @ o
    return np.linalg.solve(A + 1e-9 * np.eye(3), b)


def ray_plane_xy(origin, d, z=1.5):
    """Intersect a ray with the horizontal UE plane z=const -> (x,y)."""
    if abs(d[2]) < 1e-6:
        return origin[:2] + d[:2] * 50.0                # near-horizontal: no range cue
    t = (z - origin[2]) / d[2]
    return (origin + t * d)[:2]


# --------------------------------------------------------------------------- #
# 38.855 truncated-Gaussian timing-error model (network sync + Rx/Tx)
# --------------------------------------------------------------------------- #
def _trunc_gauss(rng, std, size, trunc=2.0):
    """Zero-mean Gaussian, std `std`, truncated to [-trunc*std, +trunc*std] (38.855 T6.1.1-1)."""
    if std <= 0:
        return np.zeros(size)
    x = rng.normal(0.0, std, size)
    return np.clip(x, -trunc * std, trunc * std)


def apply_timing(toa, T1_sync, T1_rxtx, rng, sync_invariant=False):
    """Inject the 38.855 timing-error model onto first-path delays (s). `toa` (M,G).

    Two independent truncated-Gaussian components (std = T1, trunc [-2T1, 2T1]):
      - network-sync : per-gNB clock offset, CONSTANT over UEs (the gNB clock). Cancels for
        Multi-RTT (`sync_invariant=True`, round-trip removes per-anchor clock bias, 38.855
        §8.3.2) but persists for (absolute-ToA / TDOA) methods.
      - Rx/Tx        : per-link UE/gNB Tx-Rx timing error, drawn per measurement.
    """
    M, G = toa.shape
    out = toa.copy()
    if not sync_invariant:
        out = out + _trunc_gauss(rng, T1_sync, (1, G))        # broadcast per-gNB over UEs
    out = out + _trunc_gauss(rng, T1_rxtx, (M, G))
    return out


# --------------------------------------------------------------------------- #
# range / RSTD geometry solvers (Gauss-Newton, weighted)
# --------------------------------------------------------------------------- #
def range_solve_xy(origins, ranges, z, w=None, init=None, iters=8):
    """Weighted multilateration on (x,y) from ABSOLUTE 3D ranges (Multi-RTT / abs-ToA).

    origins (n,3), ranges (n,), weights (n,). >=2 anchors. Gauss-Newton from the anchor
    centroid; degenerate (collinear) geometry just converges poorly -> caller exposes it.
    """
    n = len(origins)
    if n < 2:
        return np.array([np.nan, np.nan])
    w = np.ones(n) if w is None else np.asarray(w, float)
    p = origins[:, :2].mean(0) if init is None else np.asarray(init, float)
    for _ in range(iters):
        d3 = np.sqrt(((p - origins[:, :2]) ** 2).sum(1) + (z - origins[:, 2]) ** 2)
        res = d3 - ranges                                   # (n,)
        J = (p - origins[:, :2]) / d3[:, None]              # (n,2)
        WJ = J * w[:, None]
        H = WJ.T @ J + 1e-6 * np.eye(2)
        p = p - np.linalg.solve(H, WJ.T @ res)
    return p


def tdoa_solve_xy(origins, rstd_rng, z, w=None, init=None, iters=12):
    """Hyperbolic TDOA on (x,y) from RSTD ranges relative to anchor 0.

    origins (n,3) (anchor 0 = reference), rstd_rng (n-1,) = c*(toa_g - toa_0) for g=1..n-1.
    2D hyperbolic positioning needs >=3 anchors (>=2 RSTDs); fewer -> NaN (under-determined).
    Differencing cancels a common UE clock but NOT per-gNB network-sync offsets (so TDOA is
    sync-sensitive, unlike Multi-RTT). Gauss-Newton.
    """
    n = len(origins)
    if n < 3:
        return np.array([np.nan, np.nan])
    w = np.ones(n - 1) if w is None else np.asarray(w, float)
    p = origins[:, :2].mean(0) if init is None else np.asarray(init, float)
    for _ in range(iters):
        d3 = np.sqrt(((p - origins[:, :2]) ** 2).sum(1) + (z - origins[:, 2]) ** 2)  # (n,)
        u = (p - origins[:, :2]) / d3[:, None]                                       # (n,2)
        res = (d3[1:] - d3[0]) - rstd_rng                                            # (n-1,)
        J = u[1:] - u[0]                                                             # (n-1,2)
        WJ = J * w[:, None]
        H = WJ.T @ J + 1e-6 * np.eye(2)
        p = p - np.linalg.solve(H, WJ.T @ res)
    return p


def tdoa_mitigated_xy(origins, rstd_rng, z, mode, los_flags=None, iters=12):
    """DL-TDOA with NLOS mitigation. `mode`:
      'raw'   - equal weights (the §8.4 strawman; biased by NLOS first paths).
      'rwls'  - iteratively reweighted LS: w = 1/(|residual| + eps) (down-weight NLOS outliers).
      'genie' - keep only LOS anchors (Sionna `los` oracle) + drop the worst residual (RANSAC-lite).
      'tri'   - triangle-inequality / NLOS-path drop: discard the largest-residual anchor while
                >=3 remain and it exceeds a robust threshold (BLADE-style).
    `rstd_rng` is indexed g=1..n-1 (relative to anchor 0); `los_flags` (n,) over all anchors.
    """
    n = len(origins)
    if n < 3:
        return np.array([np.nan, np.nan])
    if mode == "raw":
        return tdoa_solve_xy(origins, rstd_rng, z, iters=iters)
    if mode == "rwls":
        w = np.ones(n - 1)
        p = tdoa_solve_xy(origins, rstd_rng, z, w=w, iters=iters)
        for _ in range(3):
            d3 = np.sqrt(((p - origins[:, :2]) ** 2).sum(1) + (z - origins[:, 2]) ** 2)
            res = (d3[1:] - d3[0]) - rstd_rng
            w = 1.0 / (np.abs(res) + 1.0)               # 1 m softening
            p = tdoa_solve_xy(origins, rstd_rng, z, w=w, init=p, iters=iters)
        return p
    if mode == "genie":
        if los_flags is None:
            return np.array([np.nan, np.nan])
        los_idx = np.where(np.asarray(los_flags, bool))[0]      # LOS anchors (Sionna oracle)
        if len(los_idx) < 3:                                    # 2D TDOA needs >=3 clean anchors
            return np.array([np.nan, np.nan])
        # re-reference RSTD to the first LOS anchor: RSTD_ref0 known, RSTD_a-RSTD_b removes ref0
        absr = np.concatenate([[0.0], rstd_rng])               # pseudo abs range rel. anchor 0
        o = origins[los_idx]
        r = (absr[los_idx] - absr[los_idx[0]])[1:]             # RSTD rel. to first LOS anchor
        return tdoa_solve_xy(o, r, z, iters=iters)
    if mode == "tri":
        idx = np.arange(1, n)                           # anchor indices kept (excl. ref 0)
        rr = rstd_rng.copy()
        while True:
            o = np.vstack([origins[0], origins[idx]])
            p = tdoa_solve_xy(o, rr, z, iters=iters)
            d3 = np.sqrt(((p - o[:, :2]) ** 2).sum(1) + (z - o[:, 2]) ** 2)
            res = np.abs((d3[1:] - d3[0]) - rr)
            thr = max(5.0, 3.0 * np.median(res))        # robust residual gate (>=5 m)
            if len(idx) <= 2 or res.max() <= thr:
                return p
            drop = res.argmax()
            idx = np.delete(idx, drop); rr = np.delete(rr, drop)
    return np.array([np.nan, np.nan])


def beam_quantize(dirs, bores, n_az=16, n_el=4, sector_deg=120.0, el_range=22.0):
    """Snap unit world dirs (n,3) to a coarse DFT-style beam codebook about the gNB boresight.

    DL-AoD is limited by the gNB beam-sweep granularity (one strongest beam reported), unlike
    the fine-grid UL-AoA spectrum: az to `n_az` beams across the sector, el to `n_el` beams.
    """
    az0 = np.degrees(np.arctan2(bores[1], bores[0]))
    az_grid = az0 + np.linspace(-sector_deg / 2, sector_deg / 2, n_az)
    el_grid = np.linspace(-el_range, el_range, n_el)
    az = np.degrees(np.arctan2(dirs[:, 1], dirs[:, 0]))
    el = np.degrees(np.arcsin(np.clip(dirs[:, 2], -1, 1)))
    daz = (az[:, None] - az_grid[None, :] + 180) % 360 - 180
    az_q = np.deg2rad(az_grid[np.abs(daz).argmin(1)])
    el_q = np.deg2rad(el_grid[np.abs(el[:, None] - el_grid[None, :]).argmin(1)])
    return np.stack([np.cos(el_q) * np.cos(az_q),
                     np.cos(el_q) * np.sin(az_q), np.sin(el_q)], axis=1)


# --------------------------------------------------------------------------- #
# main estimator
# --------------------------------------------------------------------------- #
_TDOA_MODES = {"all": ["raw", "rwls", "genie", "tri"], "rwls": ["raw", "rwls"]}


def _estimate_arm(n_use, est_dir, est_beam, gpos, mask, los, toa_tdoa, toa_rtt,
                  bw, toa_bw_quant, toa_sigma_m, ue_height, rng, tdoa_modes):
    """All classical position estimates for `n_use` anchors. Returns {method: (M,2)}.

    AoA-family (UL-AoA, DL-AoD) is timing-independent. ToA-family uses two perturbed-delay
    views: `toa_rtt` (sync-invariant: Multi-RTT, E-CID range) and `toa_tdoa` (sync-sensitive:
    abs-ToA trilat, DL/UL-TDOA RSTD). anchor[0] (= gNB0, always reached) is the TDOA reference.
    """
    M = est_dir.shape[0]
    keys = ["aoa", "dl_aod", "aoa_toa", "multirtt", "toa"]
    keys += [f"dltdoa_{m}" for m in tdoa_modes] + ["ultdoa"]
    P = {k: np.full((M, 2), np.nan) for k in keys}
    have_toa = toa_tdoa is not None
    binm = C / bw
    for i in range(M):
        anchors = [g for g in range(n_use) if mask[i, g]]
        if not anchors:
            continue
        dirs = est_dir[i, anchors]
        bdirs = est_beam[i, anchors]
        origs = gpos[anchors]
        if len(anchors) == 1:
            P["aoa"][i] = ray_plane_xy(origs[0], dirs[0], ue_height)
            P["dl_aod"][i] = ray_plane_xy(origs[0], bdirs[0], ue_height)
        else:
            P["aoa"][i] = ray_ls_intersect(origs, dirs)[:2]
            P["dl_aod"][i] = ray_ls_intersect(origs, bdirs)[:2]
        if not have_toa:
            continue

        def _ranges(src):
            r = C * src[i, anchors]
            if toa_bw_quant:
                r = np.round(r / binm) * binm
            return np.maximum(r + rng.normal(0, toa_sigma_m, len(anchors)), 1.0)
        r_rtt = _ranges(toa_rtt)            # sync-invariant ranges (Multi-RTT / E-CID)
        r_abs = _ranges(toa_tdoa)           # sync-sensitive absolute ToA
        los_a = los[i, anchors]
        ud = dirs / np.linalg.norm(dirs, axis=1, keepdims=True)
        P["aoa_toa"][i] = (origs + r_rtt[:, None] * ud)[:, :2].mean(0)   # E-CID @1 anchor
        if len(anchors) >= 2:
            P["multirtt"][i] = range_solve_xy(origs, r_rtt, ue_height)
            P["toa"][i] = _toa_trilaterate(origs, r_abs, ue_height)[:2]
        if len(anchors) >= 3:
            rstd = r_abs[1:] - r_abs[0]
            for m in tdoa_modes:
                P[f"dltdoa_{m}"][i] = tdoa_mitigated_xy(origs, rstd, ue_height, m, los_a)
            P["ultdoa"][i] = P["dltdoa_raw"][i]     # identical RSTD geometry on reciprocal data
    return P


def run(data_dir, seed=42, max_gnb=3, az_step=1.5, el_step=1.0, el_range=22.0,
        toa_bw_quant=True, toa_sigma_m=1.5, ue_height=1.5, rng_seed=0,
        t50_ns=50.0, nlos_mitig="all"):
    H, xy, los, indoor, meta, toa = load_with_toa(data_dir)
    if H.ndim != 4:
        raise ValueError(f"need multi-gNB H (M,G,Na,Nt); got {H.shape}")
    if los.ndim == 1:
        los = np.repeat(los[:, None], H.shape[1], axis=1)
    M, G_avail = H.shape[0], H.shape[1]
    G = min(max_gnb, G_avail)
    n_rows, n_cols = int(meta["n_tx_rows"]), int(meta["n_tx_cols"])
    lam = C / float(meta["fc"])
    bw = float(meta["bandwidth"])
    specs = meta["gnbs"][:G]
    gpos = np.array([s["pos"] for s in specs], np.float64)
    bores = np.array([gnb_boresight(s) for s in specs])
    # DeepMIMO UPA element ordering differs from Sionna's (verified on LOS geometry).
    manifold_conv = "deepmimo" if meta.get("source") == "deepmimo" else "sionna"

    # reach mask (== build_multignb_feeds: raw Frobenius > 1e-3*median-over-reached)
    fro = np.linalg.norm(H[:, :G].reshape(M, G, -1), axis=2)
    mask = np.zeros((M, G), bool)
    for g in range(G):
        reached = fro[:, g] > 0
        med = np.median(fro[reached, g]) if reached.any() else 0.0
        mask[:, g] = fro[:, g] >= (1e-3 * med if med > 0 else 0.0)

    keep = mask[:, 0]                                   # "primary": reach gNB0 (== DL A/B)
    H, xy, los, indoor, mask, fro = (H[keep], xy[keep], los[keep],
                                     indoor[keep], mask[keep], fro[keep])
    toa = toa[keep] if toa is not None else None
    M = H.shape[0]
    print(f"[classical] kept {M} UEs reaching gNB0 | G={G} | lam={lam*100:.2f}cm "
          f"BW={bw/1e6:.0f}MHz (range bin {C/bw:.1f} m) | toa={'yes' if toa is not None else 'no'}")

    # geographic split -> identical test set the DL A/B used
    tr, va, te = _split_indices_geo(xy, (0.8, 0.1, 0.1), seed, 25.0, 5.0)
    ue_xyz = np.concatenate([xy, np.full((M, 1), ue_height)], axis=1)

    grid = dir_grid(np.arange(0, 360, az_step), np.arange(-el_range, el_range + 1e-6, el_step))

    # ---- resolve the only remaining freedom (global phase sign) on pooled LOS ----
    # geometry is now EXACT (Sionna element positions + orientation); just pick the sign
    # of the CFR->steering phase, a binary data convention (one choice ~0deg, other ~180).
    cal_dir, cal_X = [], []
    for g in range(G):
        lg = np.where(mask[:, g] & los[:, g])[0][:200]
        if len(lg):
            cal_X.append((g, lg, snapshot(H[lg, g])))
    def pooled_err(sign):
        errs = []
        for g, lg, Xc in cal_X:
            ep = upa_elem_positions(bores[g], n_rows, n_cols, lam, convention=manifold_conv)
            dd = aoa_directions(Xc, ep, lam, sign, grid, bores[g])
            td = ue_xyz[lg] - gpos[g]; td /= np.linalg.norm(td, axis=1, keepdims=True)
            errs.append(np.degrees(np.arccos(np.clip((dd * td).sum(1), -1, 1))))
        return np.concatenate(errs)
    sign = 1.0 if np.median(pooled_err(1.0)) <= np.median(pooled_err(-1.0)) else -1.0
    print(f"[classical] exact Sionna manifold | phase sign {sign:+.0f} | "
          f"pooled LOS median ang err {np.median(pooled_err(sign)):.1f} deg")

    # ---- estimate AoA per gNB with the exact manifold ----
    est_dir = np.full((M, G, 3), np.nan)
    az_errs, el_errs = [], []                            # LOS measurement errors (rad) for CRLB
    for g in range(G):
        reached = np.where(mask[:, g])[0]
        ep = upa_elem_positions(bores[g], n_rows, n_cols, lam, convention=manifold_conv)
        dd = aoa_directions(snapshot(H[reached, g]), ep, lam, sign, grid, bores[g])
        est_dir[reached, g] = dd
        los_g = reached[los[reached, g]]
        if len(los_g):
            td = ue_xyz[los_g] - gpos[g]; td /= np.linalg.norm(td, axis=1, keepdims=True)
            e = np.degrees(np.arccos(np.clip((est_dir[los_g, g] * td).sum(1), -1, 1)))
            print(f"  gNB{g}: LOS median ang err {np.median(e):.1f} deg ({len(los_g)} LOS UEs)")
            de = est_dir[los_g, g]
            az_errs.append(np.arctan2(np.sin(np.arctan2(de[:, 1], de[:, 0]) -
                                             np.arctan2(td[:, 1], td[:, 0])),
                                      np.cos(np.arctan2(de[:, 1], de[:, 0]) -
                                             np.arctan2(td[:, 1], td[:, 0]))))
            el_errs.append(np.arcsin(np.clip(de[:, 2], -1, 1)) -
                           np.arcsin(np.clip(td[:, 2], -1, 1)))

    # ---- DL-AoD beam-codebook view of the same bearings (gNB beam-sweep granularity) ----
    est_beam = np.full((M, G, 3), np.nan)
    for g in range(G):
        reached = np.where(mask[:, g])[0]
        if len(reached):
            est_beam[reached, g] = beam_quantize(est_dir[reached, g], bores[g], el_range=el_range)

    # ---- noise levels for the CRLB, grounded in the measured sensor ----
    # robust (MAD) scale: the CRLB models the LOCAL Gaussian measurement noise; a handful of
    # gross sidelobe/ambiguity AoA outliers (non-Gaussian) would otherwise inflate plain std
    # and make the "bound" loosely beatable (eff>1, impossible for a true CRLB).
    def robust_sigma(x):
        return float(1.4826 * np.median(np.abs(x - np.median(x))))
    az_e = np.concatenate(az_errs) if az_errs else np.array([np.deg2rad(0.7)])
    el_e = np.concatenate(el_errs) if el_errs else np.array([np.deg2rad(0.7)])
    sigma_az = robust_sigma(az_e); sigma_el = robust_sigma(el_e)
    bin_m = C / bw
    sigma_d = float(np.hypot(bin_m / np.sqrt(12.0), toa_sigma_m))   # quant (uniform) + timing
    print(f"[classical] CRLB sensor noise: sigma_az {np.rad2deg(sigma_az):.2f} deg, "
          f"sigma_el {np.rad2deg(sigma_el):.2f} deg, sigma_range {sigma_d:.2f} m")
    crlb_results = {}

    # ---- positions per (timing condition x arm) ----
    # timing sweep: perfect (T1=0) vs 38.855 truncated-Gaussian T1=50 ns (network-sync + Rx/Tx).
    # Multi-RTT / E-CID ranges come from the SYNC-INVARIANT delay view (round-trip cancels the
    # per-gNB clock bias); abs-ToA and DL/UL-TDOA from the sync-sensitive view.
    tdoa_modes = _TDOA_MODES.get(nlos_mitig, _TDOA_MODES["all"])
    lo = np.asarray(meta["xy_min"], float); hi = np.asarray(meta["xy_max"], float)
    timings = [("perfect", 0.0)] + ([("t50", t50_ns * 1e-9)] if toa is not None else [])
    results = {}
    for tname, T1 in timings:
        rng = np.random.default_rng(rng_seed)
        if toa is not None:
            toa_tdoa = apply_timing(toa, T1, T1, rng, sync_invariant=False)
            toa_rtt = apply_timing(toa, T1, T1, rng, sync_invariant=True)
        else:
            toa_tdoa = toa_rtt = None
        results[tname] = {}
        for n_use in range(1, G + 1):
            P = _estimate_arm(n_use, est_dir, est_beam, gpos, mask, los, toa_tdoa, toa_rtt,
                              bw, toa_bw_quant, toa_sigma_m, ue_height, rng, tdoa_modes)
            for p in P.values():                       # bound to the service region
                np.clip(p, lo, hi, out=p)
            results[tname][f"{n_use}gNB"] = _metric_block(P, xy, te, los[:, 0])

    # ---- CRLB once (perfect-LOS unbiased bound; timing folded into sigma_range) ----
    for n_use in range(1, G + 1):
        crlb_results[f"{n_use}gNB"] = crlb_block(
            ue_xyz, gpos, mask, los, te, n_use, sigma_az, sigma_el, sigma_d, toa is not None)
    return _summarize(results, crlb_results, data_dir, seed, G, toa is not None, meta,
                      dict(sigma_az_deg=np.rad2deg(sigma_az), sigma_el_deg=np.rad2deg(sigma_el),
                           sigma_range_m=sigma_d), tdoa_modes)


def _toa_trilaterate(origins, ranges, z):
    """Linear-LS trilateration on a horizontal slice z=const. origins (G,3), ranges (G,).

    NOTE: in this scene the 3 gNBs are EXACTLY COLLINEAR (gNB1/gNB2 are opposite-side
    mirrors of gNB0, chosen as an AoA triangulation baseline), so range-only
    multilateration is rank-deficient/degenerate here even with perfect LOS ranges --
    AoA bearings are required to resolve position. ToA-only is reported only to expose
    this GDOP point; AoA+ToA fusion (range along each bearing) is the usable method.
    """
    o = origins.copy()
    rz = ranges ** 2 - (z - o[:, 2]) ** 2
    rz = np.clip(rz, 1.0, None)                          # horizontal range^2
    r = np.sqrt(rz)
    P = o[:, :2]
    if len(P) < 2:
        # single anchor: no trilateration -> place at range along -? fall back to NaN
        return np.array([np.nan, np.nan, z])
    A = 2 * (P[1:] - P[0])
    b = (r[0] ** 2 - r[1:] ** 2) + (P[1:] ** 2).sum(1) - (P[0] ** 2).sum()
    sol, *_ = np.linalg.lstsq(A, b, rcond=None)
    return np.array([sol[0], sol[1], z])


def crlb_block(ue_xyz, gpos, mask, los, te, n_use, sigma_az, sigma_el, sigma_d, have_toa):
    """Per-UE position CRLB (RMS lower bound, m) for unbiased AoA/ToA estimators.

    The Fisher information mirrors the estimator's information sources, accumulated over
    anchors that are BOTH reached and LOS (the CRLB assumes UNBIASED measurements; in NLOS
    the first path is a reflection -> biased bearing/range, so the standard CRLB does not
    bound the error -- that mismatch is precisely why classical breaks and learning the full
    multipath map is needed; cf. the generalized-CRLB-with-NLOS-bias literature).

    Per anchor at horizontal bearing phi, horizontal range d, height drop dz (3D range r):
      azimuth:  J = (1/d)[-sin phi, cos phi]                 (variance sigma_az^2)
      elevation:J = (-dz/r^2)[cos phi, sin phi]              (variance sigma_el^2)  -> range cue
      ToA range:J = (d/r)[cos phi, sin phi]                   (variance sigma_d^2; 3D-range grad
                                                               projected to horizontal, |grad r|=d/r)
    bound = sqrt(trace(inv(FIM))). Methods: aoa = az+el (single-anchor observable, matches the
    ray/height-plane estimator); aoa_toa = az + ToA-range; toa = range-only (>=2 anchors, GDOP).
    """
    methods = ["aoa"] + (["aoa_toa", "toa"] if have_toa else [])
    out = {}
    for method in methods:
        bnd, degen = [], 0
        for i in te:
            FIM = np.zeros((2, 2)); n_anch = 0
            for g in range(n_use):
                if not (mask[i, g] and los[i, g]):
                    continue
                dx, dy = ue_xyz[i, 0] - gpos[g, 0], ue_xyz[i, 1] - gpos[g, 1]
                d = np.hypot(dx, dy)
                if d < 1.0:
                    continue
                phi = np.arctan2(dy, dx); cp, sp = np.cos(phi), np.sin(phi)
                dz = ue_xyz[i, 2] - gpos[g, 2]; r2 = d * d + dz * dz
                if method in ("aoa", "aoa_toa"):
                    Jaz = np.array([-sp / d, cp / d]); FIM += np.outer(Jaz, Jaz) / sigma_az ** 2
                if method == "aoa":
                    Jel = (-dz / r2) * np.array([cp, sp]); FIM += np.outer(Jel, Jel) / sigma_el ** 2
                if method in ("aoa_toa", "toa"):
                    dr = d / np.sqrt(r2)        # d/r: 3D-range gradient projected to horizontal
                    Jd = dr * np.array([cp, sp]); FIM += np.outer(Jd, Jd) / sigma_d ** 2
                n_anch += 1
            if n_anch == 0:
                continue
            if np.linalg.det(FIM) < 1e-9:           # unobservable geometry (e.g. 1 range, GDOP)
                degen += 1; continue
            bnd.append(float(np.sqrt(np.trace(np.linalg.inv(FIM)))))
        if bnd or degen:
            b = np.array(bnd)
            out[method] = dict(n=len(b), degenerate=int(degen),
                               mae=float(b.mean()) if len(b) else None,
                               p50=float(np.median(b)) if len(b) else None,
                               p90=float(np.percentile(b, 90)) if len(b) else None)
    return out


def _metric_block(method_pos, xy, te, los0):
    """Per-method x {all,los,nlos} horizontal-error CDF (38.843 §6.4.1: p50/67/80/90 + mae)."""
    def err(pos, idx):
        e = np.linalg.norm(pos[idx] - xy[idx], axis=1)
        return e[np.isfinite(e)]
    out = {}
    losb = los0[te]
    for label, pos in method_pos.items():
        for sub, idx in (("all", te), ("los", te[losb]), ("nlos", te[~losb])):
            e = err(pos, idx)
            if len(e) == 0:
                continue
            out[f"{label}_{sub}"] = dict(
                mae=float(e.mean()), p50=float(np.median(e)),
                p67=float(np.percentile(e, 67)), p80=float(np.percentile(e, 80)),
                p90=float(np.percentile(e, 90)), n=int(len(e)))
    return out


_MNAMES = {"aoa": "UL-AoA", "dl_aod": "DL-AoD", "aoa_toa": "AoA+ToA/E-CID",
           "multirtt": "Multi-RTT", "toa": "ToA-trilat", "dltdoa_raw": "DL-TDOA(raw)",
           "dltdoa_rwls": "DL-TDOA(rwls)", "dltdoa_genie": "DL-TDOA(genie)",
           "dltdoa_tri": "DL-TDOA(tri)", "ultdoa": "UL-TDOA"}


def _summarize(results, crlb_results, data_dir, seed, G, have_toa, meta, crlb_noise, tdoa_modes):
    summary = dict(data_dir=data_dir, seed=seed, max_gnb=G, have_toa=have_toa,
                   bandwidth=meta["bandwidth"], fc=meta["fc"], timings=results,
                   crlb=crlb_results, crlb_noise=crlb_noise,
                   methods=list(_MNAMES.keys()))
    methods = ["aoa", "dl_aod"]
    if have_toa:
        methods += ["aoa_toa", "multirtt", "toa"]
        methods += [f"dltdoa_{m}" for m in tdoa_modes] + ["ultdoa"]
    print("\n=== Classical localization baseline (geo test split; CDF p50/67/80/90) ===")
    for tname, arms in results.items():
        print(f"\n########## timing: {tname} ##########")
        for arm, r in arms.items():
            print(f"\n[{arm}]")
            for meth in methods:
                row = r.get(f"{meth}_all")
                if not row:
                    continue
                los_r, nl_r = r.get(f"{meth}_los"), r.get(f"{meth}_nlos")
                extra = ""
                if los_r:
                    extra += f" | LOS p50 {los_r['p50']:.1f}/p90 {los_r['p90']:.1f}"
                if nl_r:
                    extra += f" | NLOS p50 {nl_r['p50']:.1f}/p90 {nl_r['p90']:.1f}"
                print(f"  {_MNAMES[meth]:<15} p50 {row['p50']:6.1f}  p67 {row['p67']:6.1f}  "
                      f"p80 {row['p80']:6.1f}  p90 {row['p90']:6.1f}  (n={row['n']}){extra}")

    # ---- CRLB floor (LOS, unbiased) vs achieved LOS error -> efficiency / GDOP ----
    cn = crlb_noise
    print(f"\n=== CRLB floor on LOS links (unbiased bound) "
          f"[sigma_az {cn['sigma_az_deg']:.2f}d, sigma_el {cn['sigma_el_deg']:.2f}d, "
          f"sigma_range {cn['sigma_range_m']:.2f}m] ===")
    print("  CRLB p50 = median over UEs of sqrt(trace(inv FIM)) (an RMS-scale per-UE bound).")
    print("  'ratio' = achieved-LOS p50 / CRLB p50; CRLB is RMS-scale so an EFFICIENT estimator's")
    print("  median sits at ~0.83x RMS -> ratio ~0.8-1.3 = CRLB-EFFICIENT, >>1 = info left on table.")
    print("  (p50 not MAE: a non-Gaussian sidelobe/ambiguity tail corrupts the LOS mean, not the")
    print("   median.) NLOS violates unbiasedness -> CRLB does not bound it = the formal reason")
    print("  classical breaks in NLOS (motivates learning the full multipath map).")
    perfect = results.get("perfect", {})
    crlb_names = {"aoa": "UL-AoA", "aoa_toa": "AoA+ToA", "toa": "ToA-trilat"}
    for arm in crlb_results:
        print(f"\n[{arm}]")
        for meth in ("aoa", "aoa_toa", "toa"):
            cb = crlb_results[arm].get(meth)
            if not cb:
                continue
            ach = perfect.get(arm, {}).get(f"{meth}_los")
            deg = f"  degenerate {cb['degenerate']}" if cb["degenerate"] else ""
            if cb["p50"] is None:
                print(f"  {crlb_names[meth]:<11} CRLB n=0{deg} (geometry unobservable)")
                continue
            ratio = (f"  ratio {ach['p50']/cb['p50']:.2f}" if ach and ach['p50'] else "")
            achs = (f"  vs achieved-LOS p50 {ach['p50']:.1f}" if ach else "")
            print(f"  {crlb_names[meth]:<11} CRLB p50 {cb['p50']:5.2f}  p90 {cb['p90']:5.2f} m "
                  f"(n={cb['n']}){deg}{achs}{ratio}")
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="data/rt_munich_64ant_10000ue_3gnb_toa")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max_gnb", type=int, default=3)
    ap.add_argument("--out", default="results/multignb/10k/classical_baseline.json")
    ap.add_argument("--az_step", type=float, default=1.5)
    ap.add_argument("--el_step", type=float, default=1.0)
    ap.add_argument("--toa_sigma_m", type=float, default=1.5)
    ap.add_argument("--t50_ns", type=float, default=50.0, help="38.855 timing-error std (ns)")
    ap.add_argument("--nlos_mitig", choices=["all", "rwls"], default="all",
                    help="DL-TDOA NLOS mitigations to run ('rwls' = raw+rwls only, faster)")
    ap.add_argument("--smoke", action="store_true", help="coarse grid, quick sanity")
    args = ap.parse_args()
    if args.smoke:
        args.az_step, args.el_step = 3.0, 2.0
    summary = run(args.data_dir, seed=args.seed, max_gnb=args.max_gnb,
                  az_step=args.az_step, el_step=args.el_step, toa_sigma_m=args.toa_sigma_m,
                  t50_ns=args.t50_ns, nlos_mitig=args.nlos_mitig)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\n-> {args.out}")
