"""Sionna RT 3D renders of the Munich scene: aerial view, ray paths, coverage map.

Figures (Mitsuba renders via scene.render_to_file):
  1. scene_aerial   -- 3D oblique view: buildings + elevated gNB + UE cloud.
  2. ray_paths      -- propagation paths gNB -> a few NLOS UEs (multipath, no LOS).
  3. coverage_map   -- RadioMapSolver path-gain heatmap (building shadowing / NLOS).

Reuses build_scene() so the gNB placement/sectorization matches the dataset.
Needs the venv (Sionna RT, GPU/OptiX). Usage:
  python scene_render.py --data_dir data/rt_munich_64ant_100000ue
"""
import os
import glob
import json
import argparse

import numpy as np
import mitsuba as mi

from sionna.rt import Camera, Receiver, RadioMapSolver
from sionna_rt_gen import (RTSceneConfig, build_scene, sample_positions,
                           scene_xy_bounds, indoor_flags)


def load_ue_xy(data_dir, n, seed=0):
    """Grab ~n UE [x,y] from the first few shards (light; avoids loading all H)."""
    shards = sorted(glob.glob(os.path.join(data_dir, "shard_*.npz")))
    xy = []
    for s in shards:
        xy.append(np.load(s)["xy"])
        if sum(len(a) for a in xy) >= n * 3:
            break
    xy = np.concatenate(xy, 0)
    rng = np.random.default_rng(seed)
    sel = rng.choice(len(xy), size=min(n, len(xy)), replace=False)
    return xy[sel]


def scene_center(scene):
    b = scene.mi_scene.bbox()
    return np.array([(b.min.x + b.max.x) / 2, (b.min.y + b.max.y) / 2, 0.0])


def aerial_camera(scene):
    c = scene_center(scene)
    span = max(scene.mi_scene.bbox().max.x - scene.mi_scene.bbox().min.x,
               scene.mi_scene.bbox().max.y - scene.mi_scene.bbox().min.y)
    pos = mi.Point3f(float(c[0]), float(c[1] - 0.9 * span), float(0.8 * span))
    return Camera(position=pos, look_at=mi.Point3f(float(c[0]), float(c[1]), 0.0))


def topdown_camera(scene):
    c = scene_center(scene)
    span = scene.mi_scene.bbox().max.y - scene.mi_scene.bbox().min.y
    pos = mi.Point3f(float(c[0]), float(c[1] + 1.0), float(1.4 * span))
    return Camera(position=pos, look_at=mi.Point3f(float(c[0]), float(c[1]), 0.0))


def cfg_for(data_dir):
    """Rebuild the dataset's RTSceneConfig from its meta.json so the render matches
    whatever scene/gNB it was generated with (Munich, canyon, ...). Falls back to the
    Munich default if no meta is present. UE count is irrelevant for rendering."""
    meta_path = os.path.join(data_dir, "meta.json")
    if not os.path.exists(meta_path):
        return RTSceneConfig(scene_name="munich", n_ue_total=1, batch_size=1)
    with open(meta_path) as f:
        m = json.load(f)
    base = RTSceneConfig()  # defaults for any field not recorded in older meta files
    g = lambda k, d: m.get(k, d)
    return RTSceneConfig(
        scene_name=g("scene", base.scene_name), fc=g("fc", base.fc),
        bandwidth=g("bandwidth", base.bandwidth), n_sub=g("n_sub", base.n_sub),
        n_taps=g("n_taps", base.n_taps),
        n_tx_rows=g("n_tx_rows", base.n_tx_rows), n_tx_cols=g("n_tx_cols", base.n_tx_cols),
        n_rx=g("n_rx", base.n_rx),
        gnb_pos=tuple(g("gnb_pos", base.gnb_pos)),
        gnb_azimuth_deg=g("gnb_azimuth_deg", base.gnb_azimuth_deg),
        gnb_downtilt_deg=g("gnb_downtilt_deg", base.gnb_downtilt_deg),
        sector_span_deg=g("sector_span_deg", base.sector_span_deg),
        sector_r_min=g("sector_r_min", base.sector_r_min),
        sector_r_max=g("sector_r_max", base.sector_r_max),
        sampling=g("sampling", base.sampling),
        corridor_x=tuple(g("corridor_x", base.corridor_x)),
        corridor_y=tuple(g("corridor_y", base.corridor_y)),
        ue_height=g("ue_height", base.ue_height),
        enable_scattering=g("enable_scattering", base.enable_scattering),
        scattering_coefficient=g("scattering_coefficient", base.scattering_coefficient),
        max_depth=g("max_depth", base.max_depth),
        synthetic_array=g("synthetic_array", base.synthetic_array),
        diffuse_reflection=g("diffuse_reflection", base.diffuse_reflection),
        refraction=g("refraction", base.refraction),
        n_ue_total=1, batch_size=1,
    )


def preview_scene(cfg, out_dir, n_ue=200, show_candidates=True, tag=None):
    """Quick 'general view' of the LOADED scene for the data-gen phase.

    Renders an aerial + top-down view of the bare scene with the gNB and (optionally)
    a sample of CANDIDATE UE positions from cfg's sampling region — before any heavy
    ray tracing. Unlike fig_aerial/scene_maps, this needs no generated dataset, so it
    can be called at the very start of a generation run to eyeball gNB placement, the
    sector/corridor, and scene extent. Returns the built scene.
    """
    os.makedirs(out_dir, exist_ok=True)
    scene, _, _ = build_scene(cfg)
    if show_candidates:
        xy = sample_positions(cfg, scene, n_ue, np.random.default_rng(cfg.seed))
        for i, (x, y) in enumerate(xy):
            scene.add(Receiver(f"cand{i}", position=[float(x), float(y), cfg.ue_height]))
    sfx = f"_{tag}" if tag else ""
    scene.render_to_file(camera=aerial_camera(scene),
                         filename=os.path.join(out_dir, f"scene_preview_aerial{sfx}.png"),
                         num_samples=128, resolution=(1000, 750), show_devices=True)
    print(f"  -> scene_preview_aerial{sfx}.png")
    scene.render_to_file(camera=topdown_camera(scene),
                         filename=os.path.join(out_dir, f"scene_preview_topdown{sfx}.png"),
                         num_samples=128, resolution=(950, 800), show_devices=True)
    print(f"  -> scene_preview_topdown{sfx}.png")
    return scene


def fig_aerial(data_dir, out_dir, n_ue=250):
    cfg = cfg_for(data_dir)
    scene, _, _ = build_scene(cfg)
    for i, (x, y) in enumerate(load_ue_xy(data_dir, n_ue)):
        scene.add(Receiver(f"ue{i}", position=[float(x), float(y), cfg.ue_height]))
    scene.render_to_file(camera=aerial_camera(scene),
                         filename=os.path.join(out_dir, "scene_aerial.png"),
                         num_samples=256, resolution=(1100, 800), show_devices=True)
    print("  -> scene_aerial.png")
    scene.render_to_file(camera=topdown_camera(scene),
                         filename=os.path.join(out_dir, "scene_topdown.png"),
                         num_samples=256, resolution=(1000, 850), show_devices=True)
    print("  -> scene_topdown.png")


def region_camera(pts):
    """Oblique camera framing a set of points (gNB + UEs)."""
    pts = np.asarray(pts)
    c = pts.mean(0)
    span = max(np.ptp(pts[:, 0]), np.ptp(pts[:, 1]), 60.0)
    pos = mi.Point3f(float(c[0] + 0.5 * span), float(c[1] - 1.1 * span), float(0.9 * span))
    return Camera(position=pos, look_at=mi.Point3f(float(c[0]), float(c[1]), 5.0))


def canyon_axis_camera(scene, gnb_xy):
    """Look DOWN the street axis (+x) from behind/above the gNB, so paths travel away
    from the viewer between the two building walls -- rays stay distinguishable instead
    of being occluded by the tall facades (as a side-on view does)."""
    b = scene.mi_scene.bbox()
    pos = mi.Point3f(float(gnb_xy[0] - 45.0), float(gnb_xy[1]), 32.0)  # behind + above gNB
    return Camera(position=pos, look_at=mi.Point3f(float(b.max.x * 0.45), float(gnb_xy[1]), 3.0))


def fig_ray_paths(data_dir, out_dir, n_ue=2, seed=7, max_depth=2):
    cfg = cfg_for(data_dir)
    scene, solver, _ = build_scene(cfg)
    gnb = np.asarray(cfg.gnb_pos)[:2]
    # several moderate-distance UEs (50-130 m) -> paths non-empty + compact framing
    xy = load_ue_xy(data_dir, 1500, seed=seed)
    dist = np.linalg.norm(xy - gnb, axis=1)
    cand = xy[(dist > 50) & (dist < 130)]
    rng = np.random.default_rng(seed)
    ues = cand[rng.choice(len(cand), size=min(n_ue, len(cand)), replace=False)]
    for i, (x, y) in enumerate(ues):
        scene.add(Receiver(f"ue{i}", position=[float(x), float(y), cfg.ue_height]))
    # Low depth + specular-only for the FIGURE (not the dataset): each line maps to one
    # mechanism (direct / wall / ground), so rays stay distinguishable instead of a thicket.
    depth = min(max_depth, cfg.max_depth)
    paths = solver(scene, max_depth=depth, los=True,
                   specular_reflection=True, diffuse_reflection=False,
                   refraction=True, synthetic_array=True, seed=1)
    # NLOS scenes (Munich): the direct ray is blocked, so specular-only can yield zero
    # paths -> an empty Paths object crashes the renderer. Fall back to a diffuse trace
    # so real multipath shows; skip the figure if even that is empty.
    if _n_paths(paths) == 0:
        paths = solver(scene, max_depth=depth, los=True,
                       specular_reflection=True, diffuse_reflection=True,
                       refraction=True, synthetic_array=True, seed=1)
    if _n_paths(paths) == 0:
        print("  !! no ray paths for the chosen UEs; skipping ray_paths.png")
        return
    # Down-canyon view for corridor scenes; oblique region view otherwise (Munich).
    cam = canyon_axis_camera(scene, gnb) if cfg.sampling == "corridor" \
        else region_camera(np.vstack([gnb, ues]))
    scene.render_to_file(camera=cam,
                         filename=os.path.join(out_dir, "ray_paths.png"),
                         paths=paths, num_samples=384, resolution=(1100, 800),
                         show_devices=True)
    print(f"  -> ray_paths.png ({len(ues)} UEs, {dist[(dist>50)&(dist<130)].min():.0f}-"
          f"{dist[(dist>50)&(dist<130)].max():.0f} m, {_n_paths(paths)} paths)")


_C_LIGHT = 299_792_458.0


def _n_paths(p):
    return int(p.vertices.numpy().shape[-2])


def _ring_candidates(cfg, radii=(25, 35, 50, 70, 90), n_az=24):
    """Near-gNB candidate UE positions to search for a true LOS direct path.

    Rings around the gNB (open plaza/street near the base is where LOS is geometrically
    possible). For corridor scenes, points are spread along the street instead.
    """
    gnb = np.asarray(cfg.gnb_pos)[:2]
    if cfg.sampling == "corridor":
        xs = np.linspace(cfg.corridor_x[0], cfg.corridor_x[1], n_az)
        return np.stack([xs, np.zeros_like(xs)], 1).astype(np.float32)
    az = np.linspace(0, 2 * np.pi, n_az, endpoint=False)
    pts = [np.stack([gnb[0] + r * np.cos(az), gnb[1] + r * np.sin(az)], 1) for r in radii]
    return np.concatenate(pts, 0).astype(np.float32)


def _find_specular_los(scene, solver, cfg, cand, tol_s, target_dist=70.0):
    """Batch specular trace of candidate positions; return the index of the LOS candidate
    whose gNB distance is closest to target_dist (a true direct path = a specular path
    whose first delay ~= geometric range/c), or None if no LOS exists near the gNB."""
    names = []
    for i, (x, y) in enumerate(cand):
        scene.add(Receiver(f"cand{i}", position=[float(x), float(y), cfg.ue_height]))
        names.append(f"cand{i}")
    p = solver(scene, max_depth=2, los=True, specular_reflection=True,
               diffuse_reflection=False, refraction=cfg.refraction,
               synthetic_array=True, seed=1)
    _, tau = p.cir(normalize_delays=False, out_type="numpy")   # (num_rx, num_tx, max_paths)
    for n in names:
        scene.remove(n)
    gnb = np.asarray(cfg.gnb_pos, dtype=np.float64)
    ue3 = np.column_stack([cand[:, 0], cand[:, 1], np.full(len(cand), cfg.ue_height)])
    geo = np.linalg.norm(ue3 - gnb, axis=1) / _C_LIGHT
    best, best_score = None, np.inf
    for i in range(len(cand)):
        ti = np.asarray(tau[i]).ravel()
        ti = ti[np.isfinite(ti) & (ti > 0)]
        if ti.size and abs(ti.min() - geo[i]) < tol_s:
            score = abs(geo[i] * _C_LIGHT - target_dist)   # distance to target (m)
            if score < best_score:
                best, best_score = i, score
    return best


def _closest_dataset_los(data_dir, cfg):
    """Closest dataset LOS-flagged UE to the gNB (fallback), or None."""
    gnb = np.asarray(cfg.gnb_pos)[:2]
    best, best_d = None, np.inf
    for s in sorted(glob.glob(os.path.join(data_dir, "shard_*.npz"))):
        d = np.load(s)
        if d["los"].any():
            xy = d["xy"][d["los"]]
            j = int(np.argmin(np.linalg.norm(xy - gnb, axis=1)))
            dist = float(np.linalg.norm(xy[j] - gnb))
            if dist < best_d:
                best, best_d = np.asarray(xy[j], np.float32), dist
    return best


def closeup_camera(gnb3, ue3):
    """Oblique 3/4 camera viewing the gNB->UE link, framing both devices + nearby
    buildings. Pulls back ~2x the gNB-UE separation along the perpendicular (plus a
    slight along-axis offset for depth) and aims at the link's mid-height."""
    gnb3, ue3 = np.asarray(gnb3, float), np.asarray(ue3, float)
    mid = (gnb3 + ue3) / 2
    d = ue3[:2] - gnb3[:2]
    sep = max(float(np.linalg.norm(d)), 30.0)
    perp = np.array([-d[1], d[0]]) if np.linalg.norm(d) > 1e-6 else np.array([1.0, 0.0])
    perp = perp / np.linalg.norm(perp)
    along = d / np.linalg.norm(d) if np.linalg.norm(d) > 1e-6 else np.array([1.0, 0.0])
    pos = mi.Point3f(float(mid[0] + perp[0] * 2.0 * sep + along[0] * 0.4 * sep),
                     float(mid[1] + perp[1] * 2.0 * sep + along[1] * 0.4 * sep),
                     float(max(gnb3[2] + 12.0, 40.0)))
    return Camera(position=pos, look_at=mi.Point3f(float(mid[0]), float(mid[1]),
                                                   float((gnb3[2] + ue3[2]) / 2)))


def fig_los_closeup(data_dir, out_dir, depth=3, marker_radius=2.0, target_dist=70.0, seed=1):
    """Close-up of gNB + a single LOS UE with clear ray paths.

    Searches a ring of positions near the gNB for a UE with a TRUE specular direct path
    (open plaza/street), giving a clean LOS figure with the UE close to the gNB so both
    fit the frame. In a fully shadowed scene with no LOS near the base it falls back to
    the closest dataset LOS UE with a diffuse trace (real multipath). Device markers are
    shrunk via display_radius. Pair with preview_scene() for the no-paths overview.
    """
    cfg = cfg_for(data_dir)
    scene, solver, _ = build_scene(cfg)
    gnb = np.asarray(cfg.gnb_pos, dtype=np.float64)
    depth = min(depth, cfg.max_depth)
    tol_s = getattr(cfg, "los_tol_ns", 2.0) * 1e-9

    cand = _ring_candidates(cfg)
    idx = _find_specular_los(scene, solver, cfg, cand, tol_s, target_dist)
    if idx is not None:
        ue = cand[idx]
        diffuse, mode = False, "specular LOS"
    else:
        ue = _closest_dataset_los(data_dir, cfg)
        if ue is None:
            print("  !! no LOS UE found near gNB or in dataset; skipping los_ue_paths.png")
            return
        diffuse, mode = True, "diffuse multipath (no LOS near gNB)"

    scene.add(Receiver("ue_los", position=[float(ue[0]), float(ue[1]), cfg.ue_height]))
    paths = solver(scene, max_depth=depth, los=True, specular_reflection=True,
                   diffuse_reflection=diffuse, refraction=cfg.refraction,
                   synthetic_array=True, seed=seed)
    if _n_paths(paths) == 0:
        print("  !! chosen UE produced no paths; skipping los_ue_paths.png")
        return
    for dev in list(scene.transmitters.values()) + list(scene.receivers.values()):
        dev.display_radius = marker_radius            # smaller gNB/UE markers

    ue3 = np.array([ue[0], ue[1], cfg.ue_height], dtype=np.float64)
    scene.render_to_file(camera=closeup_camera(gnb, ue3),
                         filename=os.path.join(out_dir, "los_ue_paths.png"),
                         paths=paths, num_samples=384, resolution=(1100, 800), show_devices=True)
    print(f"  -> los_ue_paths.png ({mode}, {float(np.linalg.norm(ue3 - gnb)):.0f} m, "
          f"{_n_paths(paths)} paths, depth={depth}, marker_r={marker_radius} m)")


def sector_map(cfg, out_dir, grid=320, n_cand=300, tag=None):
    """Top-down 2D map of the gNB's illuminated sector over the scene.

    Shows a building-occupancy raster (cheap roof-above test, no ray tracing), the gNB,
    the oriented sector wedge + boresight, the FULL 360-deg ring (dashed) for comparison,
    and a sample of candidate UEs colored indoor/outdoor. Useful for deciding whether to
    widen the sector (e.g. to 360 deg) for a richer LOS/NLOS mix. Takes a cfg directly,
    so it can preview a hypothetical config before any dataset exists.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Wedge, Circle, Rectangle

    os.makedirs(out_dir, exist_ok=True)
    scene, _, _ = build_scene(cfg)
    lo, hi = scene_xy_bounds(scene)
    gnb = np.asarray(cfg.gnb_pos)[:2]

    # Building-occupancy raster: roof/geometry directly above each grid point.
    xs = np.linspace(lo[0], hi[0], grid)
    ys = np.linspace(lo[1], hi[1], grid)
    gx, gy = np.meshgrid(xs, ys)
    pts = np.stack([gx.ravel(), gy.ravel()], 1).astype(np.float32)
    occ = indoor_flags(scene, pts, cfg.ue_height, zmax=300.0).reshape(grid, grid)

    fig, ax = plt.subplots(figsize=(8.5, 7.5))
    ax.imshow(occ, origin="lower", extent=[lo[0], hi[0], lo[1], hi[1]],
              cmap="Greys", alpha=0.5, aspect="equal", zorder=0)

    if cfg.sampling == "corridor":
        cx, cy = cfg.corridor_x, cfg.corridor_y
        ax.add_patch(Rectangle((cx[0], cy[0]), cx[1] - cx[0], cy[1] - cy[0],
                               facecolor="gold", alpha=0.30, edgecolor="goldenrod",
                               lw=1.2, label="corridor", zorder=2))
    else:
        a0, span = cfg.gnb_azimuth_deg, cfg.sector_span_deg
        ax.add_patch(Wedge(gnb, cfg.sector_r_max, a0 - span / 2, a0 + span / 2,
                           width=cfg.sector_r_max - cfg.sector_r_min, facecolor="gold",
                           alpha=0.30, edgecolor="goldenrod", lw=1.2,
                           label=f"sector {span:.0f} deg", zorder=2))
        az = np.deg2rad(a0)
        ax.annotate("", xytext=tuple(gnb),
                    xy=(gnb[0] + cfg.sector_r_max * np.cos(az),
                        gnb[1] + cfg.sector_r_max * np.sin(az)),
                    arrowprops=dict(arrowstyle="->", color="red", lw=1.6), zorder=4)
        # Full 360-deg area-of-interest ring (r_min..r_max) for comparison.
        for r, a in ((cfg.sector_r_max, 0.7), (cfg.sector_r_min, 0.5)):
            ax.add_patch(Circle(gnb, r, fill=False, ec="red", ls="--", lw=0.8,
                                alpha=a, zorder=3))

    if n_cand > 0:
        xy = sample_positions(cfg, scene, n_cand, np.random.default_rng(cfg.seed))
        ind = indoor_flags(scene, xy, cfg.ue_height, cfg.roof_zmax)
        ax.scatter(xy[~ind, 0], xy[~ind, 1], s=6, c="#2c7fb8", alpha=0.8,
                   label=f"cand outdoor ({int((~ind).sum())})", zorder=5)
        ax.scatter(xy[ind, 0], xy[ind, 1], s=6, c="#d95f0e", alpha=0.8,
                   label=f"cand indoor ({int(ind.sum())})", zorder=5)

    ax.plot(*gnb, marker="^", ms=14, mfc="red", mec="k", mew=1.2, zorder=6, label="gNB")
    ax.set_xlabel("x (m)"); ax.set_ylabel("y (m)"); ax.set_aspect("equal")
    ax.set_xlim(lo[0], hi[0]); ax.set_ylim(lo[1], hi[1])
    sect = "corridor" if cfg.sampling == "corridor" \
        else f"az={cfg.gnb_azimuth_deg:.0f} deg span={cfg.sector_span_deg:.0f} deg " \
             f"r in [{cfg.sector_r_min:.0f},{cfg.sector_r_max:.0f}] m"
    ax.set_title(f"gNB illuminated sector - {cfg.scene_name}\n{sect}  "
                 f"(grey=buildings, dashed red=full 360 deg ring)")
    ax.legend(loc="upper right", fontsize=8)
    sfx = f"_{tag}" if tag else ""
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, f"sector_map{sfx}.png"), dpi=160)
    plt.close(fig)
    print(f"  -> sector_map{sfx}.png")


def fig_sector_map(data_dir, out_dir):
    """Sector map for an existing dataset's config (wrapper for the main loop)."""
    sector_map(cfg_for(data_dir), out_dir)


def multignb_map(cfg, out_dir, grid=320, n_cand=400, tag="2gnb"):
    """Top-down map of a MULTI-gNB layout: buildings + every gNB (labeled, with its
    boresight arrow + the gNB-gNB baseline) + the UE candidate cloud. For eyeballing
    cooperative-localization geometry (triangulation baseline, coverage) before a run.
    Takes a cfg directly (e.g. munich_2gnb_config())."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    os.makedirs(out_dir, exist_ok=True)
    from sionna_rt_gen import _gnb_target_from_spec
    scene, _, _ = build_scene(cfg)
    lo, hi = scene_xy_bounds(scene)

    xs = np.linspace(lo[0], hi[0], grid); ys = np.linspace(lo[1], hi[1], grid)
    gx, gy = np.meshgrid(xs, ys)
    pts = np.stack([gx.ravel(), gy.ravel()], 1).astype(np.float32)
    occ = indoor_flags(scene, pts, cfg.ue_height, zmax=300.0).reshape(grid, grid)

    fig, ax = plt.subplots(figsize=(8.5, 8.5))
    ax.imshow(occ, origin="lower", extent=[lo[0], hi[0], lo[1], hi[1]],
              cmap="Greys", alpha=0.5, aspect="equal", zorder=0)

    xy = sample_positions(cfg, scene, n_cand, np.random.default_rng(cfg.seed))
    ind = indoor_flags(scene, xy, cfg.ue_height, cfg.roof_zmax)
    ax.scatter(xy[~ind, 0], xy[~ind, 1], s=5, c="#2c7fb8", alpha=0.55,
               label=f"UE outdoor ({int((~ind).sum())})", zorder=3)
    ax.scatter(xy[ind, 0], xy[ind, 1], s=5, c="#74c476", alpha=0.55,
               label=f"UE indoor ({int(ind.sum())})", zorder=3)

    colors = ["red", "darkorange", "purple", "magenta"]
    gpos = [np.asarray(s["pos"], float) for s in cfg.gnb_specs]
    for k, s in enumerate(cfg.gnb_specs):
        p = gpos[k]; tgt = np.asarray(_gnb_target_from_spec(s), float)
        c = colors[k % len(colors)]
        ax.plot(p[0], p[1], marker="^", ms=16, mfc=c, mec="k", mew=1.4, zorder=6,
                label=f"gNB{k} ({p[0]:.0f},{p[1]:.0f},{p[2]:.0f})")
        ax.annotate("", xytext=(p[0], p[1]), xy=(tgt[0], tgt[1]),
                    arrowprops=dict(arrowstyle="->", color=c, lw=1.8), zorder=5)
    if len(gpos) >= 2:
        base = float(np.linalg.norm(gpos[0][:2] - gpos[1][:2]))
        ax.plot([gpos[0][0], gpos[1][0]], [gpos[0][1], gpos[1][1]], "k--", lw=1.0,
                alpha=0.7, zorder=4, label=f"baseline {base:.0f} m")

    ax.set_xlabel("x (m)"); ax.set_ylabel("y (m)"); ax.set_aspect("equal")
    ax.set_xlim(lo[0], hi[0]); ax.set_ylim(lo[1], hi[1])
    ax.set_title(f"multi-gNB layout - {cfg.scene_name} (n_gnb={cfg.n_gnb})\n"
                 f"grey=buildings, arrows=boresight, dashed=gNB baseline")
    ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, f"multignb_map_{tag}.png"), dpi=160)
    plt.close(fig)
    print(f"  -> multignb_map_{tag}.png")


def fig_coverage(data_dir, out_dir):
    cfg = cfg_for(data_dir)
    scene, _, _ = build_scene(cfg)
    rm = RadioMapSolver()(scene, cell_size=mi.Point2f(5.0, 5.0), max_depth=cfg.max_depth,
                          los=True, specular_reflection=True, diffuse_reflection=True,
                          refraction=True, samples_per_tx=2_000_000)
    scene.render_to_file(camera=topdown_camera(scene),
                         filename=os.path.join(out_dir, "coverage_map.png"),
                         radio_map=rm, rm_metric="path_gain", rm_db_scale=True,
                         num_samples=128, resolution=(1000, 850), show_devices=True)
    print("  -> coverage_map.png")


def fig_overview(data_dir, out_dir):
    """General view of the scene WITHOUT ray paths (bare scene + gNB), via preview_scene."""
    preview_scene(cfg_for(data_dir), out_dir, show_candidates=False, tag="overview")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="data/rt_munich_64ant_100000ue")
    ap.add_argument("--out_dir", default="results/figures")
    ap.add_argument("--skip", default="",
                    help="comma list: sector,overview,los,aerial,paths,coverage")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    skip = set(args.skip.split(","))

    for name, fn in [("sector", fig_sector_map), ("overview", fig_overview),
                     ("los", fig_los_closeup), ("aerial", fig_aerial),
                     ("paths", fig_ray_paths), ("coverage", fig_coverage)]:
        if name in skip:
            continue
        print(f"[{name}] rendering ...", flush=True)
        try:
            fn(args.data_dir, args.out_dir)
        except Exception as e:
            import traceback
            print(f"  !! {name} failed: {e}")
            traceback.print_exc()
    print(f"done -> {args.out_dir}/")


if __name__ == "__main__":
    main()
