"""Lightweight top-down 'aerial' map of the gNB azimuth + illuminated wedge(s).

matplotlib-only (NO Sionna / GPU): reads a dataset's meta.json for the gNB
geometry and a sample of the REAL kept-UE [X,Y] from its shards, then draws each
gNB as a colored triangle with its boresight arrow and a translucent coverage
WEDGE (azimuth +/- span/2, radius r_min..r_max) in the same color. Works for
single-gNB (gnb_pos + gnb_azimuth_deg) and multi-gNB (meta['gnbs']) datasets.

Secondary gNBs are aimed via 'look_at'; their wedge is drawn around the
pos->look_at bearing with the same span/radii (illustrative illuminated sector —
UEs are actually sampled in gNB0's wedge and merely observed by the others).

Usage:
  python scene_wedge_map.py --data_dir data/rt_munich_64ant_100000ue
  python scene_wedge_map.py --data_dir data/rt_munich_64ant_10000ue_3gnb_tri_toa
"""
import os
import glob
import json
import argparse

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Wedge

GNB_COLORS = ["red", "darkorange", "purple", "magenta"]


def load_meta(data_dir):
    with open(os.path.join(data_dir, "meta.json")) as f:
        return json.load(f)


def sample_ue_xy(data_dir, n=3000, seed=0):
    """Grab up to ~n real kept-UE [x,y] from the shards (light; ignores H)."""
    shards = sorted(glob.glob(os.path.join(data_dir, "shard_*.npz")))
    xy = []
    for s in shards:
        xy.append(np.load(s)["xy"])
        if sum(len(a) for a in xy) >= n * 2:
            break
    xy = np.concatenate(xy, 0)
    rng = np.random.default_rng(seed)
    sel = rng.choice(len(xy), size=min(n, len(xy)), replace=False)
    return xy[sel]


def gnb_list_from_meta(m):
    """Normalize meta -> list of dicts {pos, boresight_deg, span, r_min, r_max}.

    Handles both the modern multi-gNB meta ('gnbs') and the legacy single-gNB
    meta (gnb_pos + gnb_azimuth_deg). Secondary gNBs' boresight is the bearing
    from their position to their 'look_at' target.
    """
    span = float(m.get("sector_span_deg", 120.0))
    r_min = float(m.get("sector_r_min", 30.0))
    r_max = float(m.get("sector_r_max", 300.0))
    out = []
    if m.get("gnbs"):
        for s in m["gnbs"]:
            p = np.asarray(s["pos"], float)
            if s.get("azimuth_deg") is not None:
                bore = float(s["azimuth_deg"])
            elif s.get("look_at") is not None:
                t = np.asarray(s["look_at"], float)
                bore = float(np.rad2deg(np.arctan2(t[1] - p[1], t[0] - p[0])))
            else:
                bore = 0.0
            out.append(dict(pos=p, bore=bore, span=span, r_min=r_min, r_max=r_max))
    else:
        p = np.asarray(m["gnb_pos"], float)
        out.append(dict(pos=p, bore=float(m["gnb_azimuth_deg"]),
                        span=span, r_min=r_min, r_max=r_max))
    return out


def building_raster(data_dir, grid=360):
    """Top-down building-occupancy raster (roof directly above each grid point) over
    the FULL scene bounds. Needs Sionna (build_scene + Mitsuba ray_intersect); returns
    (occ, extent) where occ is (grid,grid) bool and extent = [xlo,xhi,ylo,yhi]."""
    from scene_render import cfg_for                     # rebuild cfg from meta.json
    from sionna_rt_gen import build_scene, scene_xy_bounds, indoor_flags
    cfg = cfg_for(data_dir)
    scene, _, _ = build_scene(cfg)
    lo, hi = scene_xy_bounds(scene)
    xs = np.linspace(lo[0], hi[0], grid)
    ys = np.linspace(lo[1], hi[1], grid)
    gx, gy = np.meshgrid(xs, ys)
    pts = np.stack([gx.ravel(), gy.ravel()], 1).astype(np.float32)
    occ = indoor_flags(scene, pts, cfg.ue_height, zmax=300.0).reshape(grid, grid)
    return occ, [float(lo[0]), float(hi[0]), float(lo[1]), float(hi[1])]


def make_figure(data_dir, out_dir, n_ue=3000, buildings=False):
    m = load_meta(data_dir)
    gnbs = gnb_list_from_meta(m)
    xy = sample_ue_xy(data_dir, n_ue)
    xmin, ymin = m["xy_min"]
    xmax, ymax = m["xy_max"]

    fig, ax = plt.subplots(figsize=(9, 8))

    # Optional building footprint (grey) rendered underneath, in true world coords.
    if buildings:
        occ, extent = building_raster(data_dir)
        ax.imshow(occ, origin="lower", extent=extent, cmap="Greys", alpha=0.55,
                  aspect="equal", zorder=0)
        xmin, xmax = min(xmin, extent[0]), max(xmax, extent[1])
        ymin, ymax = min(ymin, extent[2]), max(ymax, extent[3])

    # Real kept-UE cloud (its outline reveals the illuminated, non-blocked region).
    ax.scatter(xy[:, 0], xy[:, 1], s=4, c="#3b7dd8", alpha=0.30,
               label=f"kept UEs (n={len(xy)})", zorder=2)

    for k, g in enumerate(gnbs):
        c = GNB_COLORS[k % len(GNB_COLORS)]
        p, bore, span = g["pos"], g["bore"], g["span"]
        # Coverage wedge (annulus sector r_min..r_max, azimuth bore +/- span/2).
        ax.add_patch(Wedge((p[0], p[1]), g["r_max"], bore - span / 2, bore + span / 2,
                           width=g["r_max"] - g["r_min"], facecolor=c, alpha=0.18,
                           edgecolor=c, lw=1.3, zorder=3,
                           label=f"gNB{k} wedge (az={bore:.0f}°, span={span:.0f}°)"))
        # Boresight arrow.
        a = np.deg2rad(bore)
        ax.annotate("", xytext=(p[0], p[1]),
                    xy=(p[0] + g["r_max"] * np.cos(a), p[1] + g["r_max"] * np.sin(a)),
                    arrowprops=dict(arrowstyle="-|>", color=c, lw=2.0), zorder=5)
        # gNB marker.
        ax.plot(p[0], p[1], marker="^", ms=15, mfc=c, mec="k", mew=1.4, zorder=6,
                label=f"gNB{k} @({p[0]:.0f},{p[1]:.0f},{p[2]:.0f}) m")

    # gNB-gNB baselines (triangulation geometry) for multi-gNB layouts.
    if len(gnbs) >= 2:
        for i in range(len(gnbs)):
            for j in range(i + 1, len(gnbs)):
                a, b = gnbs[i]["pos"], gnbs[j]["pos"]
                ax.plot([a[0], b[0]], [a[1], b[1]], "k--", lw=0.9, alpha=0.6, zorder=4)

    ax.set_xlabel("x (m)"); ax.set_ylabel("y (m)"); ax.set_aspect("equal")
    pad = 20.0
    ax.set_xlim(xmin - pad, xmax + pad); ax.set_ylim(ymin - pad, ymax + pad)
    scene = m.get("scene", "?"); ntx = m.get("n_tx", "?")
    bld = "grey=buildings, " if buildings else ""
    ax.set_title(f"gNB azimuth + illuminated wedge - {scene} "
                 f"({len(gnbs)} gNB x {ntx}-ant UPA)\n"
                 f"r in [{gnbs[0]['r_min']:.0f},{gnbs[0]['r_max']:.0f}] m, "
                 f"{bld}blue=real kept UEs, dashed=gNB baseline")
    ax.legend(loc="upper right", fontsize=7.5, framealpha=0.9)
    ax.grid(alpha=0.15)

    os.makedirs(out_dir, exist_ok=True)
    tag = os.path.basename(os.path.normpath(data_dir))
    sfx = "_buildings" if buildings else ""
    out = os.path.join(out_dir, f"wedge_map_{tag}{sfx}.png")
    fig.tight_layout(); fig.savefig(out, dpi=160); plt.close(fig)
    print(f"  -> {out}")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="data/rt_munich_64ant_100000ue")
    ap.add_argument("--out_dir", default="results/figures")
    ap.add_argument("--n_ue", type=int, default=3000)
    ap.add_argument("--buildings", action="store_true",
                    help="overlay the scene building footprint (needs Sionna/venv)")
    args = ap.parse_args()
    make_figure(args.data_dir, args.out_dir, args.n_ue, args.buildings)


if __name__ == "__main__":
    main()
