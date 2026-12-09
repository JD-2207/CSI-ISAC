"""Terminales con y sin visión directa sobre el sector servido (figura meto_los_nlos_sector.pdf).

Cada terminal del conjunto, en rojo si tiene visión directa con la estación 0 y en azul si no, sobre
el raster de ocupación de edificios de la escena (gris), con el sector muestreado en negro y las
estaciones marcadas (0, 1, 2). Los recuentos de la leyenda salen del propio conjunto. El raster
lanza un rayo vertical desde cada punto de una malla, así que necesita Sionna y una GPU con OptiX.

Desde la raíz del repositorio:
  python figuras/cap4/los_nlos_sector.py --data_dir src/data/<conjunto> --salida figuras_salida
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src"))
from loading import lista_shards  # noqa: E402

LOS_C, NLOS_C = "#e11d48", "#2563eb"


def xy_y_vision_directa(data_dir):
    """Posiciones y visión directa con la estación 0 de todos los terminales del conjunto."""
    xy, los = [], []
    for s in lista_shards(data_dir):
        z = np.load(s)
        xy.append(z["xy"])
        los.append(z["los"])
    los = np.concatenate(los).astype(bool)
    if los.ndim == 2:                        # varias estaciones: la de la estación 0
        los = los[:, 0]
    return np.concatenate(xy).astype(float), los


def contorno_sector(gnb, az, span, rmin, rmax, n=90):
    """Coordenadas del contorno del sector anular centrado en el acimut `az` (grados)."""
    a = np.radians(np.linspace(az - span / 2, az + span / 2, n))
    outer = np.stack([gnb[0] + rmax * np.cos(a), gnb[1] + rmax * np.sin(a)], 1)
    inner = np.stack([gnb[0] + rmin * np.cos(a[::-1]), gnb[1] + rmin * np.sin(a[::-1])], 1)
    ring = np.vstack([outer, inner, outer[:1]])
    return ring[:, 0], ring[:, 1]


def raster_edificios(ue_height, grid):
    """Raster (grid x grid) de ocupación de edificios sobre toda la escena: hay techo justo encima
    del punto. Devuelve (ocupación, [xmin, xmax, ymin, ymax])."""
    from tracing import build_scene, config_munich, indoor_flags
    cfg = config_munich(1, ue_height=ue_height)
    scene, _ = build_scene(cfg)
    bbox = scene.mi_scene.bbox()
    lo = np.array([bbox.min.x, bbox.min.y], dtype=np.float64)
    hi = np.array([bbox.max.x, bbox.max.y], dtype=np.float64)
    gx, gy = np.meshgrid(np.linspace(lo[0], hi[0], grid), np.linspace(lo[1], hi[1], grid))
    pts = np.stack([gx.ravel(), gy.ravel()], 1).astype(np.float32)
    occ = indoor_flags(scene, pts, cfg.ue_height, zmax=300.0).reshape(grid, grid)
    return occ, [float(lo[0]), float(hi[0]), float(lo[1]), float(hi[1])]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="data/rt_munich_dualpol_32p_r2_3gnb_273t_pil_400000ue")
    ap.add_argument("--salida", default="figuras_salida")
    ap.add_argument("--grid", type=int, default=700)
    args = ap.parse_args()

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    plt.rcParams.update({"font.size": 10, "pdf.fonttype": 42})

    meta = json.load(open(os.path.join(args.data_dir, "meta.json")))
    gnb = np.asarray(meta["gnb_pos"])[:2]
    todas = np.asarray([g["pos"][:2] for g in meta.get("gnbs", [{"pos": meta["gnb_pos"]}])])
    az, span = meta["gnb_azimuth_deg"], meta["sector_span_deg"]
    rmin, rmax = meta["sector_r_min"], meta["sector_r_max"]
    xy, los = xy_y_vision_directa(args.data_dir)
    print(f"terminales {len(xy)}, con visión directa {los.sum()} ({100 * los.mean():.1f} %)")

    occ, ext = raster_edificios(meta.get("ue_height", 1.5), args.grid)

    sx, sy = contorno_sector(gnb, az, span, rmin, rmax)
    pad = 15.0
    x0, x1 = min(sx.min(), todas[:, 0].min()) - pad, max(sx.max(), todas[:, 0].max()) + pad
    y0, y1 = min(sy.min(), todas[:, 1].min()) - pad, max(sy.max(), todas[:, 1].max()) + pad

    fig, ax = plt.subplots(figsize=(5.4, 5.4))
    ax.imshow(np.where(occ, 1.0, np.nan), extent=ext, origin="lower", cmap="Greys",
              vmin=0, vmax=2.2, interpolation="nearest", zorder=0)
    ax.scatter(xy[~los, 0], xy[~los, 1], s=0.6, c=NLOS_C, alpha=0.45, lw=0, zorder=2, rasterized=True)
    ax.scatter(xy[los, 0], xy[los, 1], s=0.6, c=LOS_C, alpha=0.7, lw=0, zorder=3, rasterized=True)
    ax.plot(sx, sy, color="k", lw=1.1, zorder=4)
    for i, g in enumerate(todas):
        ax.plot(*g, marker="^", ms=10, mfc="gold", mec="k", mew=1.0, zorder=5)
        ax.annotate(str(i), g, xytext=(6, 4), textcoords="offset points", fontsize=9,
                    fontweight="bold", zorder=6)
    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)
    ax.set_aspect("equal")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    h = [Line2D([], [], ls="", marker="o", ms=6, mfc=NLOS_C, mec=NLOS_C),
         Line2D([], [], ls="", marker="o", ms=6, mfc=LOS_C, mec=LOS_C),
         Line2D([], [], ls="", marker="^", ms=9, mfc="gold", mec="k")]
    fmt = lambda n: f"{n:,}".replace(",", "\u2009")
    ax.legend(h, [f"sin visión directa ({fmt(int((~los).sum()))})",
                  f"con visión directa ({fmt(int(los.sum()))})", "estación"],
              loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=3, fontsize=8.5,
              frameon=False, handletextpad=0.3, columnspacing=1.2)
    fig.tight_layout()
    os.makedirs(args.salida, exist_ok=True)
    out = os.path.join(args.salida, "meto_los_nlos_sector.pdf")
    fig.savefig(out, dpi=300, bbox_inches="tight")
    print(out)


if __name__ == "__main__":
    main()
