"""Partición aleatoria frente a geográfica sobre una ventana del sector (figura meto_split_geografico.pdf).

(a) Los terminales de la ventana coloreados por una partición aleatoria 80/10/10 por terminal:
    entrenamiento y prueba se intercalan a menos de 1 m.
(b) Los mismos terminales con la partición geográfica (celdas de 25 m enteras en una sola partición),
    con la rejilla de celdas y marcados con una cruz los terminales de entrenamiento que descarta la
    banda de guarda, los que están a menos de `split_margin_m` de uno de validación o de prueba.
Antes se aplica el mismo filtro de RSRP que el alimentador, para que las etiquetas sean las que
produce `build_feeds`.

Desde la raíz del repositorio:
  python figuras/cap4/split_geografico.py --data_dir src/data/<conjunto> --salida figuras_salida
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src"))
from loading import P_RE_DBM, lista_shards  # noqa: E402
from splits import split_random, split_geo  # noqa: E402


def carga_xy(data_dir, min_rsrp_dbm=-140.0):
    """Posiciones, visión directa e interior (estación 0) de los terminales que conserva el
    alimentador (RSRP >= -140 dBm) y su fila en el conjunto."""
    xs, los, ind, pot = [], [], [], []
    for s in lista_shards(data_dir):
        with np.load(s) as z:
            H = z["H"]
            H = H[:, :, 0] if H.ndim == 5 else H
            xs.append(z["xy"])
            ind.append(z["indoor"])
            los.append(z["los"][:, 0] if z["los"].ndim == 2 else z["los"])
        pot.append((np.abs(H).astype(np.float64) ** 2).sum(-1).mean((1, 2)))
    xy, los, ind, pot = (np.concatenate(v) for v in (xs, los, ind, pot))
    keep = (P_RE_DBM + 10 * np.log10(np.maximum(pot, 1e-300)) >= min_rsrp_dbm) & (pot > 0)
    return xy[keep].astype(np.float64), los[keep], ind[keep], np.flatnonzero(keep)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="data/rt_munich_dualpol_32p_r2_3gnb_273t_pil_400000ue")
    ap.add_argument("--win", type=float, nargs=4, default=[75, 150, 150, 225],
                    metavar=("X0", "X1", "Y0", "Y1"), help="ventana dibujada (m)")
    ap.add_argument("--split_block_m", type=float, default=25.0)
    ap.add_argument("--split_margin_m", type=float, default=5.0)
    ap.add_argument("--split_seed", type=int, default=0)
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--split_filas_ref", type=int, default=200000)
    ap.add_argument("--sub", type=int, default=1600, help="terminales dibujados en la ventana")
    ap.add_argument("--salida", default="figuras_salida")
    args = ap.parse_args()

    xy, los, ind, raw = carga_xy(args.data_dir)
    n = len(xy)
    meta = json.load(open(os.path.join(args.data_dir, "meta.json")))
    # estratos y terminales de referencia, como en processing._build
    ref = raw < args.split_filas_ref
    d_g = np.linalg.norm(xy - np.asarray(meta["gnb_pos"][:2], np.float64), axis=1)
    estratos = np.column_stack([los, ind, d_g > np.median(d_g[ref])]).astype(np.int64)
    kw = dict(split_seed=args.split_seed, split_block_m=args.split_block_m, fold=args.fold, n_folds=5,
              estratos=estratos, ref=ref)
    print(f"{n} terminales, caja x[{xy[:, 0].min():.0f},{xy[:, 0].max():.0f}] "
          f"y[{xy[:, 1].min():.0f},{xy[:, 1].max():.0f}]")

    x0, x1, y0, y1 = args.win
    win = (xy[:, 0] >= x0) & (xy[:, 0] <= x1) & (xy[:, 1] >= y0) & (xy[:, 1] <= y1)
    win_idx = np.where(win)[0]
    print(f"ventana {args.win}: {win_idx.size} terminales")
    if args.sub and win_idx.size > args.sub:
        win_idx = np.random.default_rng(0).choice(win_idx, args.sub, replace=False)
    win = np.zeros(n, bool)
    win[win_idx] = True

    # etiquetas de la partición, sobre todo el conjunto filtrado
    tr_r, va_r, te_r = split_random(n, fold=args.fold, n_folds=5, split_seed=args.split_seed)
    tr_g, va_g, te_g = split_geo(xy, split_margin_m=args.split_margin_m, **kw)
    tr_g_raw, _, _ = split_geo(xy, split_margin_m=0.0, **kw)        # entrenamiento antes de la banda
    descartados = np.setdiff1d(tr_g_raw, tr_g)

    lab_r = np.full(n, -1)
    lab_r[tr_r], lab_r[va_r], lab_r[te_r] = 0, 1, 2
    lab_g = np.full(n, -1)
    lab_g[tr_g], lab_g[va_g], lab_g[te_g] = 0, 1, 2
    lab_g[descartados] = 3

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    GRAY, AMBER, TEAL, RED = "#9ca3af", "#d97706", "#0d9488", "#dc2626"
    COL = {0: GRAY, 1: AMBER, 2: TEAL}
    NAME = {0: "entrenamiento", 1: "validación", 2: "prueba"}
    plt.rcParams.update({"font.size": 11})

    fig, ax = plt.subplots(1, 2, figsize=(10.5, 4.9), sharex=True, sharey=True)
    handles = []
    for a, lab, title in ((ax[0], lab_r, "(a)  partición aleatoria por terminal"),
                          (ax[1], lab_g, "(b)  partición geográfica por celda")):
        for k in (0, 1, 2):
            sel = win & (lab == k)
            h = a.scatter(xy[sel, 0], xy[sel, 1], s=8, c=COL[k], label=NAME[k], edgecolors="none")
            if a is ax[0]:
                handles.append(h)
        a.set_title(title, fontsize=11)
        a.set_xlabel("x (m)")
        a.set_aspect("equal")
        a.set_xlim(x0, x1)
        a.set_ylim(y0, y1)
    ax[0].set_ylabel("y (m)")

    # (b): rejilla de celdas y terminales de entrenamiento que descarta la banda de guarda
    b = args.split_block_m
    for gx in np.arange(np.ceil(x0 / b), np.floor(x1 / b) + 1) * b:
        ax[1].axvline(gx, color="#374151", lw=0.8)
    for gy in np.arange(np.ceil(y0 / b), np.floor(y1 / b) + 1) * b:
        ax[1].axhline(gy, color="#374151", lw=0.8)
    sel = win & (lab_g == 3)
    handles.append(ax[1].scatter(
        xy[sel, 0], xy[sel, 1], s=12, marker="x", c=RED, linewidths=0.9,
        label=f"entrenamiento descartado (< {args.split_margin_m:g} m de validación o prueba)"))

    for a in ax:
        a.tick_params(labelsize=10)
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False,
               fontsize=9.5, markerscale=2.2, bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    os.makedirs(args.salida, exist_ok=True)
    out = os.path.join(args.salida, "meto_split_geografico.pdf")
    fig.savefig(out)
    plt.close(fig)
    print(out)


if __name__ == "__main__":
    main()
