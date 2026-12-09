"""Desglose de la estadística de visión directa del conjunto principal.

Con la etiqueta geométrica de visión directa, la clase sin ella mezcla dos poblaciones: los terminales a
los que llega el camino recto atenuado a través de paredes (marca `direct`) y los que solo reciben
reflexiones. Y las dos clases están a distancias muy distintas de la estación, lo que invierte la
dispersión de retardo global. Mide ambas cosas sobre la estación 0 y los primeros `--n_taps` taps, con
las métricas de los_nlos_estadisticas.py (k90, potencia, dispersión RMS de retardo en taps) pero sin el
filtro de RSRP.

Desde la raíz del repositorio:
  python figuras/anexo/los_nlos_desglose.py --data_dir src/data/<conjunto> --salida resultados
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src"))
from loading import lista_shards, estacion0  # noqa: E402
from representation import to_angular  # noqa: E402


def por_terminal(Hd, grid):
    """(k90, log10 ||H||_F, dispersión RMS de retardo en taps) de un canal (n_rx, puertos, taps), o None
    si es nulo. La DFT angular va por polarización sobre la rejilla de puertos."""
    fro = np.linalg.norm(Hd)
    if fro <= 0:
        return None
    Ad = to_angular(Hd, *grid)
    p = (np.abs(Ad) ** 2).ravel()
    e = np.sort(p)[::-1]
    k90 = int(np.searchsorted(np.cumsum(e) / p.sum(), 0.90) + 1)
    pt = (np.abs(Ad) ** 2).reshape(-1, Ad.shape[-1]).sum(axis=0)
    idx = np.arange(pt.size)
    m = (pt * idx).sum() / pt.sum()
    tau = np.sqrt((pt * (idx - m) ** 2).sum() / pt.sum())
    return k90, np.log10(fro), tau


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="data/rt_munich_dualpol_32p_r2_3gnb_273t_pil_400000ue")
    ap.add_argument("--n_taps", type=int, default=64)
    ap.add_argument("--grid", type=int, nargs=3, default=(8, 2, 2), metavar=("FILAS", "COLS", "POL"))
    ap.add_argument("--salida", default="resultados")
    args = ap.parse_args()

    meta = json.load(open(os.path.join(args.data_dir, "meta.json")))
    g = np.asarray(meta["gnb_pos"], float)[:2]
    rows = []
    shards = lista_shards(args.data_dir)
    for n_s, f in enumerate(shards):
        if n_s % 20 == 0:
            print(f"  {n_s}/{len(shards)} shards", flush=True)
        z = np.load(f)
        H = estacion0(z["H"])[..., :args.n_taps]
        lo, dr, ind, xy = estacion0(z["los"]), estacion0(z["direct"]), z["indoor"], z["xy"]
        for i in range(len(H)):
            r = por_terminal(H[i], args.grid)
            if r is None:
                continue
            rows.append((r[0], r[1], r[2], bool(lo[i]), bool(ind[i]), bool(dr[i]),
                         float(np.linalg.norm(xy[i] - g))))
    a = np.array(rows, dtype=float)
    k90, ell, tau, los, ind, dr, d = a.T
    los, ind, dr = los > 0, ind > 0, dr > 0

    def q(m):
        return {"n": int(m.sum()), "k90_p50": float(np.median(k90[m])),
                "pot_db_p50": float(20 * np.median(ell[m])), "tau_p50": float(np.median(tau[m])),
                "tau_p75": float(np.percentile(tau[m], 75)), "d_p50": float(np.median(d[m])),
                "d_max": float(d[m].max())}

    res = {"data_dir": args.data_dir, "n": int(len(a)),
           "LOS": q(los), "NLOS": q(~los),
           "NLOS_con_directo": q(~los & dr), "NLOS_sin_directo": q(~los & ~dr),
           "frac_NLOS_con_directo": float((~los & dr).sum() / (~los).sum()),
           "NLOS_interior": q(~los & ind), "NLOS_exterior": q(~los & ~ind),
           "por_distancia": {}}
    for lo_d, hi_d in ((30, 100), (100, 200), (200, 300)):
        m = (d >= lo_d) & (d < hi_d)
        res["por_distancia"][f"{lo_d}-{hi_d}"] = {
            "LOS": q(m & los) if (m & los).any() else None, "NLOS": q(m & ~los)}
    os.makedirs(args.salida, exist_ok=True)
    json.dump(res, open(os.path.join(args.salida, "los_nlos_desglose.json"), "w"), indent=2)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
