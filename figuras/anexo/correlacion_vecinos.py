"""Semejanza entre los canales de dos terminales según su distancia.

Para terminales ancla al azar del conjunto (con el filtro de degenerados) se sortea una pareja en cada
intervalo de distancia, y de cada pareja se miden dos semejanzas sobre los primeros `--n_taps` taps de
la estación 0:

  * módulo: coseno entre los mapas |angular-retardo| (representation.to_angular), que conservan las
    direcciones y retardos de los caminos y pierden sus fases;
  * complejo: |<h_a, h_b>|^2 / (||h_a||^2 ||h_b||^2) sobre el canal complejo, la alineación que vería un
    precodificador, sensible a la fase de cada camino.

Las parejas al azar en el sector dan la referencia.

Desde la raíz del repositorio:
  python figuras/anexo/correlacion_vecinos.py --data_dir src/data/<conjunto> --salida resultados
"""
import argparse
import json
import os
import sys

import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src"))
from loading import lista_shards, estacion0  # noqa: E402
from representation import to_angular  # noqa: E402

BINS = [(0.0, 0.5), (0.5, 1.0), (1.0, 2.0), (2.0, 5.0), (5.0, 10.0), (10.0, 25.0), (25.0, 50.0),
        (50.0, 100.0)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="data/rt_munich_dualpol_32p_r2_3gnb_273t_pil_400000ue")
    ap.add_argument("--n_taps", type=int, default=64)
    ap.add_argument("--n_anclas", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--salida", default="resultados")
    a = ap.parse_args()

    meta = json.load(open(os.path.join(a.data_dir, "meta.json")))
    nr, nc, npol = int(meta["n_tx_rows"]), int(meta["n_tx_cols"]), int(meta.get("n_pol", 1))
    rutas = lista_shards(a.data_dir)

    def canal_de(z):
        return estacion0(z["H"])[..., :a.n_taps]

    xy, nrm, tam = [], [], []
    for n, r in enumerate(rutas):
        z = np.load(r)
        H = canal_de(z)
        xy.append(z["xy"].astype(np.float64))
        nrm.append(np.linalg.norm(H.reshape(len(H), -1), axis=1))
        tam.append(len(H))
        if n % 40 == 0:
            print("posiciones", os.path.basename(r), flush=True)
    xy, nrm = np.concatenate(xy), np.concatenate(nrm)
    inicio = np.concatenate([[0], np.cumsum(tam)])
    vivos = np.flatnonzero(nrm >= 1e-3 * np.median(nrm))
    arbol = cKDTree(xy[vivos])

    rng = np.random.default_rng(a.seed)
    anclas = rng.choice(len(vivos), a.n_anclas, replace=False)
    pares = {f"{lo:g}-{hi:g} m": [] for lo, hi in BINS}
    pares["al azar"] = []
    for i in anclas:
        dentro = arbol.query_ball_point(xy[vivos[i]], BINS[-1][1])
        d = np.linalg.norm(xy[vivos[dentro]] - xy[vivos[i]], axis=1)
        for (lo, hi) in BINS:
            c = [j for j, dj in zip(dentro, d) if lo < dj <= hi and j != i]
            if c:
                pares[f"{lo:g}-{hi:g} m"].append((vivos[i], vivos[rng.choice(c)]))
        j = rng.integers(len(vivos))
        if j != i:
            pares["al azar"].append((vivos[i], vivos[j]))

    hace_falta = sorted({k for v in pares.values() for p in v for k in p})
    canal = {}
    for s, r in enumerate(rutas):
        loc = [k for k in hace_falta if inicio[s] <= k < inicio[s + 1]]
        if not loc:
            continue
        H = canal_de(np.load(r))
        for k in loc:
            canal[k] = H[k - inicio[s]]
        if s % 40 == 0:
            print("canales", os.path.basename(r), flush=True)

    def mag(k):
        m = np.abs(to_angular(canal[k], nr, nc, npol)).ravel()
        return m / np.linalg.norm(m)

    res = {"terminales": int(len(vivos)), "anclas": a.n_anclas, "por_distancia": {}}
    for nombre, v in pares.items():
        cm, cc, dist = [], [], []
        for p, q in v:
            cm.append(float(mag(p) @ mag(q)))
            hp, hq = canal[p].ravel(), canal[q].ravel()
            cc.append(float(np.abs(np.vdot(hp, hq)) ** 2 / (np.vdot(hp, hp).real * np.vdot(hq, hq).real)))
            dist.append(float(np.linalg.norm(xy[p] - xy[q])))
        cm, cc = np.array(cm), np.array(cc)
        res["por_distancia"][nombre] = {
            "pares": len(v), "distancia_mediana_m": float(np.median(dist)),
            "modulo_p10_p50_p90": [float(x) for x in np.percentile(cm, [10, 50, 90])],
            "complejo_p10_p50_p90": [float(x) for x in np.percentile(cc, [10, 50, 90])]}
        r_ = res["por_distancia"][nombre]
        print(f"{nombre:>10}  pares {len(v):5d}  módulo p50 {r_['modulo_p10_p50_p90'][1]:.3f}  "
              f"complejo p50 {r_['complejo_p10_p50_p90'][1]:.3f}", flush=True)
    os.makedirs(a.salida, exist_ok=True)
    json.dump(res, open(os.path.join(a.salida, "correlacion_vecinos.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
