"""Medidas descriptivas de los conjuntos para el procesamiento de datos.

Reproduce la selección de terminales y la partición del alimentador y mide:

  * la separación entre un terminal y su vecino más próximo y cuántos vecinos tiene a 1 y 2 m;
  * cuántos terminales quita el filtro de degenerados (norma del canal de la estación 0 menor que
    f_min x mediana);
  * la partición aleatoria, con la distancia de cada terminal de prueba al de entrenamiento más
    cercano, la medida directa de la fuga espacial;
  * la partición geográfica con `split_geo`, sin banda y con cada banda de guarda: tamaños,
    terminales de entrenamiento que descarta la banda y distancia de validación y prueba al
    entrenamiento.

Desde la raíz del repositorio:
  python figuras/anexo/medidas_particion.py --sets una=src/data/<conjunto>:2 --salida resultados
"""
import argparse
import json
import os
import sys

import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src"))
from loading import lista_shards, estacion0  # noqa: E402
from splits import split_random, split_geo  # noqa: E402


def carga(d):
    """Posiciones y norma del canal de la estación 0 de todo el conjunto."""
    xy, nrm = [], []
    for f in lista_shards(d):
        z = np.load(f)
        H = estacion0(z["H"])
        xy.append(z["xy"])
        nrm.append(np.linalg.norm(H.reshape(len(H), -1), axis=1))
    return np.concatenate(xy).astype(np.float64), np.concatenate(nrm)


def pct(a, q=(50, 90)):
    return {f"p{k}": float(np.percentile(a, k)) for k in q} | {"media": float(np.mean(a)),
                                                               "min": float(np.min(a))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sets", nargs="+", required=True, help="nombre=directorio:semilla")
    ap.add_argument("--salida", default="resultados")
    ap.add_argument("--f_min", type=float, default=1e-3)
    ap.add_argument("--split_block_m", type=float, default=25.0)
    ap.add_argument("--margins", type=float, nargs="+", default=[2.0, 5.0, 10.0])
    args = ap.parse_args()

    res = {}
    for item in args.sets:
        nombre, resto = item.split("=", 1)
        d, split_seed = resto.rsplit(":", 1)
        split_seed = int(split_seed)
        xy_all, nrm = carga(d)
        keep = nrm >= args.f_min * np.median(nrm)
        xy = xy_all[keep]
        n = len(xy)
        arbol = cKDTree(xy)
        nn = arbol.query(xy, k=2)[0][:, 1]
        r = {"directorio": d, "semilla": split_seed, "n_total": int(len(xy_all)), "n": int(n),
             "descartados_filtro": int((~keep).sum()), "fraccion_descartada_filtro": float((~keep).mean()),
             "vecino_mas_proximo_m": pct(nn),
             "vecinos_a_1m_media": float((arbol.query_ball_point(xy, 1.0, return_length=True) - 1).mean()),
             "vecinos_a_2m_media": float((arbol.query_ball_point(xy, 2.0, return_length=True) - 1).mean())}

        tr_r, _, te_r = split_random(n, split_seed=split_seed)
        r["aleatoria"] = {"entrenamiento": int(len(tr_r)), "prueba": int(len(te_r)),
                          "dist_prueba_a_entrenamiento_m": pct(cKDTree(xy[tr_r]).query(xy[te_r])[0])}

        tr0, va0, te0 = split_geo(xy, split_seed=split_seed, split_block_m=args.split_block_m, split_margin_m=0.0)
        geo = {"sin_banda": {"entrenamiento": int(len(tr0)), "validacion": int(len(va0)),
                             "prueba": int(len(te0)),
                             "celdas": int(len(np.unique(np.floor(xy / args.split_block_m), axis=0))),
                             "dist_prueba_a_entrenamiento_m": pct(cKDTree(xy[tr0]).query(xy[te0])[0]),
                             "dist_validacion_a_entrenamiento_m": pct(cKDTree(xy[tr0]).query(xy[va0])[0])}}
        for split_margin_m in args.margins:
            tr, va, te = split_geo(xy, split_seed=split_seed, split_block_m=args.split_block_m,
                                   split_margin_m=split_margin_m)
            a = cKDTree(xy[tr])
            geo[f"banda_{split_margin_m:g}m_train"] = {
                "entrenamiento": int(len(tr)), "validacion": int(len(va)), "prueba": int(len(te)),
                "reparto": [round(len(tr) / n, 4), round(len(va) / n, 4), round(len(te) / n, 4)],
                "entrenamiento_descartado": int(len(tr0) - len(tr)),
                "fraccion_entrenamiento_descartada": float(1 - len(tr) / len(tr0)),
                "prueba_descartada": int(len(te0) - len(te)),
                "fraccion_prueba_descartada": float(1 - len(te) / len(te0)),
                "dist_prueba_a_entrenamiento_m": pct(a.query(xy[te])[0]),
                "dist_validacion_a_entrenamiento_m": pct(a.query(xy[va])[0])}
        r["geografica_celda_%gm" % args.split_block_m] = geo
        res[nombre] = r
        print(nombre, json.dumps(r, indent=1), flush=True)

    os.makedirs(args.salida, exist_ok=True)
    out = os.path.join(args.salida, "medidas_particion.json")
    json.dump(res, open(out, "w"), indent=2)
    print("->", out)


if __name__ == "__main__":
    main()
