"""Error de posicion frente a la distancia al terminal de entrenamiento mas proximo, y alcance de la
correlacion espacial de los errores.

Toma una evaluacion de evalua_pliegue (.npz y .json) sobre una particion geografica, reconstruye los
terminales de entrenamiento de su pliegue y da, por tramo de distancia al mas proximo, la mediana y el
percentil 90 del error. Ajusta ademas al variograma de los errores de posicion un modelo exponencial
(pepita, meseta parcial y alcance en metros).

Uso (desde src/):
    python exp/distancia_entrenamiento.py --evaluacion results/anterior_geografico_0_test.npz \\
        --out results/distancia_entrenamiento_0.json
"""
import argparse
import json
import os
import sys

import numpy as np
from scipy.optimize import curve_fit
from scipy.spatial import cKDTree

AQUI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(AQUI))
sys.path.insert(0, AQUI)
from evalua_pliegue import feeds_de_cfg  # noqa: E402
from splits import denorm_xy  # noqa: E402

BORDES = np.array([0, 2.5, 5, 7.5, 10, 15, 20, 30, 50, 1e9])    # tramos de distancia (m)


def variograma(xy, e, h_max=200.0, paso=5.0, n_max=6000, semilla=0):
    """Semivarianza del vector de error por tramos de distancia entre pares (sobre n_max terminales
    sorteados) y ajuste exponencial c0 + c (1 - exp(-3 h / a))."""
    rng = np.random.default_rng(semilla)
    if len(xy) > n_max:
        s = rng.choice(len(xy), n_max, replace=False)
        xy, e = xy[s], e[s]
    i, j = np.triu_indices(len(xy), 1)
    d = np.linalg.norm(xy[i] - xy[j], axis=1)
    g = 0.5 * np.sum((e[i] - e[j]) ** 2, axis=1)
    bordes = np.arange(0, h_max + paso, paso)
    k = np.digitize(d, bordes) - 1
    h, gam, n = [], [], []
    for b in range(len(bordes) - 1):
        m = k == b
        if m.sum() > 30:
            h.append(float(d[m].mean()))
            gam.append(float(g[m].mean()))
            n.append(int(m.sum()))
    h, gam = np.array(h), np.array(gam)
    f = lambda x, c0, c, a: c0 + c * (1 - np.exp(-3 * x / a))  # noqa: E731
    try:
        (c0, c, a), _ = curve_fit(f, h, gam, p0=(gam[0], gam[-1] - gam[0], 30.0),
                                  bounds=([0, 0, 1], [np.inf, np.inf, 1000]))
        # un alcance en la cota (1000 m) indica que no hay meseta dentro de h_max
        ajuste = dict(pepita=float(c0), meseta_parcial=float(c), alcance_m=float(a),
                      alcance_en_cota=bool(a > 999.0))
    except Exception as ex:  # noqa: BLE001
        ajuste = dict(error=str(ex))
    return dict(h_m=h.tolist(), gamma_m2=gam.tolist(), pares=n), ajuste


def error_frente_a_distancia(xy_entrenamiento, xy, err):
    """Mediana y percentil 90 del error por tramo de distancia al terminal de entrenamiento mas proximo."""
    d = cKDTree(xy_entrenamiento).query(xy)[0]
    tramos = []
    for a, b in zip(BORDES[:-1], BORDES[1:]):
        m = (d >= a) & (d < b)
        if m.sum() >= 20:
            tramos.append(dict(desde_m=float(a), hasta_m=float(b), n=int(m.sum()),
                               p50_m=float(np.median(err[m])), p90_m=float(np.percentile(err[m], 90))))
    return tramos


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--evaluacion", required=True, help=".npz de evalua_pliegue (con su .json al lado)")
    ap.add_argument("--data_dir", default=None, help="por defecto el de la evaluacion")
    ap.add_argument("--out", default="results/distancia_entrenamiento.json")
    args = ap.parse_args()

    ev = np.load(args.evaluacion)
    with open(os.path.splitext(args.evaluacion)[0] + ".json", encoding="utf-8") as f:
        rj = json.load(f)
    cfg = rj["cfg"]
    assert cfg.get("split_mode", "geographic") == "geographic", "la evaluacion no es de una particion geografica"
    tr = feeds_de_cfg(cfg, args.data_dir or rj["data_dir"], cfg.get("est_snr_db"))[0]
    xy_entrenamiento = denorm_xy(tr.xy[tr.indices], tr.xy_min, tr.xy_max, tr.pos_norm)
    vg, ajuste = variograma(ev["xy"], ev["xy_hat"] - ev["xy"])
    res = dict(evaluacion=args.evaluacion, particion=rj["particion"], fold=cfg.get("fold"),
               variograma=vg, ajuste_variograma=ajuste,
               error_frente_a_distancia=error_frente_a_distancia(xy_entrenamiento, ev["xy"], ev["err_m"]))
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1)
    print(json.dumps(ajuste))
    for t in res["error_frente_a_distancia"]:
        print(f"{t['desde_m']:5.1f}-{t['hasta_m']:<10.1f} n {t['n']:6d}  p50 {t['p50_m']:6.2f} m  p90 {t['p90_m']:6.2f} m")
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()
