"""Calibracion de la incertidumbre declarada de la posicion con un modelo y con el conjunto de 5 semillas.

Lee los .npz de evalua_pliegue de validacion y de prueba de `modelo_final` (semilla 42) y de
`semilla_1` a `semilla_4`, y escribe un JSON con, para cada caso, el error, la sigma mediana, la
cobertura gaussiana de los intervalos con y sin el factor de calibracion, y la correlacion entre el
error y la sigma. El factor es el cuantil 0,9 de |error| / (1,645 sigma) en la validacion, de modo que
el intervalo del 90 % contenga el 90 % de los errores; se aplica a la prueba. Con 5 semillas la
posicion es la media de las 5, la sigma aleatoria la raiz de la media de sus varianzas y la
epistemica su desviacion tipica entre semillas.

Uso (desde src/):
    python exp/calibra_sigma.py --resultados results --out results/incertidumbre.json
"""
import argparse
import json
import os
import sys

import numpy as np
from scipy.stats import norm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from evaluation import calibracion  # noqa: E402

SEMILLAS = {42: "modelo_final", 1: "semilla_1", 2: "semilla_2", 3: "semilla_3", 4: "semilla_4"}
Q90 = norm.ppf(0.95)           # cuantil del intervalo central del 90 %, en sigmas


def carga(resultados, particion):
    """Posicion verdadera y, por semilla, posicion estimada y sigma (n, 2) de la particion."""
    zs = {s: np.load(os.path.join(resultados, f"{n}_{particion}.npz")) for s, n in SEMILLAS.items()}
    xy = zs[42]["xy"]
    for z in zs.values():
        assert np.array_equal(z["xy"], xy), "las semillas no evaluan los mismos terminales"
    return xy, {s: z["xy_hat"] for s, z in zs.items()}, {s: z["sigma_m"] for s, z in zs.items()}


def combina(xy_hat, sigma, semillas):
    """Posicion media, sigma total, aleatoria y epistemica de las semillas dadas."""
    h = np.stack([xy_hat[s] for s in semillas])
    s2 = np.stack([sigma[s] for s in semillas])
    alea = np.sqrt((s2 ** 2).mean(0))
    epi = h.std(0)
    return h.mean(0), np.sqrt(alea ** 2 + epi ** 2), alea, epi


def factor_validacion(xy, mu, sigma):
    """Factor que lleva al 90 % la cobertura del intervalo gaussiano del 90 % en la validacion."""
    return float(np.quantile((np.abs(mu - xy) / (Q90 * sigma)).ravel(), 0.9))


def caso(val, test, semillas):
    """Resumen de la prueba con el factor elegido en la validacion, para el conjunto `semillas`."""
    mu_v, sig_v, _, _ = combina(val[1], val[2], semillas)
    mu, sig, alea, epi = combina(test[1], test[2], semillas)
    xy = test[0]
    factor = factor_validacion(val[0], mu_v, sig_v)
    e = mu - xy
    err = np.linalg.norm(e, axis=1)
    return dict(error_medio=float(err.mean()), p50=float(np.median(err)), p90=float(np.percentile(err, 90)),
                sigma_mediana=float(np.median(sig)), aleatoria_mediana=float(np.median(alea)),
                epistemica_mediana=float(np.median(epi)), factor=factor,
                corr_error_sigma=float(np.corrcoef(err, np.linalg.norm(sig, axis=1))[0, 1]),
                prueba_sin=calibracion(e, sig, "gauss"),
                prueba_con_factor=calibracion(e, sig * factor, "gauss"))


def descarte(err, sigma, los, porcentajes=(0, 10, 20, 30, 50)):
    """Error de los terminales que quedan al descartar el p % de mayor sigma, y la sigma mediana con y
    sin vision directa."""
    sr = np.linalg.norm(sigma, axis=1)
    err = err.astype(float)
    filas = []
    for q in porcentajes:
        m = sr <= np.percentile(sr, 100 - q) if q else np.ones(len(sr), bool)
        filas.append(dict(descarta_pct=q, media=float(err[m].mean()), p90=float(np.percentile(err[m], 90))))
    return dict(descarte=filas, sigma_mediana_con_vision_directa=float(np.median(sr[los])),
                sigma_mediana_sin_vision_directa=float(np.median(sr[~los])))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--resultados", default="results", help="carpeta de los .npz de evalua_pliegue")
    ap.add_argument("--out", default="results/incertidumbre.json")
    args = ap.parse_args()
    val, test = carga(args.resultados, "val"), carga(args.resultados, "test")
    los = np.load(os.path.join(args.resultados, "modelo_final_test.npz"))["los"].astype(bool)
    res = dict(un_modelo=caso(val, test, [42]), cinco_semillas=caso(val, test, list(SEMILLAS)))
    res["un_modelo"].update(descarte(np.linalg.norm(test[1][42] - test[0], axis=1), test[2][42], los))
    res["por_semilla"] = {}
    for s in SEMILLAS:
        err = np.linalg.norm(test[1][s] - test[0], axis=1)
        res["por_semilla"][str(s)] = dict(error_medio=float(err.mean()), p50=float(np.median(err)))
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1)
    for nombre in ("un_modelo", "cinco_semillas"):
        c = res[nombre]
        print(f"{nombre}: error {c['error_medio']:.2f} m (p50 {c['p50']:.2f}, p90 {c['p90']:.2f}); sigma "
              f"mediana {c['sigma_mediana']:.2f} (aleatoria {c['aleatoria_mediana']:.2f}, epistemica "
              f"{c['epistemica_mediana']:.2f}); factor {c['factor']:.2f}; correlacion {c['corr_error_sigma']:.2f}")
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()
