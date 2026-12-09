"""Comprueba la forma cerrada de la DFT al retardo sobre una rejilla centrada frente a la sinc.

Con las frecuencias medidas desde la portadora, f_m = m df, m = -N/2 .. N/2-1, cada camino deja en
el tap l
    S(l) = (1/sqrt N) sum_m e^{-j2pi m df tau} e^{j2pi m l/N} = (1/sqrt N) e^{-j pi d} sin(pi N d)/sin(pi d)
con d = l/N - df tau, y con x = N d = l - B tau,
    S(l) = sqrt(N) e^{-j pi x/N} R(x),   R(x) = sin(pi x)/(N sin(pi x/N)) = sinc(x) [1 + (pi x/N)^2/6 + ...]
Mide el error de la forma cerrada, la periodicidad S(l+N) = S(l), el error de S frente a
sqrt(N) sinc(x) en los 64 primeros taps y el tamaño del corchete y de la fase a 5 y a 32 taps.

Desde la raíz del repositorio:
  python figuras/anexo/dirichlet_taps.py --salida resultados
"""
import argparse
import json
import os

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--salida", default="resultados")
    a = ap.parse_args()
    N, B = 1024, 100e6
    df = B / N
    m = np.arange(-N // 2, N // 2)[:, None]
    res = {"N": N, "B_hz": B}
    peor_cf, peor_per, peor_sinc = 0.0, 0.0, 0.0
    for tau in (0.0, 37.3e-9, 213.7e-9, 580.1e-9):
        l = np.arange(64)
        S = (np.exp(-2j * np.pi * m * df * tau) * np.exp(2j * np.pi * m * l / N)).sum(0) / np.sqrt(N)
        Sp = (np.exp(-2j * np.pi * m * df * tau) * np.exp(2j * np.pi * m * (l + N) / N)).sum(0) / np.sqrt(N)
        d = l / N - df * tau
        x = N * d
        ok = np.abs(np.sin(np.pi * d)) > 1e-12
        cf = np.exp(-1j * np.pi * d[ok]) * np.sin(np.pi * N * d[ok]) / np.sin(np.pi * d[ok]) / np.sqrt(N)
        ref = np.sqrt(N) * np.sinc(x)
        peor_cf = max(peor_cf, float(np.abs(S[ok] - cf).max() / np.abs(S).max()))
        peor_per = max(peor_per, float(np.abs(S - Sp).max() / np.abs(S).max()))
        peor_sinc = max(peor_sinc, float(np.abs(S - ref).max() / np.abs(ref).max()))
    res["err_forma_cerrada_max"] = peor_cf
    res["err_periodicidad_max"] = peor_per
    res["err_complejo_vs_sqrtN_sinc_max"] = peor_sinc
    for xx in (5, 32):
        R = np.sin(np.pi * (xx + 0.5)) / (N * np.sin(np.pi * (xx + 0.5) / N))
        res[f"x{xx}"] = {"corchete_menos_uno": float((np.pi * xx / N) ** 2 / 6),
                         "corchete_exacto_menos_uno": float(R / np.sinc(xx + 0.5) - 1),
                         "fase_rad": float(np.pi * xx / N),
                         "sinc_sobre_pico": float(1 / (np.pi * xx))}
    # distancia en taps a la que el corchete llega al 1 %
    res["x_corchete_1pc"] = float(N / np.pi * np.sqrt(6 * 0.01))
    os.makedirs(a.salida, exist_ok=True)
    json.dump(res, open(os.path.join(a.salida, "dirichlet_taps.json"), "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
