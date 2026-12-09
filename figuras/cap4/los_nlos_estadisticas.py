"""Estadística de los terminales con y sin visión directa sobre todo el conjunto (figura
meto_los_nlos_stats.pdf).

Por cada terminal que conserva el alimentador (estación 0, RSRP >= -140 dBm y norma no nula), sobre
la ventana de 64 taps que recibe la red y con la DFT angular por polarización (8 x 2 x 2):

  k90   coeficientes angular-retardo que retienen el 90 % de la energía (de 2 x 32 x 64 = 4096)
  ell   log10 ||H||_F con todos los taps (la magnitud del alimentador)
  tau   dispersión RMS de retardo sobre la ventana, ponderada por la energía de cada tap (taps)

más la distancia a la estación 0, la visión directa y el camino directo. Guarda un .npz por terminal
(los_nlos_estadisticas.npz), las cifras en los_nlos_estadisticas.json y la figura de tres paneles (k90,
potencia relativa a la mediana con visión directa y tau). Con --desde_npz repite solo la figura, sin
leer el conjunto.

Desde la raíz del repositorio:
  python figuras/cap4/los_nlos_estadisticas.py --data_dir src/data/<conjunto> --salida figuras_salida
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src"))
from loading import lista_shards, estacion0, potencia_re, rsrp_dbm  # noqa: E402
from representation import to_angular  # noqa: E402

VERDE, GRIS = "#0d9488", "#6b7280"


def calcula(data_dir, n_taps):
    """Métricas por terminal conservado de todo el conjunto: diccionario de arrays."""
    gnb = np.asarray(json.load(open(os.path.join(data_dir, "meta.json")))["gnb_pos"], float)[:2]
    cols = {k: [] for k in ("k90", "ell", "tau", "d", "los", "direct")}
    fs = lista_shards(data_dir)
    n_tot = 0
    for i, f in enumerate(fs):
        with np.load(f) as z:
            H = estacion0(z["H"])                                   # (m, 2, 32, 273)
            xy, lo, dr = z["xy"], estacion0(z["los"]), estacion0(z["direct"])
        n_tot += len(H)
        nrm = np.linalg.norm(H.reshape(len(H), -1), axis=1)
        keep = (nrm > 0) & (rsrp_dbm(potencia_re(H[:, None]))[:, 0] >= -140.0)
        H, nrm, xy, lo, dr = H[keep], nrm[keep], xy[keep], lo[keep], dr[keep]
        A = to_angular(H[..., :n_taps], 8, 2, 2)                    # (m, 2, 32, 64)
        p = (np.abs(A) ** 2).reshape(len(A), -1)
        ps = -np.sort(-p, axis=1)
        k90 = (np.cumsum(ps, axis=1) / ps.sum(1, keepdims=True) < 0.90).sum(1) + 1
        pt = (np.abs(A) ** 2).sum((1, 2))                           # (m, 64)
        t = np.arange(pt.shape[1])
        mu = (pt * t).sum(1) / pt.sum(1)
        tau = np.sqrt((pt * (t[None] - mu[:, None]) ** 2).sum(1) / pt.sum(1))
        cols["k90"].append(k90)
        cols["ell"].append(np.log10(nrm))
        cols["tau"].append(tau)
        cols["d"].append(np.linalg.norm(xy - gnb, axis=1))
        cols["los"].append(lo.astype(bool))
        cols["direct"].append(dr.astype(bool))
        if i % 50 == 0:
            print(f"{i}/{len(fs)}", flush=True)
    c = {k: np.concatenate(v) for k, v in cols.items()}
    c["n_trazados"] = np.array(n_tot)
    return c


def cifras(c, n_coef):
    """Medianas y percentiles por clase que cita el texto."""
    L, N = c["los"], ~c["los"]
    Nd, Nr = N & c["direct"], N & ~c["direct"]
    med = lambda x: float(np.median(x))
    cerca = (c["d"] >= 30) & (c["d"] <= 100)
    return {
        "n_trazados": int(c["n_trazados"]), "n": int(len(L)), "n_coef": n_coef,
        "frac_vision_directa": float(L.mean()),
        "k90_p50": {"los": med(c["k90"][L]), "nlos": med(c["k90"][N]),
                    "nlos_camino_directo": med(c["k90"][Nd]), "nlos_solo_reflexiones": med(c["k90"][Nr])},
        "k90_p25_p75": {"los": [float(np.percentile(c["k90"][L], q)) for q in (25, 75)],
                        "nlos": [float(np.percentile(c["k90"][N], q)) for q in (25, 75)]},
        "frac_nlos_con_camino_directo": float(c["direct"][N].mean()),
        "potencia_p50_db": {"los": 20 * med(c["ell"][L]), "nlos": 20 * med(c["ell"][N])},
        "brecha_potencia_db": 20 * (med(c["ell"][L]) - med(c["ell"][N])),
        "distancia_p50_m": {"los": med(c["d"][L]), "nlos": med(c["d"][N])},
        "distancia_max_los_m": float(c["d"][L].max()),
        "tau_p50": {"los": med(c["tau"][L]), "nlos": med(c["tau"][N])},
        "tau_p75": {"los": float(np.percentile(c["tau"][L], 75)), "nlos": float(np.percentile(c["tau"][N], 75))},
        "tau_p50_30_100m": {"los": med(c["tau"][L & cerca]), "nlos": med(c["tau"][N & cerca]),
                            "n_los": int((L & cerca).sum()), "n_nlos": int((N & cerca).sum())},
    }


def dibuja(c, n_coef, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    L = c["los"].astype(bool)
    N = ~L
    plt.rcParams.update({"font.size": 11, "pdf.fonttype": 42})
    fig, ax = plt.subplots(1, 3, figsize=(11.0, 3.5))
    ref = float(np.median(c["ell"][L]))
    paneles = (
        (c["k90"], f"coeficientes para el 90 % de la energía\n(de {n_coef})", "(a)  concentración angular-retardo", 0),
        (20 * (c["ell"] - ref), "potencia recibida (dB)\nrespecto a la mediana con visión directa",
         "(b)  ganancia del canal", None),
        (c["tau"], "dispersión RMS de retardo\n(taps)", "(c)  extensión en retardo", 0),
    )
    for a, (x, xl, ti, lo_) in zip(ax, paneles):
        lo_v = np.percentile(x, 1) if lo_ is None else lo_
        bins = np.linspace(lo_v, np.percentile(x, 99), 45)
        a.hist(x[N], bins=bins, density=True, color=GRIS, alpha=.65, label="sin visión directa")
        a.hist(x[L], bins=bins, density=True, color=VERDE, alpha=.65, label="con visión directa")
        a.axvline(np.median(x[N]), color=GRIS, ls="--", lw=1)
        a.axvline(np.median(x[L]), color=VERDE, ls="--", lw=1)
        a.set_xlabel(xl)
        a.set_title(ti, fontsize=11)
        a.spines[["top", "right"]].set_visible(False)
        a.tick_params(labelsize=10)
    ax[0].set_ylabel("densidad")
    ax[0].legend(frameon=False, fontsize=9, loc="upper right")
    fig.tight_layout(w_pad=2.0)
    fig.savefig(out)
    print("figura", out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="data/rt_munich_dualpol_32p_r2_3gnb_273t_pil_400000ue")
    ap.add_argument("--n_taps", type=int, default=64)
    ap.add_argument("--desde_npz", default=None, help="repite solo la figura con un .npz ya calculado")
    ap.add_argument("--salida", default="figuras_salida")
    args = ap.parse_args()
    os.makedirs(args.salida, exist_ok=True)
    n_coef = 2 * 32 * args.n_taps

    if args.desde_npz:
        c = dict(np.load(args.desde_npz))
    else:
        c = calcula(args.data_dir, args.n_taps)
        np.savez_compressed(os.path.join(args.salida, "los_nlos_estadisticas.npz"), **c)
        res = cifras(c, n_coef)
        json.dump(res, open(os.path.join(args.salida, "los_nlos_estadisticas.json"), "w"), indent=1)
        print(json.dumps(res, indent=1))
    dibuja(c, n_coef, os.path.join(args.salida, "meto_los_nlos_stats.pdf"))


if __name__ == "__main__":
    main()
