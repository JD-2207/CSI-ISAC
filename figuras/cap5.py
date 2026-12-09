"""Figuras del capítulo de experimentos, dibujadas desde resultados ya calculados (CPU, sin datos).

Uso (desde la raíz del repositorio):
    python figuras/cap5.py --resultados src/results --salida figuras

Cada figura sale como cap5n_<nombre>.pdf. Los ficheros de entrada son los que escribe
src/experimentos.py en results/ (RESULTADOS), salvo los de la búsqueda de la receta, que no lanza.
"""
import argparse
import glob
import json
import os
import re

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm, Normalize

# Resultados de entrada, relativos a la carpeta de --resultados; los nombres son los de experimentos.py.
# Las rutas con llaves o asterisco son familias de ficheros.
RESULTADOS = {
    # modelo final (partición geográfica, pliegue 0): evaluación en la prueba e historial
    "final_prueba_npz": "modelo_final_test.npz",
    "final_prueba_json": "modelo_final_test.json",
    "final_entrenamiento": "modelo_final.json",
    # frontera del peso de la posición; el peso 100 sale del historial del modelo final
    "peso_posicion": "peso_{peso}.json",
    # comparadores: versión anterior (con eType-II), E-CID y Multi-RTT, tres estaciones
    "etype2_prueba_npz": "anterior_geografico_0_test.npz",
    "etype2_prueba_json": "anterior_geografico_0_test.json",
    "clasico_una_estacion": "clasico_una_estacion.npz",
    "clasico_tres_estaciones": "clasico_tres_estaciones.npz",
    "multiestacion_posicion": "multiestacion_geografica_3_posiciones.npz",
    # búsqueda de la tasa de aprendizaje y de beta1 (dos rondas; no la lanza experimentos.py)
    "busqueda_ronda1": "busqueda/ronda1/prueba_[0-9][0-9].json",
    "busqueda_ronda2": "busqueda/ronda2/prueba_[0-9][0-9].json",
    # barrido de bits por informe
    "bits_aprendido": "bits_anterior_{bits}_test.json",
    "bits_pocos": "bits_anterior_{bits}.json",
    "bits_peso_fijo_1024": "bits_1024_test.json",
    "bits_peso_fijo_1396": "bits_1396.json",
    "etype2_fuera_norma": "etype2_fuera_norma.json",
    # calibración de la incertidumbre
    "incertidumbre": "incertidumbre.json",
    # cantidad de datos de entrenamiento
    "datos_entrenamiento": "datos_{particion}_{n}.json",
    # error frente a la distancia al terminal de entrenamiento más próximo, por pliegue
    "distancia_entrenamiento": "distancia_entrenamiento_{k}.json",
}

TEAL, GRAY, ROSE, BLUE, AMBER, VIOL = "#0d9488", "#6b7280", "#e11d48", "#2563eb", "#d97706", "#7c3aed"
GNB = np.array([8.5, 21.0])  # estación de la partición (x, y) en metros
Q90 = 1.6448536269514722     # cuantil 0,95 de la normal: intervalo del 90 %


def ruta(raiz, clave, **campos):
    return os.path.join(raiz, RESULTADOS[clave].format(**campos))


def lee(raiz, clave, **campos):
    with open(ruta(raiz, clave, **campos), encoding="utf-8") as f:
        return json.load(f)


def estilo(ax):
    ax.grid(True, alpha=0.13)
    ax.spines[["top", "right"]].set_visible(False)


def cdf(ax, e, label, color, ls="-", lw=2.0, z=3):
    e = np.sort(np.asarray(e, float)[np.isfinite(e)])
    ax.plot(e, np.arange(1, e.size + 1) / e.size, color=color, ls=ls, lw=lw, label=label, zorder=z)


def rejilla_pct(ax, xmax):
    for q in (0.5, 0.8, 0.9):
        ax.axhline(q, color=GRAY, lw=0.7, ls=":", alpha=0.6, zorder=1)
        ax.text(xmax * 0.99, q + 0.01, f"p{int(q * 100)}", fontsize=7.5, color=GRAY, ha="right")


def guarda(fig, salida, nombre, ajustado=False):
    if ajustado:
        fig.savefig(os.path.join(salida, nombre), bbox_inches="tight")
    else:
        fig.tight_layout()
        fig.savefig(os.path.join(salida, nombre))
    plt.close(fig)


def zona_mas_poblada(xy):
    """Esquina de la ventana de 70 x 70 m con más terminales de prueba a más de 120 m de la estación."""
    H2, xe, ye = np.histogram2d(xy[:, 0], xy[:, 1], bins=[np.arange(-150, 320, 35), np.arange(20, 330, 35)])
    cands = []
    for i in range(H2.shape[0] - 1):
        for j in range(H2.shape[1] - 1):
            cx, cy = xe[i + 1], ye[j + 1]
            if np.hypot(cx - GNB[0], cy - GNB[1]) > 120:
                cands.append((H2[i:i + 2, j:j + 2].sum(), xe[i], ye[j]))
    cands.sort(reverse=True)
    _, zx, zy = cands[0]
    zona = (xy[:, 0] >= zx) & (xy[:, 0] < zx + 70) & (xy[:, 1] >= zy) & (xy[:, 1] < zy + 70)
    return zx, zy, zona


# ============================================================ figuras

def fig_busqueda(R, salida):
    filas = []
    for ronda, clave in ((1, "busqueda_ronda1"), (2, "busqueda_ronda2")):
        for f in sorted(glob.glob(ruta(R, clave))):
            with open(f, encoding="utf-8") as fh:
                d = json.load(fh)
            if "best" not in d:
                continue
            filas.append(dict(ronda=ronda, id=int(re.search(r"prueba_(\d+)", os.path.basename(f)).group(1)),
                              lr=d["args"]["lr"], beta1=d["args"]["beta1"], loc=d["best"]["loc_mae_m"],
                              nmse=d.get("best_rec", d["best"])["nmse_db"]))
    if not filas:
        print("sin resultados de la búsqueda: no se dibuja cap5n_busqueda.pdf")
        return
    fig, ax = plt.subplots(1, 2, figsize=(10.6, 4.2))
    lr = np.array([f["lr"] for f in filas]); b1 = np.array([1 - f["beta1"] for f in filas])
    lo = np.array([f["loc"] for f in filas]); nm = np.array([f["nmse"] for f in filas])
    rd = np.array([f["ronda"] for f in filas])
    norm = Normalize(vmin=lo.min(), vmax=19.5)
    for r, mk in ((1, "o"), (2, "s")):
        m = rd == r
        sc = ax[0].scatter(lr[m], b1[m], c=lo[m], cmap="viridis_r", norm=norm, marker=mk, s=55, edgecolor="k", lw=0.4,
                           label=f"ronda {r}", zorder=3)
    # rangos de búsqueda de cada ronda
    ax[0].add_patch(plt.Rectangle((1e-4, 0.01), 2e-3 - 1e-4, 0.3 - 0.01, fill=False, ls="--", ec=GRAY, lw=1))
    ax[0].add_patch(plt.Rectangle((1e-3, 0.1), 6e-3 - 1e-3, 0.6 - 0.1, fill=False, ls=":", ec=GRAY, lw=1))
    for f in filas:
        if f["id"] == 7:
            ax[0].scatter([f["lr"]], [1 - f["beta1"]], s=190, facecolor="none", edgecolor=ROSE if f["ronda"] == 1 else "k",
                          lw=1.8, zorder=4, label="receta final" if f["ronda"] == 1 else "ganadora de la ronda 2")
    ax[0].set_xscale("log"); ax[0].set_yscale("log")
    ax[0].set_xlabel("tasa de aprendizaje"); ax[0].set_ylabel(r"$1-\beta_1$")
    ax[0].set_title("(a)  configuraciones sorteadas", fontsize=11)
    cb = fig.colorbar(sc, ax=ax[0]); cb.set_label("error medio en validación (m)")
    ax[0].legend(frameon=True, framealpha=0.9, fontsize=8, loc="lower right")
    estilo(ax[0])
    for r, mk, col in ((1, "o", TEAL), (2, "s", AMBER)):
        m = rd == r
        ax[1].scatter(nm[m], lo[m], marker=mk, s=40, color=col, edgecolor="k", lw=0.4, label=f"ronda {r}", zorder=3)
    ax[1].set_xlabel("NMSE en validación (dB)"); ax[1].set_ylabel("error medio en validación (m)")
    ax[1].set_title("(b)  las dos tareas a la vez", fontsize=11)
    ax[1].legend(frameon=False, fontsize=8.5, loc="upper right")
    estilo(ax[1])
    guarda(fig, salida, "cap5n_busqueda.pdf")


def fig_entrenamiento(h, salida):
    ep = np.array([x["epoch"] for x in h]) + 1
    tr = np.array([x["train_nmse_db"] for x in h]); va = np.array([x["val_nmse_db"] for x in h])
    mae = np.array([x["val_loc_mae_m"] if x["loc_on"] else np.nan for x in h])
    p90 = np.array([x["val_loc_p90_m"] if x["loc_on"] else np.nan for x in h])
    warm = int(sum(1 for x in h if not x["loc_on"]))  # épocas de calentamiento, sin posición
    fig, ax = plt.subplots(1, 2, figsize=(10.6, 3.8))
    for a in ax:
        a.axvline(warm + 0.5, color=BLUE, lw=1.1, ls="--", alpha=0.7); estilo(a); a.set_xlabel("época")
    ax[0].plot(ep, tr, color=GRAY, lw=1.6, ls="--", label="entrenamiento")
    ax[0].plot(ep, va, color=TEAL, lw=2.2, label="validación")
    ax[0].set_ylabel("NMSE (dB)"); ax[0].set_title("(a)  reconstrucción", fontsize=11)
    ax[0].legend(frameon=False, fontsize=9)
    ax[1].plot(ep, mae, color=ROSE, lw=2.2, label="media")
    ax[1].plot(ep, p90, color=ROSE, lw=1.4, ls=":", label="percentil 90")
    ax[1].set_ylabel("error de posición en validación (m)"); ax[1].set_title("(b)  posición", fontsize=11)
    ax[1].set_ylim(0, np.nanmax(p90[warm + 2:]) * 1.1); ax[1].legend(frameon=False, fontsize=9)
    guarda(fig, salida, "cap5n_entrenamiento.pdf")


def fig_frontera_peso(R, h, salida):
    """NMSE y error de posición en la época 30 de validación, para cada peso de la posición."""
    fr = []
    for w in (10, 100, 1000, 10000, 100000, 1000000):
        if w == 100:
            x = [y for y in h if y["epoch"] + 1 == 30][0]
        else:
            cu = lee(R, "peso_posicion", peso=w)["history"]
            e30 = [x for x in cu if x["epoch"] + 1 == 30]
            x = e30[0] if e30 else cu[-1]
        fr.append(dict(peso=float(w), nmse=x["val_nmse_db"], loc=x["val_loc_mae_m"]))
    fig, ax = plt.subplots(figsize=(6.2, 4.2))
    ax.plot([f["nmse"] for f in fr], [f["loc"] for f in fr], "o-", color=VIOL, lw=1.8, ms=7)
    for f in fr:
        ax.annotate(f"$10^{{{int(np.log10(f['peso']))}}}$", (f["nmse"], f["loc"]), xytext=(6, 6),
                    textcoords="offset points", fontsize=9.5)
    ax.set_xlabel("NMSE en validación (dB)"); ax.set_ylabel("error medio en validación (m)")
    estilo(ax)
    guarda(fig, salida, "cap5n_frontera_peso.pdf")


def fig_sgcs(P, RF, los, salida):
    sub = P["tasa_sub"]
    s_red = P["sgcs_completo"][sub]; s_et = RF["sgcs_etype2_sub"]
    lsub = los[sub]
    fig, ax = plt.subplots(1, 3, figsize=(12.6, 4.0))
    for i in range(2):
        cdf(ax[i], s_red[:, i], "red", TEAL, lw=2.4, z=5)
        cdf(ax[i], s_et[:, i], "eType-II", ROSE)
        ax[i].set_title(f"({'ab'[i]})  capa {i + 1}", fontsize=11); ax[i].set_xlabel("SGCS"); ax[i].set_xlim(0, 1)
        estilo(ax[i]); ax[i].legend(frameon=False, fontsize=9, loc="upper left")
    ax[0].set_ylabel("fracción de terminales")
    ax[2].scatter(s_et[~lsub, 0], s_red[~lsub, 0], s=5, color=GRAY, alpha=0.45, label="sin visión directa", rasterized=True)
    ax[2].scatter(s_et[lsub, 0], s_red[lsub, 0], s=6, color=AMBER, alpha=0.8, label="con visión directa", rasterized=True)
    ax[2].plot([0, 1], [0, 1], color="k", lw=0.8)
    ax[2].set_xlabel("SGCS del eType-II, capa 1"); ax[2].set_ylabel("SGCS de la red, capa 1")
    ax[2].set_title("(c)  terminal a terminal", fontsize=11); ax[2].set_xlim(0, 1); ax[2].set_ylim(0, 1)
    ax[2].legend(frameon=False, fontsize=8.5, loc="lower right", markerscale=2.5); estilo(ax[2])
    guarda(fig, salida, "cap5n_sgcs.pdf")


def fig_tasa_snr(rj, salida):
    bar = {}
    for b in rj["tasa_barrido"]:
        bar[(b["K"], int(b["rate_snr"]))] = {m: b[m]["tasa_agregada"] for m in ("perfecto", "aprendido", "etype2")}
    bar[(4, 20)] = {m: rj["tasa"][m]["tasa_agregada"] for m in ("perfecto", "aprendido", "etype2")}
    fig, ax = plt.subplots(1, 2, figsize=(10.6, 4.0), sharey=False)
    for i, K in enumerate((4, 6)):
        snrs = sorted(s for (k, s) in bar if k == K)
        for m, col, lab, mk in (("perfecto", GRAY, "CSI perfecta", "^"), ("aprendido", TEAL, "red", "o"),
                                ("etype2", ROSE, "eType-II", "s")):
            ax[i].plot(snrs, [bar[(K, s)][m] for s in snrs], marker=mk, color=col, lw=2, label=lab,
                       ls="--" if m == "perfecto" else "-")
        ax[i].set_title(f"({'ab'[i]})  {K} terminales a la vez", fontsize=11)
        ax[i].set_xlabel("relación señal a ruido (dB)")
        estilo(ax[i]); ax[i].legend(frameon=False, fontsize=9)
    ax[0].set_ylabel("tasa agregada (bit/s/Hz)")
    guarda(fig, salida, "cap5n_tasa_snr.pdf")


def fig_bits(R, tp, salida):
    """Tasa y error de posición frente a los bits por informe."""
    perfecta = tp["perfecto"]["tasa_agregada"]
    pts = []
    for b in (137, 253, 393, 533):
        ee = lee(R, "bits_aprendido", bits=b)
        pts.append(dict(bits=b, red=ee["tasa"]["aprendido"]["tasa_agregada"], et=ee["tasa"]["etype2"]["tasa_agregada"],
                        loc=ee["loc"]["media_m"]))
    ee = lee(R, "etype2_prueba_json")
    pts.append(dict(bits=698, red=ee["tasa"]["aprendido"]["tasa_agregada"], et=ee["tasa"]["etype2"]["tasa_agregada"],
                    loc=ee["loc"]["media_m"]))
    pocos = []
    for b in (32, 64):
        pocos.append(dict(bits=b, loc=lee(R, "bits_pocos", bits=b)["test"]["loc_mae_m"]))
    p100 = [dict(bits=698, red=tp["aprendido"]["tasa_agregada"], loc=lee(R, "final_prueba_json")["loc"]["media_m"])]
    t1024 = lee(R, "bits_peso_fijo_1024")
    p100.append(dict(bits=1024, red=t1024["tasa"]["aprendido"]["tasa_agregada"], loc=t1024["loc"]["media_m"]))
    loc1396 = lee(R, "bits_peso_fijo_1396")["test"]["loc_mae_m"]
    fuera = lee(R, "etype2_fuera_norma")

    fig, ax = plt.subplots(1, 2, figsize=(11.6, 4.3))
    ax[0].plot([p["bits"] for p in pts], [p["red"] for p in pts], "o-", color=TEAL, lw=2.2, ms=6, label="red, pesos aprendidos")
    ax[0].plot([p["bits"] for p in p100], [p["red"] for p in p100], "D-", color=VIOL, lw=2.0, ms=6, label="red, peso fijo 100")
    ax[0].plot([p["bits"] for p in pts], [p["et"] for p in pts], "s-", color=ROSE, lw=2.0, ms=6,
               label="eType-II, combinaciones de la norma")
    fq = [x for x in fuera if x["cuantiza"] and x["bits"] > 698]
    ax[0].plot([698] + [x["bits"] for x in fq], [pts[-1]["et"]] + [x["tasa"] for x in fq], "s:", color=ROSE, lw=1.4, ms=5,
               mfc="white", label="eType-II fuera de la norma")
    nc = [x for x in fuera if not x["cuantiza"] and x["bits"] > 1000][0]
    ax[0].plot([nc["bits"]], [nc["tasa"]], "*", color=ROSE, ms=12, label="eType-II sin cuantizar")
    ax[0].axhline(perfecta, color=GRAY, lw=1.1, ls="--")
    ax[0].text(1100, perfecta - 1.3, "CSI perfecta", fontsize=8.5, color=GRAY)
    ax[0].set_xscale("log"); ax[0].set_xticks([137, 253, 393, 698, 1024, 1855, 4700])
    ax[0].set_xticklabels(["137", "253", "393", "698", "1024", "1855", "4700"], fontsize=8.5); ax[0].minorticks_off()
    ax[0].set_xlabel("bits por informe"); ax[0].set_ylabel("tasa agregada (bit/s/Hz)")
    ax[0].set_title("(a)  tasa", fontsize=11); ax[0].set_ylim(26, 52); estilo(ax[0])
    ax[0].legend(frameon=False, fontsize=8, loc="upper left", bbox_to_anchor=(0.0, 0.93))
    bl = pocos + pts
    ax[1].plot([p["bits"] for p in bl], [p["loc"] for p in bl], "o-", color=TEAL, lw=2.2, ms=6, label="red, pesos aprendidos")
    ax[1].plot([p["bits"] for p in p100] + [1396], [p["loc"] for p in p100] + [loc1396], "D-", color=VIOL, lw=2.0, ms=6,
               label="red, peso fijo 100")
    ax[1].set_xscale("log"); ax[1].set_xticks([32, 64, 137, 253, 393, 698, 1396])
    ax[1].set_xticklabels(["32", "64", "137", "253", "393", "698", "1396"], fontsize=8.5); ax[1].minorticks_off()
    ax[1].set_xlabel("bits por informe"); ax[1].set_ylabel("error medio de posición (m)"); ax[1].set_ylim(0, 19)
    ax[1].set_title("(b)  posición", fontsize=11); estilo(ax[1]); ax[1].legend(frameon=False, fontsize=8.5, loc="lower left")
    guarda(fig, salida, "cap5n_bits.pdf")


def fig_posicion(R, err, ec2, ec10, salida):
    c3 = np.load(ruta(R, "clasico_tres_estaciones"))
    p3 = np.load(ruta(R, "multiestacion_posicion"))
    red3 = np.linalg.norm(p3["xy_pred"] - p3["xy_true"], axis=1)
    mr2, mr10 = c3["rxtx2|3gNB|multirtt"], c3["rxtx10|3gNB|multirtt"]
    fig, ax = plt.subplots(1, 2, figsize=(10.6, 4.4), sharey=True)
    cdf(ax[0], err, "red", TEAL, lw=2.4, z=5)
    cdf(ax[0], ec2, "E-CID, error Rx/Tx de 2 ns", ROSE, ls="--", lw=1.8)
    cdf(ax[0], ec10, "E-CID, error Rx/Tx de 10 ns", ROSE, lw=2.0)
    ax[0].set_title("(a)  una estación", fontsize=11)
    cdf(ax[1], red3, "red", TEAL, lw=2.4, z=5)
    cdf(ax[1], mr2, "Multi-RTT, error Rx/Tx de 2 ns", ROSE, ls="--", lw=1.8)
    cdf(ax[1], mr10, "Multi-RTT, error Rx/Tx de 10 ns", ROSE, lw=2.0)
    ax[1].set_title("(b)  tres estaciones", fontsize=11)
    for a in ax:
        a.set_xlim(0, 60); rejilla_pct(a, 60); estilo(a); a.set_xlabel("error de posición (m)")
        a.legend(frameon=False, fontsize=8.5, loc="lower right")
    ax[0].set_ylabel("fracción de terminales")
    guarda(fig, salida, "cap5n_posicion.pdf")


def fig_por_tipo(err, ec2, los, direct, indoor, salida):
    """Error mediano y percentil 90 por tipo de terminal."""
    grupos = [("con visión\ndirecta", los), ("sin visión,\ncon camino\nrecto", ~los & direct),
              ("sin camino\nrecto", ~direct), ("exterior", ~indoor), ("interior", indoor)]
    fig, ax = plt.subplots(figsize=(9.6, 4.2))
    x0 = np.arange(len(grupos))
    for j, (e_, col, lab) in enumerate(((err, TEAL, "red"), (ec2, ROSE, "E-CID, 2 ns"))):
        med = [np.median(e_[m]) for _, m in grupos]; q90 = [np.percentile(e_[m], 90) for _, m in grupos]
        ax.bar(x0 + (j - 0.5) * 0.36, med, 0.34, color=col, label=f"{lab}, mediana")
        ax.scatter(x0 + (j - 0.5) * 0.36, q90, marker="_", s=260, color="k", lw=2, zorder=4,
                   label="percentil 90" if j == 0 else None)
    ax.set_xticks(x0); ax.set_xticklabels([g + chr(10) + "(" + f"{100 * m.mean():.0f}" + " %)" for g, m in grupos], fontsize=9)
    ax.set_ylabel("error de posición (m)"); ax.set_ylim(0, None); estilo(ax); ax.legend(frameon=False, fontsize=9)
    guarda(fig, salida, "cap5n_por_tipo.pdf")


def fig_distancia_estacion(err, ec2, los, dist, salida):
    bins = np.arange(25, 325, 25)
    fila_d = []
    for a_, b_ in zip(bins[:-1], bins[1:]):
        m = (dist >= a_) & (dist < b_)
        if m.sum() < 200:
            continue
        fila_d.append(dict(desde=float(a_), hasta=float(b_), red_p50=float(np.median(err[m])),
                           red_p90=float(np.percentile(err[m], 90)), ecid2_p50=float(np.median(ec2[m])),
                           ecid2_p90=float(np.percentile(ec2[m], 90)), frac_los=float(los[m].mean())))
    fig, ax = plt.subplots(figsize=(7.4, 4.2))
    xc = [(f["desde"] + f["hasta"]) / 2 for f in fila_d]
    ax.plot(xc, [f["red_p50"] for f in fila_d], "o-", color=TEAL, lw=2.2, label="red, mediana")
    ax.plot(xc, [f["red_p90"] for f in fila_d], "o:", color=TEAL, lw=1.4, label="red, percentil 90")
    ax.plot(xc, [f["ecid2_p50"] for f in fila_d], "s-", color=ROSE, lw=2.0, label="E-CID 2 ns, mediana")
    ax.plot(xc, [f["ecid2_p90"] for f in fila_d], "s:", color=ROSE, lw=1.4, label="E-CID 2 ns, percentil 90")
    ax2 = ax.twinx(); ax2.bar(xc, [f["frac_los"] for f in fila_d], 22, color=AMBER, alpha=0.18, zorder=0)
    ax2.set_ylabel("fracción con visión directa", color=AMBER); ax2.set_ylim(0, 1.05); ax2.spines[["top"]].set_visible(False)
    ax.set_zorder(ax2.get_zorder() + 1); ax.patch.set_visible(False)
    ax.set_xlabel("distancia horizontal a la estación (m)"); ax.set_ylabel("error de posición (m)")
    ax.set_yscale("log"); estilo(ax); ax.legend(frameon=False, fontsize=8.5, loc="upper right")
    guarda(fig, salida, "cap5n_distancia_estacion.pdf")


def fig_mapa_error(xy, err, ec2, salida):
    fig, ax = plt.subplots(1, 3, figsize=(13.4, 4.6), sharex=True, sharey=True)
    nrm = LogNorm(vmin=1, vmax=100)
    for a, e_, t_ in ((ax[0], err, "(a)  red"), (ax[1], ec2, "(b)  E-CID, error Rx/Tx de 2 ns")):
        o = np.argsort(e_)
        sc = a.scatter(xy[o, 0], xy[o, 1], c=np.clip(e_[o], 1, 100), s=0.6, cmap="magma_r", norm=nrm, rasterized=True)
        a.set_title(t_, fontsize=11)
    dif = err - ec2
    o = np.argsort(np.abs(dif))
    sc2 = ax[2].scatter(xy[o, 0], xy[o, 1], c=np.clip(dif[o], -30, 30), s=0.6, cmap="RdBu_r", vmin=-30, vmax=30, rasterized=True)
    ax[2].set_title("(c)  red menos E-CID", fontsize=11)
    for a in ax:
        a.plot(*GNB, "^", color="k", ms=9, mfc=AMBER); a.set_aspect("equal"); a.set_xlabel("x (m)")
        a.spines[["top", "right"]].set_visible(False)
    ax[0].set_ylabel("y (m)")
    cb = fig.colorbar(sc, ax=ax[:2], orientation="horizontal", fraction=0.06, pad=0.16, aspect=40)
    cb.set_label("error de posición (m)")
    cb2 = fig.colorbar(sc2, ax=ax[2], orientation="horizontal", fraction=0.06, pad=0.16, aspect=20)
    cb2.set_label("error de la red menos error de E-CID (m)")
    guarda(fig, salida, "cap5n_mapa_error.pdf", ajustado=True)


def fig_flechas(xy, xyh, err, zx, zy, zona, salida):
    """Los 100 peores terminales y una zona con el error de cada terminal."""
    peores = np.argsort(-err)[:400]
    fig, ax = plt.subplots(1, 2, figsize=(11.6, 5.4))
    oo = np.argsort(err)
    ax[0].scatter(xy[oo, 0], xy[oo, 1], c=np.clip(err[oo], 1, 100), s=0.5, cmap="Greys", norm=LogNorm(1, 300), alpha=0.5,
                  rasterized=True)
    for k in peores[:100]:
        ax[0].annotate("", xy=xyh[k], xytext=xy[k], arrowprops=dict(arrowstyle="->", color=ROSE, lw=0.8, alpha=0.8))
    ax[0].plot(*GNB, "^", color="k", ms=9, mfc=AMBER)
    ax[0].add_patch(plt.Rectangle((zx, zy), 70, 70, fill=False, ec=BLUE, lw=1.5))
    ax[0].set_title("(a)  los 100 peores terminales", fontsize=11); ax[0].set_aspect("equal")
    ax[0].set_xlabel("x (m)"); ax[0].set_ylabel("y (m)")
    zi = np.where(zona)[0]
    rng = np.random.default_rng(0)
    mues = rng.choice(zi, size=min(220, zi.size), replace=False)
    ax[1].scatter(xy[zi, 0], xy[zi, 1], s=2, color=GRAY, alpha=0.35, rasterized=True)
    for k in mues:
        ax[1].annotate("", xy=xyh[k], xytext=xy[k], arrowprops=dict(arrowstyle="-", color=TEAL, lw=0.7, alpha=0.8))
    ax[1].scatter(xyh[mues, 0], xyh[mues, 1], s=4, color=TEAL, zorder=3)
    ax[1].set_xlim(zx - 10, zx + 80); ax[1].set_ylim(zy - 10, zy + 80); ax[1].set_aspect("equal")
    ax[1].set_title("(b)  zona marcada en (a)", fontsize=11); ax[1].set_xlabel("x (m)")
    for a in ax:
        a.spines[["top", "right"]].set_visible(False)
    guarda(fig, salida, "cap5n_flechas.pdf")


def fig_codigo(P, xy, err, dist, rng, salida):
    """Palabra código en dos componentes principales y regresión lineal de la posición desde ella."""
    z = P["z"].astype(float) / 3.0
    zc = z - z.mean(0)
    _, _, Vt = np.linalg.svd(zc[::4], full_matrices=False)
    pc = zc @ Vt[:2].T
    perm = rng.permutation(z.shape[0]); a_i, b_i = perm[: z.shape[0] // 2], perm[z.shape[0] // 2:]
    A = np.c_[z, np.ones(z.shape[0])]
    coef, *_ = np.linalg.lstsq(A[a_i], xy[a_i], rcond=None)
    e_lin = np.linalg.norm(A[b_i] @ coef - xy[b_i], axis=1)
    angle = np.degrees(np.arctan2(xy[:, 1] - GNB[1], xy[:, 0] - GNB[0]))
    fig, ax = plt.subplots(1, 3, figsize=(13.4, 4.3))
    sel = rng.choice(z.shape[0], 20000, replace=False)
    for a, v, lab, cm in ((ax[0], dist[sel], "distancia a la estación (m)", "viridis"),
                          (ax[1], angle[sel], "acimut desde la estación (grados)", "plasma")):
        sc = a.scatter(pc[sel, 0], pc[sel, 1], c=v, s=1.2, cmap=cm, rasterized=True)
        cb = fig.colorbar(sc, ax=a, fraction=0.046, pad=0.02); cb.set_label(lab, fontsize=9)
        a.set_xlabel("componente principal 1"); a.set_ylabel("componente principal 2"); estilo(a)
    ax[0].set_title("(a)  coloreado por distancia", fontsize=11); ax[1].set_title("(b)  coloreado por acimut", fontsize=11)
    cdf(ax[2], err[b_i], "cabeza de posición", TEAL, lw=2.4)
    cdf(ax[2], e_lin, "regresión lineal desde el código", AMBER, lw=2.0)
    ax[2].set_xlim(0, 80); ax[2].set_xlabel("error de posición (m)"); ax[2].set_ylabel("fracción de terminales")
    ax[2].set_title("(c)  posición desde el código", fontsize=11); estilo(ax[2])
    ax[2].legend(frameon=False, fontsize=8.5, loc="lower right")
    guarda(fig, salida, "cap5n_codigo.pdf")


def fig_incertidumbre(R, P, xy, xyh, zx, zy, zona, rng, salida):
    """Calibración de la incertidumbre, mapa de la incertidumbre declarada e intervalos del 90 % en una zona."""
    cj = lee(R, "incertidumbre")
    fig, ax = plt.subplots(1, 3, figsize=(13.8, 4.4), gridspec_kw=dict(width_ratios=[1, 1.15, 1]))
    ax[0].plot([0, 1], [0, 1], color=GRAY, lw=1.2, ls="--", label="calibración perfecta")
    for clave, sub_, col, lab, ls in (("un_modelo", "prueba_sin", TEAL, "un modelo", "-"),
                                      ("un_modelo", "prueba_con_factor", TEAL, "un modelo, con factor", ":"),
                                      ("cinco_semillas", "prueba_sin", VIOL, "cinco semillas", "-"),
                                      ("cinco_semillas", "prueba_con_factor", VIOL, "cinco semillas, con factor", ":")):
        cob = cj[clave][sub_]["cobertura"]
        nom = np.array([cob[k]["nominal"] for k in cob]); emp = np.array([(cob[k]["x"] + cob[k]["y"]) / 2 for k in cob])
        o = np.argsort(nom); ax[0].plot(nom[o], emp[o], "o" + ls, color=col, lw=2, ms=3.5, label=lab)
    ax[0].set_xlabel("cobertura nominal"); ax[0].set_ylabel("fracción de errores dentro del intervalo")
    ax[0].set_xlim(0, 1); ax[0].set_ylim(0, 1); estilo(ax[0]); ax[0].legend(frameon=False, fontsize=8, loc="upper left")
    ax[0].set_title("(a)  calibración", fontsize=11)
    # la desviación declarada se multiplica por el factor de calibración de la validación
    sg = P["sigma_m"].astype(float) * cj["un_modelo"]["factor"]
    srad = np.sqrt((sg ** 2).sum(1))
    o = np.argsort(srad)
    sc = ax[1].scatter(xy[o, 0], xy[o, 1], c=np.clip(srad[o], 1, 100), s=0.6, cmap="magma_r", norm=LogNorm(1, 100), rasterized=True)
    ax[1].plot(*GNB, "^", color="k", ms=9, mfc=AMBER)
    ax[1].add_patch(plt.Rectangle((zx, zy), 70, 70, fill=False, ec=BLUE, lw=1.5))
    cb = fig.colorbar(sc, ax=ax[1], fraction=0.046, pad=0.02); cb.set_label("incertidumbre declarada con factor (m)", fontsize=9)
    ax[1].set_aspect("equal"); ax[1].set_xlabel("x (m)"); ax[1].set_ylabel("y (m)")
    ax[1].set_title("(b)  incertidumbre en la ciudad", fontsize=11)
    ax[1].spines[["top", "right"]].set_visible(False)
    mz = np.where(zona)[0]
    pick = rng.choice(mz, 14, replace=False)
    ax[2].scatter(xy[mz, 0], xy[mz, 1], s=2, color=GRAY, alpha=0.25, rasterized=True)
    for k in pick:
        dentro = abs(xyh[k, 0] - xy[k, 0]) <= Q90 * sg[k, 0] and abs(xyh[k, 1] - xy[k, 1]) <= Q90 * sg[k, 1]
        col = TEAL if dentro else ROSE
        ax[2].add_patch(plt.Rectangle((xyh[k, 0] - Q90 * sg[k, 0], xyh[k, 1] - Q90 * sg[k, 1]), 2 * Q90 * sg[k, 0],
                                      2 * Q90 * sg[k, 1], fill=False, ec=col, lw=1.0))
        ax[2].plot([xy[k, 0], xyh[k, 0]], [xy[k, 1], xyh[k, 1]], color=col, lw=0.8)
        ax[2].plot(*xy[k], "o", color="k", ms=3)
        ax[2].plot(*xyh[k], "x", color=col, ms=5)
    ax[2].set_xlim(zx - 25, zx + 95); ax[2].set_ylim(zy - 25, zy + 95); ax[2].set_aspect("equal")
    ax[2].set_xlabel("x (m)"); ax[2].set_title("(c)  intervalos del 90 %, zona de (b)", fontsize=11)
    ax[2].spines[["top", "right"]].set_visible(False)
    guarda(fig, salida, "cap5n_incertidumbre.pdf")


def fig_datos(R, salida):
    """Posición y reconstrucción frente al número de terminales de entrenamiento, con partición geográfica y aleatoria."""
    datos = {}
    for part in ("geografico", "aleatorio"):
        datos[part] = []
        for n in (13500, 27000, 54000, 108772, "todos"):
            d = lee(R, "datos_entrenamiento", particion=part, n=n)
            datos[part].append(dict(n=d["tamanos"]["entrenamiento"], nmse=d["test"]["nmse_db"], media=d["test"]["loc_mae_m"]))
    fig, ax = plt.subplots(1, 2, figsize=(10.6, 4.0))
    for part, col, lab in (("geografico", TEAL, "partición geográfica"), ("aleatorio", AMBER, "partición aleatoria")):
        d = datos[part]
        ax[0].plot([x["n"] for x in d], [x["media"] for x in d], "o-", color=col, lw=2.2, ms=6, label=lab)
        ax[1].plot([x["n"] for x in d], [x["nmse"] for x in d], "o-", color=col, lw=2.2, ms=6, label=lab)
    for a in ax:
        a.set_xscale("log"); a.minorticks_off(); a.set_xlabel("terminales de entrenamiento"); estilo(a)
        a.set_xticks([13500, 27000, 54000, 108772, 216380, 283141])
        a.set_xticklabels(["13,5 k", "27 k", "54 k", "109 k", "216 k", "283 k"], fontsize=8)
    ax[0].set_ylabel("error medio de posición (m)"); ax[0].set_ylim(0, None); ax[0].legend(frameon=False, fontsize=9)
    ax[1].set_ylabel("NMSE (dB)"); ax[0].set_title("(a)  posición", fontsize=11); ax[1].set_title("(b)  reconstrucción", fontsize=11)
    guarda(fig, salida, "cap5n_datos.pdf")


def fig_error_distancia(R, salida):
    """Mediana del error frente a la distancia al terminal de entrenamiento más próximo, por pliegue."""
    fig, ax = plt.subplots(figsize=(6.6, 4.2))
    for k in range(5):
        ed = lee(R, "distancia_entrenamiento", k=k)["error_frente_a_distancia"]
        x = [(b["desde_m"] + b["hasta_m"]) / 2 for b in ed if b["n"] >= 500]
        y = [b["p50_m"] for b in ed if b["n"] >= 500]
        ax.plot(x, y, "o-", lw=1.6, ms=4, color=plt.cm.viridis(k / 5), label=f"pliegue {k}")
    ax.set_xlabel("distancia al terminal de entrenamiento más próximo (m)")
    ax.set_ylabel("mediana del error de posición (m)")
    estilo(ax); ax.legend(frameon=False, fontsize=8.5, loc="upper left")
    guarda(fig, salida, "cap5n_error_distancia.pdf")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--resultados", default="src/results", help="carpeta raíz de los resultados (rutas de RESULTADOS)")
    ap.add_argument("--salida", default="figuras", help="carpeta donde se escriben los PDF")
    a = ap.parse_args()
    R, salida = a.resultados, a.salida
    os.makedirs(salida, exist_ok=True)
    plt.rcParams.update({"font.size": 11, "pdf.fonttype": 42})

    # datos por terminal del modelo final, la referencia eType-II y E-CID (partición geográfica, pliegue 0, prueba)
    P = np.load(ruta(R, "final_prueba_npz"))
    RF = np.load(ruta(R, "etype2_prueba_npz"))
    CL = np.load(ruta(R, "clasico_una_estacion"))
    assert (P["idx"] == RF["idx"]).all() and np.abs(CL["_te_xy"] - P["xy"]).max() < 1e-3
    xy, xyh, err = P["xy"].astype(float), P["xy_hat"].astype(float), P["err_m"].astype(float)
    los, indoor, direct = P["los"].astype(bool), P["indoor"].astype(bool), P["direct"].astype(bool)
    ec2, ec10 = CL["rxtx2|1gNB|ecid"].astype(float), CL["rxtx10|1gNB|ecid"].astype(float)
    dist = np.linalg.norm(xy - GNB, axis=1)
    h = lee(R, "final_entrenamiento")["history"]
    tp = lee(R, "final_prueba_json")["tasa"]

    fig_busqueda(R, salida)
    fig_entrenamiento(h, salida)
    fig_frontera_peso(R, h, salida)
    fig_sgcs(P, RF, los, salida)
    fig_tasa_snr(lee(R, "etype2_prueba_json"), salida)
    fig_bits(R, tp, salida)
    fig_posicion(R, err, ec2, ec10, salida)
    fig_por_tipo(err, ec2, los, direct, indoor, salida)
    fig_distancia_estacion(err, ec2, los, dist, salida)
    fig_mapa_error(xy, err, ec2, salida)
    zx, zy, zona = zona_mas_poblada(xy)
    fig_flechas(xy, xyh, err, zx, zy, zona, salida)
    rng = np.random.default_rng(1)  # lo comparten la figura del código y la de incertidumbre
    fig_codigo(P, xy, err, dist, rng, salida)
    fig_incertidumbre(R, P, xy, xyh, zx, zy, zona, rng, salida)
    fig_datos(R, salida)
    fig_error_distancia(R, salida)


if __name__ == "__main__":
    main()
