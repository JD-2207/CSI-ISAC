"""Diagramas de radiación del panel de la estación (figura meto_diagramas_radiacion.pdf).

  (a) elevación: una antena (TR 38.901 Tabla 7.3-1, corte vertical) y un puerto de CSI-RS (4 antenas
      verticales con pesos iguales).
  (b) acimut: una antena (corte horizontal; un puerto es una sola columna, así que su diagrama de
      acimut es el de la antena).

Las curvas son potencia relativa en dB (sin los 8 dBi de la antena) y el factor de array está
normalizado. Geometría de la estación: mástil de 3 m sobre un tejado de 26 m, inclinación mecánica
de 10 grados, sector de 120 grados entre 30 y 300 m y antenas a lambda/2 en las dos direcciones.

Con --data_dir se superpone la ganancia medida en el conjunto: mediana y cuartiles de la RSRP más la
pérdida en espacio libre, de los terminales de exterior con visión directa con la estación 0, desplazada
para coincidir con el diagrama del puerto en el lóbulo principal.

Desde la raíz del repositorio:
  python figuras/cap4/diagramas_radiacion.py --data_dir src/data/<conjunto> --salida figuras_salida
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src"))
from loading import P_RE_DBM  # noqa: E402

GRAY, BLUE, INK = "#6b7280", "#2563eb", "#1f2937"

H_GNB, TILT = 29.0, 10.0          # m (tejado de 26 m + mástil de 3 m), grados bajo el horizonte
R_MIN, R_MAX = 30.0, 300.0        # radios del sector, m
HALF_SECTOR = 60.0                # grados a cada lado del eje
FLOOR = -30.0                     # dB, suelo de las curvas (A_max = SLA_V = 30 dB)
FC, C0 = 3.5e9, 299792458.0


def antenna_db(off_axis_deg):
    """TR 38.901 Tabla 7.3-1, un corte: -min(12 (x / 65)^2, 30) dB."""
    return -np.minimum(12.0 * (np.asarray(off_axis_deg) / 65.0) ** 2, 30.0)


def af_db(n, u, spacing=0.5):
    """Factor de array normalizado de n antenas en fase, en dB, con u = sin(angulo) - sin(apuntamiento)."""
    x = np.pi * spacing * np.asarray(u)
    num, den = np.sin(n * x), n * np.sin(x)
    r = np.ones_like(x)
    ok = np.abs(den) > 1e-12
    r[ok] = np.abs(num[ok] / den[ok])
    return 20.0 * np.log10(np.maximum(r, 1e-6))


def fspl_db(d):
    """Pérdida en espacio libre a la distancia d (m)."""
    return 20 * np.log10(4 * np.pi * d * FC / C0)


def af4_db(th):
    """Factor de array de 4 antenas a lambda/2 en fase (grados respecto al eje)."""
    x = np.pi / 2 * np.sin(np.deg2rad(th))
    num, den = np.abs(np.sin(4 * x)), 4 * np.abs(np.sin(x))
    af = np.where(den < 1e-9, 1.0, num / np.maximum(den, 1e-12))
    return 20 * np.log10(np.maximum(af, 1e-6))


def ganancia_medida(data_dir, cada=10):
    """Ganancia de los diagramas medida en el conjunto, relativa a su máximo: mediana y cuartiles por
    intervalo de ángulo bajo el horizonte (terminales a menos de 20 grados del eje en acimut) y de
    ángulo respecto al eje (terminales a más de 100 m). Solo exterior con visión directa con la
    estación 0 y RSRP > -140 dBm; un shard de cada `cada`."""
    from loading import lista_shards
    meta = json.load(open(os.path.join(data_dir, "meta.json")))
    g = np.asarray(meta["gnb_pos"])
    az0 = meta["gnb_azimuth_deg"]
    hue = meta.get("ue_height", 1.5)
    xy, los, ind, pot = [], [], [], []
    for f in lista_shards(data_dir)[::cada]:
        with np.load(f) as z:
            H = z["H"][:, :, 0]                                    # (m, n_rx, 32, 273), estación 0
            pot.append((np.abs(H) ** 2).sum(-1).mean((1, 2)))
            xy.append(z["xy"])
            los.append(z["los"][:, 0])
            ind.append(z["indoor"])
    xy, los, ind, pot = map(np.concatenate, (xy, los, ind, pot))
    rsrp = P_RE_DBM + 10 * np.log10(np.maximum(pot.astype(np.float64), 1e-300))
    d2 = np.hypot(xy[:, 0] - g[0], xy[:, 1] - g[1])
    d3 = np.hypot(d2, g[2] - hue)
    elev = np.degrees(np.arctan2(g[2] - hue, d2))                  # bajo el horizonte
    phi = (np.degrees(np.arctan2(xy[:, 1] - g[1], xy[:, 0] - g[0])) - az0 + 180) % 360 - 180
    sel = los & ~ind & (rsrp > -140)
    comp = rsrp + fspl_db(d3)                                      # ganancia de los diagramas, en dB
    print(f"terminales {len(xy)}, de exterior con visión directa {sel.sum()}")

    def mediana_por(x, m, bordes):
        c, med, q1, q3 = [], [], [], []
        for a, b in zip(bordes[:-1], bordes[1:]):
            k = m & (x >= a) & (x < b)
            if k.sum() >= 20:
                v = comp[k]
                c.append((a + b) / 2)
                med.append(np.median(v))
                q1.append(np.percentile(v, 25))
                q3.append(np.percentile(v, 75))
        return [np.asarray(t) for t in (c, med, q1, q3)]

    ea = mediana_por(elev, sel & (np.abs(phi) < 20), np.arange(4, 46, 2))
    ab = mediana_por(phi, sel & (d2 > 100), np.arange(-64, 66, 8))
    ref = max(ea[1].max(), ab[1].max())
    return {k: {"centro": v[0], "mediana_rel": v[1] - ref, "q1_rel": v[2] - ref, "q3_rel": v[3] - ref}
            for k, v in (("elev", ea), ("acimut", ab))}


def estilo(ax, xlim, xticks, xlabel, shade, ylabel=True):
    ax.axvspan(*shade, color="#f3f4f6", zorder=0)
    ax.axhline(-3, color=GRAY, ls=(0, (4, 3)), lw=1)
    ax.text(xlim[0] + 0.01 * (xlim[1] - xlim[0]), -3.4, "−3 dB", color=GRAY, fontsize=9, ha="left", va="top")
    ax.set_xlim(*xlim)
    ax.set_ylim(FLOOR, 1)
    ax.set_xticks(xticks)
    ax.set_xticklabels([f"{v}°".replace("-", "−") for v in xticks])
    ax.set_yticks([0, -10, -20, -30])
    ax.set_xlabel(xlabel)
    if ylabel:                                   # el eje vertical es común a los dos paneles
        ax.set_yticklabels(["0", "−10", "−20", "−30"])
        ax.set_ylabel("diagrama relativo  (dB)")
    else:
        ax.tick_params(labelleft=False)
    ax.grid(axis="y", color="#e5e7eb", lw=0.6)
    ax.spines[["top", "right"]].set_visible(False)


def puntos_medidos(ax, e, x_teo, y_teo, semiancho):
    """Puntos medidos (mediana y cuartiles) desplazados para coincidir con el diagrama en su lóbulo principal."""
    c, m = np.asarray(e["centro"]), np.asarray(e["mediana_rel"])
    k = semiancho(c)
    off = np.mean(np.interp(c, x_teo, y_teo)[k] - m[k])
    ax.errorbar(c, m + off, yerr=[m - np.asarray(e["q1_rel"]), np.asarray(e["q3_rel"]) - m],
                fmt="o", ms=4.5, color=INK, ecolor=INK, elinewidth=1.1, capsize=0, zorder=5)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default=None, help="conjunto del que sale la ganancia medida; sin él, solo la teoría")
    ap.add_argument("--cada", type=int, default=10, help="un shard de cada N para la ganancia medida")
    ap.add_argument("--salida", default="figuras_salida")
    args = ap.parse_args()
    med = ganancia_medida(args.data_dir, args.cada) if args.data_dir else None

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    plt.rcParams.update({"font.size": 10, "pdf.fonttype": 42})

    fig, ax = plt.subplots(1, 2, figsize=(10.4, 5.0), sharey=True)

    # (a) elevación: ángulo bajo el horizonte
    near = np.degrees(np.arctan(H_GNB / R_MIN))
    far = np.degrees(np.arctan(H_GNB / R_MAX))
    dep = np.linspace(-20, 50, 1401)
    u = np.sin(np.radians(dep - TILT))                 # respecto a la normal del panel inclinado
    ant = np.maximum(antenna_db(dep - TILT), FLOOR)
    port = np.maximum(ant + af_db(4, u), FLOOR)

    a = ax[0]
    estilo(a, (-20, 50), range(-20, 51, 10), "ángulo bajo el horizonte", (far, near))
    a.plot(dep, ant, color=GRAY, ls=(0, (5, 4)), lw=1.4)
    a.plot(dep, port, color=BLUE, lw=2)
    a.axvline(TILT, color=INK, ls=":", lw=0.9)
    a.text(TILT + 0.8, FLOOR + 1, f"{TILT:.0f}°", fontsize=9, color=INK)
    edge3db = TILT + 26.3 / 2                          # extremo más inclinado del haz del puerto
    for dist, ang in ((R_MAX, far), (H_GNB / np.tan(np.radians(edge3db)), edge3db), (R_MIN, near)):
        a.annotate(f"{dist:.0f} m", (ang, 1), xytext=(0, 3), textcoords="offset points",
                   ha="center", va="bottom", fontsize=9, annotation_clip=False)
        a.plot([ang, ang], [0.2, 1], color=INK, lw=0.9, clip_on=False)
    if med is not None:
        puntos_medidos(a, med["elev"], dep, port, lambda c: np.abs(c - TILT) < 13.15)   # lóbulo principal del puerto
    a.set_title("(a)  elevación", fontsize=11, pad=16)

    # (b) acimut: ángulo respecto al eje del sector
    az = np.linspace(-90, 90, 1801)
    ant_h = np.maximum(antenna_db(az), FLOOR)
    b = ax[1]
    estilo(b, (-90, 90), range(-90, 91, 30), "ángulo respecto al eje del sector",
           (-HALF_SECTOR, HALF_SECTOR), ylabel=False)
    b.plot(az, ant_h, color=BLUE, lw=2)                    # puerto = una columna
    b.plot(az, ant_h, color=GRAY, ls=(0, (5, 4)), lw=1.4)
    if med is not None:
        puntos_medidos(b, med["acimut"], az, ant_h, lambda c: np.abs(c) < 32.5)         # lóbulo principal de la antena
    b.set_title("(b)  acimut", fontsize=11, pad=16)

    # leyenda común
    h = [Line2D([], [], color=GRAY, ls=(0, (5, 4)), lw=1.4),
         Line2D([], [], color=BLUE, lw=2)]
    nombres = [r"$A(\psi)$", r"$G_{\mathrm{puerto}}(\psi)$"]
    if med is not None:
        h.append(Line2D([], [], ls="", marker="o", ms=4, color=INK))
        nombres.append("medido")
    fig.legend(h, nombres, loc="lower center", ncol=len(h), frameon=False,
               bbox_to_anchor=(0.5, -0.02), fontsize=12, handlelength=3, columnspacing=2.5)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.subplots_adjust(wspace=0.1)

    os.makedirs(args.salida, exist_ok=True)
    out = os.path.join(args.salida, "meto_diagramas_radiacion.pdf")
    fig.savefig(out, bbox_inches="tight")
    print(out)


if __name__ == "__main__":
    main()
