"""Caminos del trazador frente a los taps de retardo de tres terminales de ejemplo (figura
meto_cir_taps.pdf).

Vuelve a trazar los tres terminales de ejemplo (los que guarda csi_los_nlos.py) con el trazado exacto
del conjunto: se busca la semilla del tramo y el lote de 8 terminales en que se sorteó la posición y se
traza ese lote con la misma semilla y las 3 estaciones. En cada terminal dibuja

  * cada camino como un palo en su retardo tau_i - tau_0 (primera llegada en 0), con altura su potencia
    sumada sobre las 128 antenas de la estación y los 2 puertos del terminal;
  * los 273 taps de la rejilla de pilotos que guarda el conjunto para la estación 0 (32 puertos), uno
    cada 1/B = 10,17 ns con B = 273 x 360 kHz. Los de índice alto son la precola (retardo negativo).

Ambos en dB respecto al tap más fuerte. Los taps fuera de la ventana de la red se marcan aparte.
Necesita Sionna, una GPU con OptiX y los conjuntos crudos de 128 antenas, que traen la lista de
semillas de cada tramo (semillas_tramos.txt).

Desde la raíz del repositorio:
  python figuras/cap4/cir_taps.py --data_dir src/data/<conjunto> --salida figuras_salida
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src"))
from estimation import N_RB, SCS  # noqa: E402
from loading import estacion0  # noqa: E402

GRUPOS = (("LOS", "Con visión directa"),
          ("NLOS_directo", "Sin visión directa, camino recto atenuado"),
          ("NLOS_reflexiones", "Sin visión directa, solo reflexiones"))


def busca_lote(xy, crudos, por_intentos=48000):
    """Semilla del tramo, posiciones del lote de 8 terminales y posición en el lote del terminal en
    `xy`, repitiendo el sorteo de posiciones de la generación en cada tramo de `crudos`."""
    from tracing import config_munich
    cfg = config_munich(3, seed=0)
    az0, half = np.deg2rad(cfg.gnb_azimuth_deg), np.deg2rad(cfg.sector_span_deg / 2)
    for d in crudos:
        for s in open(os.path.join(d, "semillas_tramos.txt")).read().split():
            rng = np.random.default_rng(int(s))
            for _ in range(por_intentos // cfg.batch_size):
                az = rng.uniform(az0 - half, az0 + half, size=cfg.batch_size)
                r = np.sqrt(rng.uniform(cfg.sector_r_min ** 2, cfg.sector_r_max ** 2, size=cfg.batch_size))
                x = cfg.gnb_pos[0] + r * np.cos(az)
                y = cfg.gnb_pos[1] + r * np.sin(az)
                j = np.nonzero((np.abs(x - xy[0]) < 1e-3) & (np.abs(y - xy[1]) < 1e-3))[0]
                if len(j):
                    return int(s), np.stack([x, y], 1), int(j[0])
    raise RuntimeError(f"la posición {xy} no está en ningún tramo de {crudos}")


def traza_lote(seed, lote_xy, j):
    """Traza el lote con la configuración del conjunto y devuelve, del terminal j y la estación 0, los
    taps (rx_ant, 128, 273), las amplitudes (rx_ant, 128, caminos) y los retardos de los caminos."""
    from sionna.rt import Receiver
    from tracing import config_munich, build_scene, _taps_pilotos, SAMPLES_PER_SRC
    cfg = config_munich(3, seed=seed)
    scene, solver = build_scene(cfg)
    bbox = scene.mi_scene.bbox()
    lo = np.array([bbox.min.x, bbox.min.y])
    hi = np.array([bbox.max.x, bbox.max.y])
    lote_xy = np.clip(lote_xy, lo, hi).astype(np.float32)
    for i, (x, y) in enumerate(lote_xy):
        scene.add(Receiver(f"rx{i}", position=[float(x), float(y), cfg.ue_height]))
    p = solver(scene, max_depth=cfg.max_depth, los=True, specular_reflection=True,
               diffuse_reflection=True, refraction=cfg.refraction, diffraction=cfg.diffraction,
               edge_diffraction=False, diffraction_lit_region=True, samples_per_src=SAMPLES_PER_SRC,
               synthetic_array=True, seed=cfg.seed)
    H = _taps_pilotos(p)[j, :, 0, :, 0, :]
    a_re, a_im = p.a
    a = (np.asarray(a_re) + 1j * np.asarray(a_im))[j, :, 0]
    tau = np.asarray(p.tau)
    tau = tau.reshape(tau.shape[0], -1, tau.shape[-1])[j, 0] if tau.ndim > 2 else tau[j]
    return H, a, np.asarray(tau).reshape(-1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="data/rt_munich_dualpol_32p_r2_3gnb_273t_pil_400000ue")
    ap.add_argument("--crudos", default=None,
                    help="carpeta de los conjuntos crudos de 128 antenas; por defecto, la de data_dir")
    ap.add_argument("--ejemplo", default=None, help="ejemplo_los_nlos.json; por defecto, el de --salida")
    ap.add_argument("--ventana", type=int, default=64, help="taps de la entrada de la red")
    ap.add_argument("--eje", type=float, nargs=2, default=(-1000.0, 1200.0), metavar=("INI", "FIN"),
                    help="intervalo de retardo del eje (ns)")
    ap.add_argument("--salida", default="figuras_salida")
    args = ap.parse_args()

    ej = json.load(open(args.ejemplo or os.path.join(args.salida, "ejemplo_los_nlos.json")))
    meta = json.load(open(os.path.join(args.data_dir, "meta.json")))
    base = args.crudos or os.path.dirname(os.path.abspath(args.data_dir))
    crudos = [os.path.join(base, os.path.basename(p["conjunto"].replace("\\", "/"))) for p in meta["partes"]]
    B, W = N_RB * 12 * SCS, args.ventana

    res, curvas = {}, []
    for tag, _ in GRUPOS:
        e = ej[tag]
        z = np.load(os.path.join(args.data_dir, e["shard"]))
        x, y = (float(v) for v in z["xy"][e["idx"]])
        seed, lote, j = busca_lote(np.array([x, y]), crudos)
        H, a, tau = traza_lote(seed, lote, j)

        pa = (np.abs(a) ** 2).sum(axis=(0, 1))
        ok = (tau >= 0) & (pa > 0)
        tau, pa = tau[ok] - tau[ok].min(), pa[ok]
        pt = (np.abs(H) ** 2).sum(axis=(0, 1))
        fW = float(pt[:W].sum() / pt.sum())
        # los mismos taps tal como los guarda el conjunto (32 puertos, estación 0)
        Hs = estacion0(z["H"][e["idx"]:e["idx"] + 1])[0]
        ps = (np.abs(Hs) ** 2).sum(axis=(0, 1))
        fW_s = float(ps[:W].sum() / ps.sum())
        print(f"{tag:16s} conjunto guardado: energía en {W} de {Hs.shape[-1]} taps = {100 * fW_s:.2f} %  "
              f"tap más fuerte = {int(ps.argmax())}")
        print(f"{tag:16s} ({x:.1f}, {y:.1f})  caminos = {ok.sum()}  "
              f"energía en {W} de {N_RB} taps = {100 * fW:.2f} %  "
              f"último camino a {1e9 * tau.max():.0f} ns  tap más fuerte = {int(pt.argmax())}")
        res[tag] = {"xy": [x, y], "d_m": e["d_m"], "n_caminos": int(ok.sum()),
                    "fraccion_ventana": fW, "tau_max_ns": float(1e9 * tau.max()),
                    "tap_mas_fuerte": int(pt.argmax()), "fraccion_ventana_conjunto": fW_s,
                    "tap_mas_fuerte_conjunto": int(ps.argmax()),
                    "max_db_fuera_ventana": float(10 * np.log10(pt[W:].max() / pt.max()))}
        # caminos en dB respecto al tap más fuerte del retrazado; taps, los guardados
        curvas.append((tau, pa / pt.max(), ps / ps.max(), e["d_m"]))
    res["n_taps"], res["ventana"] = N_RB, W
    os.makedirs(args.salida, exist_ok=True)
    json.dump(res, open(os.path.join(args.salida, "cir_taps_ejemplo.json"), "w"), indent=1)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 10, "pdf.fonttype": 42})
    piso = -50.0
    # la IDFT de 273 muestras es periódica: los taps del final son la precola y van con retardo negativo
    l = np.arange(N_RB)
    t_tap = np.where(l < N_RB // 2, l, l - N_RB) / B * 1e9
    fig, ax = plt.subplots(3, 1, figsize=(8.0, 7.2), sharex=True, sharey=True)
    for a, (tau, pa, pt, dist), (_, title) in zip(ax, curvas, GRUPOS):
        dbp = 10 * np.log10(pa)
        dbt = 10 * np.log10(pt + 1e-30)
        vis = dbp > piso
        a.vlines(1e9 * tau[vis], piso, dbp[vis], color="0.55", lw=0.6, alpha=0.6)
        a.plot([], [], color="0.55", lw=1.0, label="caminos del trazador")
        dentro = (t_tap >= 0) & (t_tap < W * 1e9 / B) & (dbt > piso)
        fuera = ((t_tap < 0) | (t_tap >= W * 1e9 / B)) & (dbt > piso)
        m, s, _ = a.stem(t_tap[dentro], dbt[dentro], bottom=piso, linefmt="C0-",
                         markerfmt="C0o", basefmt=" ", label="taps conservados")
        m.set_markersize(3.2)
        s.set_linewidth(1.0)
        m2, s2, _ = a.stem(t_tap[fuera], dbt[fuera], bottom=piso, linefmt="C3-",
                           markerfmt="C3o", basefmt=" ", label="taps descartados")
        m2.set_markersize(3.2)
        s2.set_linewidth(1.0)
        a.axvspan(W * 1e9 / B - 5, 1e5, color="C3", alpha=0.06, lw=0)  # el límite del eje lo recorta
        a.axvspan(-1e5, -5, color="C3", alpha=0.06, lw=0)
        a.set_ylim(piso, 3)
        a.set_title(f"{title} ({dist:.0f} m)", fontsize=10.5, loc="left")
        a.set_ylabel("dB")
    ax[0].legend(loc="upper right", fontsize=9, frameon=False)
    ax[-1].set_xlabel("retardo desde la primera llegada (ns)")
    t_ini, t_fin = args.eje
    ax[-1].set_xlim(t_ini, t_fin)
    ax[-1].set_xticks(np.arange(t_ini, t_fin + 1, 200))
    fig.tight_layout()
    out = os.path.join(args.salida, "meto_cir_taps.pdf")
    fig.savefig(out, bbox_inches="tight", dpi=200)
    print(out)


if __name__ == "__main__":
    main()
