"""Canal de tres terminales de ejemplo, con visión directa, sin ella con el camino recto atenuado y
sin ella con solo reflexiones (figura meto_csi_los_nlos.pdf).

Elige en cada grupo, a una distancia parecida de la estación 0, el terminal típico en potencia y en
k90 a la vez, aplica la misma DFT angular y normalización que el alimentador y dibuja el módulo
angular-retardo de cada uno en dB relativos a su pico. Guarda también la tabla de los tres
terminales (ejemplo_los_nlos.json), que lee cir_taps.py.

Desde la raíz del repositorio, con el entorno del proyecto:
  python figuras/cap4/csi_los_nlos.py --data_dir src/data/<conjunto> --salida figuras_salida
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src"))
from loading import lista_shards, estacion0, potencia_re, rsrp_dbm  # noqa: E402
from representation import to_angular, normalize  # noqa: E402

GRUPOS = (("LOS", "Con visión directa"),
          ("NLOS_directo", "Sin visión directa, camino recto atenuado"),
          ("NLOS_reflexiones", "Sin visión directa, solo reflexiones"))


def k90(A):
    """Número de coeficientes que reúnen el 90 % de la energía."""
    p = np.sort((np.abs(A) ** 2).ravel())[::-1]
    return int(np.searchsorted(np.cumsum(p) / p.sum(), 0.90) + 1)


def elige(data_dir, gnb, dmin, dmax, grid, n_taps=64):
    """Un terminal por grupo con distancia en [dmin, dmax]. En cada grupo, el que minimiza
    |F(l) - 0,5| + |F(k90) - 0,5|, con F la distribución empírica del grupo en la ventana y
    l = log10 ||H||_F con todos los taps. Solo cuenta los terminales que conserva el alimentador
    (RSRP >= -140 dBm)."""
    cand = {g: [] for g, _ in GRUPOS}
    for s in lista_shards(data_dir):
        z = np.load(s)
        d = np.linalg.norm(z["xy"] - gnb, axis=1)
        idx = np.flatnonzero((d >= dmin) & (d <= dmax))
        if len(idx) == 0:
            continue
        H_todo = estacion0(z["H"][idx])
        rsrp = rsrp_dbm(potencia_re(H_todo[:, None]))[:, 0]
        H = H_todo[..., :n_taps]
        lo, dr = estacion0(z["los"]), estacion0(z["direct"])
        for j, i in enumerate(idx):
            if np.linalg.norm(H[j]) <= 0 or rsrp[j] < -140.0:
                continue
            g = "LOS" if lo[i] else ("NLOS_directo" if dr[i] else "NLOS_reflexiones")
            cand[g].append((float(np.log10(np.linalg.norm(H_todo[j]))), k90(to_angular(H[j], *grid)),
                            s, int(i), float(d[i])))

    def rango(x):
        return (np.argsort(np.argsort(x)) + 0.5) / len(x)

    out = []
    for g, _ in GRUPOS:
        if not cand[g]:
            raise RuntimeError(f"no hay terminal {g} en la ventana de distancia")
        ells = np.array([c[0] for c in cand[g]])
        kks = np.array([c[1] for c in cand[g]])
        c = cand[g][int(np.argmin(np.abs(rango(ells) - 0.5) + np.abs(rango(kks) - 0.5)))]
        print(f"{g}: {len(ells)} candidatos, mediana de l = {np.median(ells):.2f}, "
              f"mediana de k90 = {np.median(kks):.0f}")
        Hc = estacion0(np.load(c[2])["H"][c[3]:c[3] + 1])[0, ..., :n_taps]
        out.append((Hc, c[4], os.path.basename(c[2]), c[3], c[0]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="data/rt_munich_dualpol_32p_r2_3gnb_273t_pil_400000ue")
    ap.add_argument("--n_taps", type=int, default=64, help="ventana de la entrada de la red")
    ap.add_argument("--grid", type=int, nargs=3, default=(8, 2, 2), metavar=("FILAS", "COLS", "POL"))
    ap.add_argument("--dmin", type=float, default=120.0)
    ap.add_argument("--dmax", type=float, default=145.0)
    ap.add_argument("--salida", default="figuras_salida")
    args = ap.parse_args()

    meta = json.load(open(os.path.join(args.data_dir, "meta.json")))
    gnb = np.asarray(meta["gnb_pos"])[:2]
    pair = elige(args.data_dir, gnb, args.dmin, args.dmax, args.grid, args.n_taps)

    imgs, tabla = [], {"data_dir": args.data_dir, "n_taps": args.n_taps,
                       "ventana_m": [args.dmin, args.dmax]}
    for (tag, _), (H, dist, shard, idx, ell) in zip(GRUPOS, pair):
        A = to_angular(H, *args.grid)                      # (n_rx, n_puertos, n_taps)
        An, _ = normalize(A[None])
        An = An[0]
        kk = k90(A)
        print(f"{tag:16s} {shard}[{idx}]  d = {dist:.1f} m  potencia = {20 * ell:.1f} dB  "
              f"l = {ell:.2f}  k90 = {kk} de {A.size} ({100 * kk / A.size:.1f} %)  "
              f"norma tras normalizar = {np.linalg.norm(An):.4f}")
        # solo para dibujar: fftshift de los 8 bins de acimut de cada bloque, con 0 grados en el centro
        rows, cols, npol = args.grid
        img = np.fft.fftshift(An.reshape(An.shape[0], npol, rows, cols, -1), axes=2)
        imgs.append((img.reshape(-1, An.shape[-1]), dist))
        tabla[tag] = {"shard": shard, "idx": int(idx), "d_m": dist, "pot_db": 20 * ell, "l": ell,
                      "k90": kk, "n_coef": int(A.size), "norma_normalizada": float(np.linalg.norm(An))}
    os.makedirs(args.salida, exist_ok=True)
    json.dump(tabla, open(os.path.join(args.salida, "ejemplo_los_nlos.json"), "w"), indent=1)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 10, "pdf.fonttype": 42})
    n_rx, n_port = pair[0][0].shape[0], pair[0][0].shape[1]
    per_pol = n_port // args.grid[2]
    fig, ax = plt.subplots(1, 3, figsize=(13.2, 4.6), sharey=True)
    for a, (img, dist), (_, title) in zip(ax, imgs, GRUPOS):
        db = 20 * np.log10(np.abs(img) / np.abs(img).max() + 1e-12)
        im = a.imshow(np.maximum(db, -40), aspect="auto", origin="lower", cmap="viridis",
                      vmin=-40, vmax=0, interpolation="nearest")
        for r in range(1, n_rx * args.grid[2]):
            a.axhline(r * per_pol - 0.5, color="w", lw=0.8 if r % args.grid[2] else 1.6)
        a.set_title(f"{title}\n({dist:.0f} m)", fontsize=10.5)
        a.set_xlabel("tap de retardo")
    ticks = [per_pol * (k + 0.5) - 0.5 for k in range(n_rx * args.grid[2])]
    labels = [f"rx{r + 1} · pol {p + 1}" for r in range(n_rx) for p in range(args.grid[2])]
    ax[0].set_yticks(ticks)
    ax[0].set_yticklabels(labels)
    ax[0].set_ylabel(f"puerto receptor, polarización y bin angular\n({per_pol} por bloque, 0° en el centro)")
    cb = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
    cb.set_label("dB relativo al pico")
    out = os.path.join(args.salida, "meto_csi_los_nlos.pdf")
    fig.savefig(out, bbox_inches="tight", dpi=200)
    print(out)


if __name__ == "__main__":
    main()
