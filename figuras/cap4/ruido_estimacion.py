"""Ruido de estimación del canal: SNR de cada terminal frente a la declarada y referencia de fase
(figura meto_ruido_estimacion.pdf).

Con todos los terminales de la estación 0 mide la potencia por elemento de recurso (potencia_re), la
RSRP y el filtro de -140 dBm del alimentador, fija p_ref como la mediana de los conservados y dibuja
el histograma de la SNR de cada terminal relativa a la declarada, p_re / p_ref en dB. Calcula además

  * la ganancia de la proyección de mínimos cuadrados sobre los 64 primeros taps, de la misma
    pinv(A[:, :64]) que usa la estimación (10 log10(273 / 64) = 6,30 dB con columnas ortogonales);
  * con los primeros terminales conservados, la referencia de fase: se estima el canal a la SNR
    declarada, se aplica la DFT angular y la normalización, y se mide la fracción de terminales en
    que el elemento de mayor módulo de la entrada no es el del objetivo ideal y la NMSE media entre
    el objetivo normalizado con su propia fase y con la de la entrada.

Las cifras van a ruido_estimacion.json.

Desde la raíz del repositorio:
  python figuras/cap4/ruido_estimacion.py --data_dir src/data/<conjunto> --salida figuras_salida
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src"))
from estimation import rb_freqs  # noqa: E402
from loading import P_RE_DBM, lista_shards  # noqa: E402
from representation import _represent, to_angular, normalize  # noqa: E402


def ganancia_proyeccion(meta, n_keep=64, n_rb=273):
    """Ganancia en dB de la proyección sobre los n_keep primeros taps: el ruido unitario por piloto deja
    traza(fit fit^H) de energía de error en los taps, con fit = pinv(A[:, :n_keep])."""
    L = int(meta["n_taps"])
    A = np.exp(-2j * np.pi * np.outer(rb_freqs(n_rb), np.arange(L)) / float(meta["bandwidth"]))
    fit = np.linalg.pinv(A[:, :n_keep])
    return float(-10 * np.log10(np.real(np.trace(fit @ fit.conj().T))))


def coma(v, d=1):
    return f"{v:.{d}f}".replace(".", ",").replace("-", "−")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="data/rt_munich_dualpol_32p_r2_3gnb_273t_pil_400000ue")
    ap.add_argument("--snr", type=float, default=35.5, help="SNR de estimación, dB")
    ap.add_argument("--n_fase", type=int, default=10000, help="terminales de la medida de la fase")
    ap.add_argument("--salida", default="figuras_salida")
    args = ap.parse_args()
    meta = json.load(open(os.path.join(args.data_dir, "meta.json")))
    panel = (int(meta["n_tx_rows"]), int(meta["n_tx_cols"]), int(meta.get("n_pol", 1)))

    gain_db = ganancia_proyeccion(meta)
    print(f"ganancia de la proyección = {gain_db:.2f} dB (10 log10(273 / 64) = {10 * np.log10(273 / 64):.2f} dB)")

    fs = lista_shards(args.data_dir)
    pot, ind, Hs = [], [], []
    n_h = 0
    for i, f in enumerate(fs):
        with np.load(f) as z:
            H = z["H"][:, :, 0]                                        # (m, n_rx, 32, 273), estación 0
            ind.append(z["indoor"])
        pot.append((np.abs(H).astype(np.float64) ** 2).sum(-1).mean((1, 2)))
        if n_h < 2 * args.n_fase:
            Hs.append(H)
            n_h += len(H)
        if i % 50 == 0:
            print(f"{i}/{len(fs)}", flush=True)
    pot, ind = np.concatenate(pot), np.concatenate(ind)
    rsrp = P_RE_DBM + 10 * np.log10(np.maximum(pot, 1e-300))
    keep = (rsrp >= -140.0) & (pot > 0)
    p_ref = float(np.median(pot[keep]))
    rel = 10 * np.log10(pot[keep] / p_ref)
    pc = np.percentile(rel, [1, 10, 50, 90, 99])
    res = {"n": int(len(pot)), "quitados": int((~keep).sum()), "quitados_interior": int((~keep & ind).sum()),
           "p_ref": p_ref, "p_ref_db": float(10 * np.log10(p_ref)),
           "rsrp_mediana_dbm": float(np.median(rsrp[keep])),
           "ganancia_proyeccion_db": gain_db, "ganancia_teorica_db": float(10 * np.log10(273 / 64)),
           "snr_rel_percentiles_db": dict(zip(["p1", "p10", "p50", "p90", "p99"], map(float, pc)))}
    print(json.dumps(res, indent=1), flush=True)

    # referencia de fase, con los primeros terminales conservados
    H = np.concatenate(Hs)
    H = H[keep[:len(H)]][:args.n_fase]
    est = _represent(H, "explicit", 64, est_snr_db=args.snr, p_ref=p_ref)[0]
    A_in, A_t = to_angular(est, *panel), to_angular(H[..., :64], *panel)
    M = len(H)
    arg_in = np.abs(A_in.reshape(M, -1)).argmax(1)
    arg_t = np.abs(A_t.reshape(M, -1)).argmax(1)
    _, fase_in = normalize(A_in)
    t_propia, _ = normalize(A_t)
    t_entrada, _ = normalize(A_t, ref_phase=fase_in)
    nmse = (np.abs(t_propia - t_entrada) ** 2).reshape(M, -1).sum(1)    # normas unidad
    res["fase"] = {"M": int(M), "argmax_distinto": float((arg_in != arg_t).mean()),
                   "nmse_entre_objetivos_media_db": float(10 * np.log10(nmse.mean()))}
    print(json.dumps(res["fase"]), flush=True)
    os.makedirs(args.salida, exist_ok=True)
    json.dump(res, open(os.path.join(args.salida, "ruido_estimacion.json"), "w"), indent=1)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 10, "pdf.fonttype": 42})
    fig, ax = plt.subplots(figsize=(8.0, 3.4))
    lo, hi = np.floor(rel.min() / 5) * 5, np.ceil(rel.max() / 5) * 5
    ax.hist(rel, bins=np.arange(lo, hi + 1, 1.0), color="#3b75af", alpha=0.85)
    ymax = ax.get_ylim()[1] * 1.12
    ax.set_ylim(0, ymax)
    for v, nom in zip(pc[1:4], ["p10", "terminal mediano", "p90"]):
        ax.axvline(v, color="0.2", lw=0.9, ls="-" if nom == "terminal mediano" else "--")
        val = "SNR declarada" if nom == "terminal mediano" else f"{coma(v)} dB"
        izq = nom == "terminal mediano"
        ax.text(v - 0.7 if izq else v + 0.7, ymax * 0.97, nom + "\n" + val, fontsize=8.5,
                va="top", ha="right" if izq else "left")
    ax.set_xlim(lo, hi)
    ax.set_xlabel("SNR del terminal menos la declarada (dB)")
    ax.set_ylabel(f"terminales (de {int(keep.sum()):,})".replace(",", " "))
    ax.spines[["top", "right"]].set_visible(False)
    out = os.path.join(args.salida, "meto_ruido_estimacion.pdf")
    fig.savefig(out, bbox_inches="tight", dpi=200)
    print(out, flush=True)


if __name__ == "__main__":
    main()
