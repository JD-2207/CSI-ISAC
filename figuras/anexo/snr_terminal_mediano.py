"""SNR por elemento de recurso del terminal mediano, a partir de la ganancia medida del canal.

Dos ganancias del conjunto de 32 puertos, con la mediana sobre los terminales conservados de la
estación 0 (filtro de degenerados del alimentador):
  * p_ref: potencia por elemento de recurso y par (puerto de terminal, puerto de estación) en los 273
    pilotos de la CSI-RS, la referencia de `estimation.estimate_channel` (media de |H(f_p)|^2 sobre
    pares y pilotos, con todos los taps);
  * g_coef: media de |H|^2 por coeficiente del dominio del retardo en la ventana de `--n_keep` taps,
    aproximadamente p_ref / 64 (la potencia por elemento de recurso es la suma sobre los taps), de modo
    que usarla como ganancia por elemento de recurso resta 10 log10(64) = 18 dB.

Presupuesto de enlace (TR 38.843 Tabla 6.2.1-1): 31 dBm/MHz, es decir 51 dBm en 100 MHz repartidos
entre las 3276 subportadoras; figura de ruido del terminal 9 dB; ruido térmico -174 dBm/Hz en un
elemento de recurso de 30 kHz. Con CDM8 los 8 puertos de un grupo comparten cada elemento de la CSI-RS y
cada uno recibe 1/8 de su potencia, que la ganancia de desensanchado Delta = 8 devuelve. La SNR
declarada del terminal mediano es
    SNR_RE = (P_RE / 8) * p_ref / N_RE.

Desde la raíz del repositorio:
  python figuras/anexo/snr_terminal_mediano.py --data_dir src/data/<conjunto> --salida resultados
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src"))
from estimation import N_RB, SCS, rb_freqs  # noqa: E402
from loading import lista_shards, estacion0  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="data/rt_munich_dualpol_32p_r2_3gnb_273t_pil_400000ue")
    ap.add_argument("--n_keep", type=int, default=64)
    ap.add_argument("--p_dbm_por_mhz", type=float, default=31.0)
    ap.add_argument("--nf_db", type=float, default=9.0)
    ap.add_argument("--cdm", type=int, default=8)
    ap.add_argument("--salida", default="resultados")
    args = ap.parse_args()

    meta = json.load(open(os.path.join(args.data_dir, "meta.json")))
    B, L, K = float(meta["bandwidth"]), int(meta["n_taps"]), args.n_keep
    A = np.exp(-2j * np.pi * np.outer(rb_freqs(N_RB, SCS), np.arange(L)) / B)

    p_re, g_coef, e_tap, fro = [], [], [], []
    for s in lista_shards(args.data_dir):
        H = estacion0(np.load(s)["H"])
        m = H.shape[0]
        H_pairs = H.reshape(m, -1, L)
        fro.append(np.linalg.norm(H_pairs[..., :K].reshape(m, -1), axis=1))
        p_re.append((np.abs(H_pairs @ A.T) ** 2).mean(axis=(1, 2)))
        g_coef.append((np.abs(H_pairs[..., :K]) ** 2).mean(axis=(1, 2)))
        e_tap.append((np.abs(H_pairs) ** 2).sum(axis=2).mean(axis=1))      # suma sobre taps, por par
    fro, p_re, g_coef, e_tap = map(np.concatenate, (fro, p_re, g_coef, e_tap))
    keep = fro >= 1e-3 * np.median(fro)
    db = lambda x: float(10 * np.log10(x))
    p_ref, g_med, e_med = (float(np.median(x[keep])) for x in (p_re, g_coef, e_tap))

    p_tot = args.p_dbm_por_mhz + 10 * np.log10(100.0)                   # portadora de 100 MHz
    p_re_dbm = p_tot - 10 * np.log10(12 * N_RB)
    n_re_dbm = -174.0 + 10 * np.log10(SCS) + args.nf_db
    snr = p_re_dbm - 10 * np.log10(args.cdm) + db(p_ref) - n_re_dbm
    snr_coef = p_re_dbm - 10 * np.log10(args.cdm) + db(g_med) - n_re_dbm
    rel = 10 * np.log10(p_re[keep] / p_ref)
    pc = {f"p{q}": float(snr + np.percentile(rel, q)) for q in (10, 50, 90)}
    res = {"p_ref_db": db(p_ref), "g_coef_mediana_db": db(g_med),
           "energia_taps_mediana_db": db(e_med), "p_tot_dbm": float(p_tot),
           "p_re_dbm": float(p_re_dbm), "n_re_dbm": float(n_re_dbm),
           "snr_re_terminal_mediano_db": float(snr),
           "snr_re_con_g_coef_db": float(snr_coef), "snr_re_percentiles_db": pc,
           "n_conservados": int(keep.sum())}
    print(json.dumps(res, indent=1))
    os.makedirs(args.salida, exist_ok=True)
    json.dump(res, open(os.path.join(args.salida, "snr_terminal_mediano.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
