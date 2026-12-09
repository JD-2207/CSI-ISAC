"""Valida `estimation.estimate_channel` (modelo de TR 38.843 / 36.897 sobre la rejilla de la CSI-RS) con
el error medido de cada terminal frente a su forma cerrada.

La estimación es alpha (H + e) en los taps, con alpha = 1 / sqrt(1 + var_E / p_re), p_re la potencia por
elemento de recurso del terminal, var_E = p_ref / SNR / CDM el ruido tras el desensanchado y e ruido
blanco de varianza var_E / 273 por tap. El error relativo sobre los K primeros taps tiene esperanza

    E|alpha (H + e) - H|^2 = (1 - alpha)^2 ||H_K||^2 + alpha^2 * pares * K * var_E / 273,

con pares = puertos de terminal x puertos de estación. Imprime el error sin ruido y, a varias SNR por
elemento de recurso, el error medido, el teórico y su cociente.

Desde la raíz del repositorio:
  python figuras/anexo/valida_estimacion.py --data_dir src/data/<conjunto>
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src"))
from estimation import CDM_LEN, N_RB, estimate_channel  # noqa: E402
from loading import estacion0, lista_shards, potencia_re  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="data/rt_munich_dualpol_32p_r2_3gnb_273t_pil_400000ue")
    ap.add_argument("--n_shards", type=int, default=3)
    ap.add_argument("--n_ue", type=int, default=1500)
    ap.add_argument("--n_keep", type=int, default=64)
    args = ap.parse_args()

    H = np.concatenate([estacion0(np.load(s)["H"]) for s in lista_shards(args.data_dir)[:args.n_shards]])[:args.n_ue]
    K, pares = args.n_keep, int(np.prod(H.shape[1:-1]))
    pot = potencia_re(H.reshape(len(H), -1, N_RB)[:, None])[:, 0]
    p_ref = float(np.median(pot))
    energia = (np.abs(H[..., :K].reshape(len(H), -1)) ** 2).sum(1)
    ok = energia > 0                                          # sin los terminales de canal nulo

    _, _, mse = estimate_channel(H, 300.0, n_keep=K)
    print(f"sin ruido: error relativo mediano {10 * np.log10(np.median(mse[ok])):.1f} dB")
    for snr in (0.0, 10.0, 20.0):
        _, _, mse = estimate_channel(H, snr, est_seed=1, n_keep=K)
        var_e = p_ref / 10 ** (snr / 10) / CDM_LEN
        alpha = 1.0 / np.sqrt(1.0 + var_e / np.maximum(pot, 1e-300))
        teo = ((1 - alpha[ok]) ** 2 * energia[ok] + alpha[ok] ** 2 * pares * K * var_e / N_RB) / energia[ok]
        mse = mse[ok]
        r = mse / teo
        print(f"{snr:4.1f} dB por RE: error relativo mediano {np.median(mse):.5f} "
              f"(teórico {np.median(teo):.5f}), p90 {np.percentile(mse, 90):.4f}; "
              f"medido/teórico p10-p90 {np.percentile(r, 10):.3f}-{np.percentile(r, 90):.3f}; "
              f"SNR en taps del mediano {snr + 10 * np.log10(CDM_LEN) + 10 * np.log10(N_RB / K):.1f} dB")


if __name__ == "__main__":
    main()
