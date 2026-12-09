"""Fracción de frecuencias en que los dos valores singulares de H(f_k) (2 x 32) casi coinciden.

Sobre los terminales conservados de la estación 0 (mismo filtro de degenerados que el alimentador),
toma las frecuencias de la ventana de `--n_taps` taps y cuenta los pares (terminal, frecuencia) con
s2/s1 por encima de un umbral, en los que las dos capas de la representación de precodificación
quedan mal definidas.

Desde la raíz del repositorio:
  python figuras/anexo/cociente_singulares.py --data_dir src/data/<conjunto> --salida resultados
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src"))
from loading import lista_shards, estacion0  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="data/rt_munich_dualpol_32p_r2_3gnb_273t_pil_400000ue")
    ap.add_argument("--n_taps", type=int, default=64)
    ap.add_argument("--umbral", type=float, default=0.9)
    ap.add_argument("--salida", default="resultados")
    a = ap.parse_args()

    fro, cociente = [], []
    for n, ruta in enumerate(lista_shards(a.data_dir)):
        H = estacion0(np.load(ruta)["H"])[..., :a.n_taps]          # (N, 2, 32, n_taps)
        fro.append(np.linalg.norm(H.reshape(len(H), -1), axis=1))
        Hf = np.fft.fft(H, axis=-1).transpose(0, 3, 1, 2)          # (N, n_taps, 2, 32)
        s = np.linalg.svd(Hf, compute_uv=False)                    # (N, n_taps, 2)
        cociente.append(s[..., 1] / np.maximum(s[..., 0], 1e-30))
        if n % 20 == 0:
            print(os.path.basename(ruta), flush=True)
    fro = np.concatenate(fro)
    cociente = np.concatenate(cociente)
    keep = fro >= 1e-3 * np.median(fro)
    c = cociente[keep]
    res = {"terminales": int(keep.sum()), "umbral": a.umbral,
           "frac_frecuencias": float((c > a.umbral).mean()),
           "mediana_cociente": float(np.median(c))}
    print(json.dumps(res, indent=1))
    os.makedirs(a.salida, exist_ok=True)
    json.dump(res, open(os.path.join(a.salida, "cociente_singulares.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
