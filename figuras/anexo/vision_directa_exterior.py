"""Fracción de terminales con visión directa geométrica con la estación 0, en total y entre los de
exterior.

Desde la raíz del repositorio:
  python figuras/anexo/vision_directa_exterior.py --data_dir src/data/<conjunto> --salida resultados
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
    ap.add_argument("--salida", default="resultados")
    a = ap.parse_args()
    los, ind = [], []
    for f in lista_shards(a.data_dir):
        z = np.load(f)
        los.append(estacion0(z["los"]))
        ind.append(z["indoor"])
    los, ind = np.concatenate(los).astype(bool), np.concatenate(ind).astype(bool)
    r = {"data_dir": a.data_dir, "n": int(los.size), "los": int(los.sum()),
         "frac_los": float(los.mean()), "frac_exterior": float((~ind).mean()),
         "frac_los_exterior": float(los[~ind].mean()), "los_interior": int((los & ind).sum())}
    os.makedirs(a.salida, exist_ok=True)
    json.dump(r, open(os.path.join(a.salida, "vision_directa_exterior.json"), "w"), indent=1)
    print(json.dumps(r, indent=1))


if __name__ == "__main__":
    main()
