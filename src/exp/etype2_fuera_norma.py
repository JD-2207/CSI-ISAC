"""eType-II de rango 2 por encima del techo de la norma, sobre los mismos terminales y la misma entrada
que la evaluacion del modelo.

Toma de una evaluacion de evalua_pliegue (`modelo_final_test.npz` y su .json) los terminales de la
prueba y los de la tasa, y repite el comparador con la combinacion de parametros legal (698 bits), sin
cuantizarla y con combinaciones de L = 6 y 8 haces fuera de la Tabla 5.2.2.2.5-1 de TS 38.214. Para
cada una da los bits por informe, la SGCS por bloque y por unidad de frecuencia y la tasa con RZF
(K = 4, 20 dB). La primera fila repite la del .json de la evaluacion.

Uso (desde src/):
    python exp/etype2_fuera_norma.py --evaluacion results/modelo_final_test.npz \\
        --out results/etype2_fuera_norma.json
"""
import argparse
import json
import os
import sys
import time

import numpy as np

AQUI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(AQUI))
sys.path.insert(0, AQUI)
import baselines as BL  # noqa: E402
from evalua_pliegue import lee_conjunto_cache  # noqa: E402
from evaluation import (N_RB, bordes_subbanda, capas, normaliza_filas, sgcs, sgcs_unidad,  # noqa: E402
                        tasas)
from options import dir_cache_alimentador  # noqa: E402
from representation import fija_fase_haz, subband_edges  # noqa: E402

# combinaciones fuera de la tabla: (L, pv, beta)
BL._PARAMCOMB.update({9: (6, 1 / 2, 1 / 2), 10: (6, 1 / 2, 3 / 4), 11: (8, 1 / 2, 3 / 4), 12: (8, 1.0, 1.0)})
# (nombre, combinacion de parametros, cuantiza)
CONFIGURACIONES = [("pc6 legal (L4, pv 1/2, beta 1/2)", 6, True), ("pc6 sin cuantizar", 6, False),
                   ("L6, pv 1/2, beta 1/2", 9, True), ("L6, pv 1/2, beta 3/4", 10, True),
                   ("L8, pv 1/2, beta 3/4", 11, True), ("L8, pv 1, beta 1", 12, True),
                   ("L8, pv 1, beta 1, sin cuantizar", 12, False)]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--evaluacion", required=True, help=".npz de evalua_pliegue (con su .json al lado)")
    ap.add_argument("--data_dir", default=None, help="por defecto el de la evaluacion")
    ap.add_argument("--out", default="results/etype2_fuera_norma.json")
    args = ap.parse_args()

    ev = np.load(args.evaluacion)
    with open(os.path.splitext(args.evaluacion)[0] + ".json", encoding="utf-8") as f:
        rj = json.load(f)
    cfg = rj["cfg"]
    data_dir = args.data_dir or rj["data_dir"]
    idx, sub = ev["idx"], ev["tasa_sub"]
    rbs = np.arange(0, N_RB, 4)
    t0 = time.time()
    _, cola, V_full, Hf_rb, U_full, H_medida = lee_conjunto_cache(
        dir_cache_alimentador(data_dir, cfg.get("cache_alimentador", "auto")), data_dir, idx, cfg["n_taps"], rbs,
        idx[sub], subband_edges(2), (rj["est_snr_db_eval"], int(cfg.get("est_seed", 0))), int(cfg.get("precola", 0)))
    V_sub, U_sub = V_full[sub], U_full[sub]
    del V_full, U_full, cola
    print(f"datos en {time.time() - t0:.0f} s", flush=True)

    # entrada del comparador: la medida por bloque, con las capas de fase fijada
    H_t2 = np.transpose(H_medida, (0, 3, 1, 2))[:, rbs]
    Vin = np.transpose(fija_fase_haz(capas(H_t2)), (0, 2, 3, 1)).astype(np.complex64)
    edges = bordes_subbanda(rbs, 2)
    filas = []
    for nombre, pc, cuantiza in CONFIGURACIONES:
        t1 = time.time()
        Vq, bits = BL.r16_dualpol_rank(Vin, 8, 2, edges, param_comb=pc, R=2, cuantiza=cuantiza)
        V_t2 = normaliza_filas(np.transpose(Vq, (0, 3, 1, 2)))
        U_t2 = np.conj(Vq[..., edges[:-1]])
        s_b, s_u = sgcs(V_sub, V_t2).mean(0), sgcs_unidad(U_sub, U_t2).mean(0)
        t = tasas(Hf_rb, [("perfecto", V_sub), ("etype2", V_t2)], [4], [20.0], 0, sub, {})["tasa"]
        filas.append(dict(conf=nombre, bits=int(bits), cuantiza=cuantiza, sgcs_bloque=s_b.tolist(),
                          sgcs_unidad=s_u.tolist(), tasa=t["etype2"]["tasa_agregada"],
                          tasa_perfecta=t["perfecto"]["tasa_agregada"]))
        print(f"{nombre}: {bits} b, SGCS bloque {s_b.round(4)}, unidad {s_u.round(4)}, tasa "
              f"{filas[-1]['tasa']:.2f} (perfecta {filas[-1]['tasa_perfecta']:.2f}) "
              f"[{time.time() - t1:.0f} s]", flush=True)
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(filas, f, indent=1)
    if "etype2" in rj:
        e = rj["etype2"]
        print("json de la evaluacion:", e["bits"], e["sgcs"], e.get("sgcs_unidad"),
              rj["tasa"]["etype2"]["tasa_agregada"])


if __name__ == "__main__":
    main()
