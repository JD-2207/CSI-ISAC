"""El camino recto que falta con pocos cruces: ¿lo explica el número finito de rayos?

Entre los terminales sin visión directa que no reciben el camino recto, una parte corta como mucho
`max_depth` superficies, así que el límite de profundidad no lo explica. Hipótesis: el camino recto
refractado no se calcula de forma exacta (como la visión directa, `los=True`) sino que aparece solo si
uno de los rayos lanzados pasa cerca del receptor, y con `samples_per_src` finito se pierde a veces.
Toma terminales de ese grupo (cruces <= max_depth y `direct` falso en el conjunto, estación 0), los
vuelve a trazar con el mismo número de rayos que la generación y con 10 veces más, y mide en cada caso
qué fracción recibe el camino recto. Necesita Sionna y una GPU con OptiX.

Desde la raíz del repositorio:
  python figuras/anexo/camino_recto_muestras.py --data_dir src/data/<conjunto> --salida resultados
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sionna.rt import Receiver  # noqa: E402
from tracing import LOS_TOL_S, SAMPLES_PER_SRC, build_scene, config_munich, _first_path_toa, _los_flags  # noqa: E402
from camino_recto_cruces import carga_indicadores, cruces  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="data/rt_munich_dualpol_32p_r2_3gnb_273t_pil_400000ue")
    ap.add_argument("--n", type=int, default=80)
    ap.add_argument("--pool", type=int, default=3000)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--seed", type=int, default=12)
    ap.add_argument("--salida", default="resultados")
    a = ap.parse_args()

    meta = json.load(open(os.path.join(a.data_dir, "meta.json")))
    gnb = np.asarray(meta["gnb_pos"], np.float64)
    xy, los, directo = carga_indicadores(a.data_dir)

    cfg = config_munich(1, gnb_pos=tuple(gnb), seed=40)
    scene, solver = build_scene(cfg)

    rng = np.random.default_rng(a.seed)
    pool = rng.choice(np.flatnonzero(~los & ~directo), a.pool, replace=False)
    ue = np.column_stack([xy[pool], np.full(len(pool), cfg.ue_height)])
    c = cruces(scene, gnb, ue)
    cand = pool[c <= cfg.max_depth]
    sel = rng.choice(cand, min(a.n, len(cand)), replace=False)
    print(f"{len(cand)} de {len(pool)} sin camino recto tienen <= {cfg.max_depth} cruces; "
          f"se retrazan {len(sel)}", flush=True)

    res = {"n": int(len(sel)), "frac_pool_le_max_depth": float(len(cand) / len(pool))}
    for nombre, spp in (("rayos_1e6", SAMPLES_PER_SRC), ("rayos_1e7", 10 * SAMPLES_PER_SRC)):
        hay = []
        for b in range(0, len(sel), a.batch):
            idx = sel[b:b + a.batch]
            nombres = []
            for i, (x, y) in enumerate(xy[idx]):
                scene.add(Receiver(f"rx{i}", position=[float(x), float(y), cfg.ue_height]))
                nombres.append(f"rx{i}")
            p = solver(scene, max_depth=cfg.max_depth, los=True, specular_reflection=True,
                       diffuse_reflection=True, refraction=True, samples_per_src=spp,
                       synthetic_array=True, seed=cfg.seed)
            toa = _first_path_toa(p, len(idx), 1)
            ue_b = np.column_stack([xy[idx], np.full(len(idx), cfg.ue_height)])
            hay.extend(_los_flags(toa, [tuple(gnb)], ue_b, LOS_TOL_S)[:, 0].tolist())
            for n in nombres:
                scene.remove(n)
            print(f"{nombre}: {len(hay)}/{len(sel)}, con camino recto {int(np.sum(hay))}", flush=True)
        res[nombre] = {"con_camino_recto": int(np.sum(hay)), "frac": float(np.mean(hay))}
    os.makedirs(a.salida, exist_ok=True)
    json.dump(res, open(os.path.join(a.salida, "camino_recto_muestras.json"), "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
