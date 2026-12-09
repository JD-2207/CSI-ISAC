"""Por qué una parte de los terminales sin visión directa no recibe el camino recto.

El trazador cuenta cada cruce de una superficie como una interacción y el camino recto solo se traza
si corta como mucho `max_depth` (10) superficies. Con una muestra de terminales del conjunto y sus
indicadores guardados (`los`, geométrico, y `direct`, el de primera llegada con el retardo de la línea
recta, ambos de la estación 0), cuenta las superficies que corta el segmento estación-terminal avanzando
el rayo de intersección en intersección, compara la distribución de cruces entre los terminales con
camino recto y sin él y mide cuánto acierta la regla "camino recto <=> cruces <= max_depth".
Necesita Sionna.

Desde la raíz del repositorio:
  python figuras/anexo/camino_recto_cruces.py --data_dir src/data/<conjunto> --salida resultados
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src"))
import mitsuba as mi  # noqa: E402
import sionna.rt  # noqa: E402
from sionna.rt import load_scene  # noqa: E402
from loading import lista_shards, estacion0  # noqa: E402


def cruces(scene, p, ue, eps=0.3, paso=1e-3, max_iter=60):
    """Superficies que corta cada segmento p -> ue[i], recortado `eps` en ambos extremos."""
    v = ue - p[None]
    L = np.linalg.norm(v, axis=1)
    u = v / L[:, None]
    o = p[None] + eps * u
    resto = np.maximum(L - 2 * eps, 0.0)
    n = np.zeros(len(ue), dtype=np.int64)
    activo = resto > 0
    for _ in range(max_iter):
        if not activo.any():
            break
        idx = np.flatnonzero(activo)
        ray = mi.Ray3f(mi.Point3f(*o[idx].T.astype(np.float32)),
                       mi.Vector3f(*u[idx].T.astype(np.float32)))
        ray.maxt = mi.Float(resto[idx].astype(np.float32))
        si = scene.mi_scene.ray_intersect(ray)
        hit = np.array(si.is_valid())
        t = np.array(si.t, dtype=np.float64)
        n[idx[hit]] += 1
        avance = np.where(hit, t + paso, resto[idx])
        o[idx] = o[idx] + avance[:, None] * u[idx]
        resto[idx] = resto[idx] - avance
        activo[idx] = hit & (resto[idx] > 0)
    return n


def carga_indicadores(data_dir):
    """Posiciones, visión directa y camino directo de la estación 0 de todo el conjunto."""
    xy, los, dr = [], [], []
    for f in lista_shards(data_dir):
        z = np.load(f)
        xy.append(z["xy"])
        los.append(estacion0(z["los"]))
        dr.append(estacion0(z["direct"]))
    return (np.concatenate(xy).astype(np.float64), np.concatenate(los).astype(bool),
            np.concatenate(dr).astype(bool))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="data/rt_munich_dualpol_32p_r2_3gnb_273t_pil_400000ue")
    ap.add_argument("--n", type=int, default=3000, help="terminales sin visión directa a muestrear")
    ap.add_argument("--n_los", type=int, default=300, help="terminales con visión directa (control)")
    ap.add_argument("--max_depth", type=int, default=10)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--salida", default="resultados")
    a = ap.parse_args()

    meta = json.load(open(os.path.join(a.data_dir, "meta.json")))
    gnb = np.asarray(meta["gnb_pos"], np.float64)
    h_ue = float(meta.get("ue_height", 1.5))
    xy, los, dr = carga_indicadores(a.data_dir)
    print(f"{len(xy)} terminales; estación {gnb.tolist()}, altura del terminal {h_ue}", flush=True)

    rng = np.random.default_rng(a.seed)
    i_nlos = rng.choice(np.flatnonzero(~los), a.n, replace=False)
    i_los = rng.choice(np.flatnonzero(los), a.n_los, replace=False)

    scene = load_scene(sionna.rt.scene.munich, merge_shapes=True)
    res = {"data_dir": a.data_dir, "max_depth": a.max_depth, "gnb_pos": gnb.tolist()}
    for nombre, idx in (("vision_directa", i_los), ("sin_vision_directa", i_nlos)):
        ue = np.column_stack([xy[idx], np.full(len(idx), h_ue)])
        c = cruces(scene, gnb, ue)
        d = dr[idx]
        print(f"{nombre}: {len(idx)} terminales", flush=True)
        r = {"n": int(len(idx))}
        for g, m in (("con_camino_recto", d), ("sin_camino_recto", ~d)):
            if m.sum() == 0:
                continue
            cc = c[m]
            r[g] = {"n": int(m.sum()), "cruces_p10": float(np.percentile(cc, 10)),
                    "cruces_p50": float(np.median(cc)), "cruces_p90": float(np.percentile(cc, 90)),
                    "cruces_max": int(cc.max()), "cruces_min": int(cc.min()),
                    "frac_cruces_le_max_depth": float((cc <= a.max_depth).mean()),
                    "histograma": {int(k): int(v) for k, v in zip(*np.unique(cc, return_counts=True))}}
        pred = c <= a.max_depth
        r["regla_acierto"] = float((pred == d).mean())
        r["regla_con_recto_y_cruces_gt"] = int((d & ~pred).sum())
        r["regla_sin_recto_y_cruces_le"] = int((~d & pred).sum())
        res[nombre] = r
        print(json.dumps(r, indent=1), flush=True)
    os.makedirs(a.salida, exist_ok=True)
    json.dump(res, open(os.path.join(a.salida, "camino_recto_cruces.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
