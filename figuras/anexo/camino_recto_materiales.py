"""El material de las superficies que corta el camino recto.

La escena de Múnich tiene cinco materiales ITU (mármol, metal, ladrillo, madera y el hormigón del
suelo), todos con 0,1 m de espesor. El metal (conductividad 1e7 S/m) no deja pasar nada. Hipótesis: el
camino recto llega si y solo si el segmento estación-terminal corta como mucho `max_depth` superficies y
ninguna es de metal. Para cada terminal de una muestra sin visión directa se recorre el segmento de
intersección en intersección, se anota el material de cada superficie cortada y se mide cuánto acierta
esa regla frente al indicador `direct` del conjunto (estación 0). Necesita Sionna.

Desde la raíz del repositorio:
  python figuras/anexo/camino_recto_materiales.py --data_dir src/data/<conjunto> --salida resultados
"""
import argparse
import json
import os
import sys

import numpy as np
import drjit as dr
import mitsuba as mi
import sionna.rt
from sionna.rt import load_scene

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from camino_recto_cruces import carga_indicadores  # noqa: E402


def recorre(scene, p, ue, ptr2mat, eps=0.3, paso=1e-3, max_iter=60):
    """Para cada segmento p -> ue[i]: número de superficies cortadas y cuántas por material."""
    mats = sorted(set(ptr2mat.values()))
    v = ue - p[None]
    L = np.linalg.norm(v, axis=1)
    u = v / L[:, None]
    o = p[None] + eps * u
    resto = np.maximum(L - 2 * eps, 0.0)
    n = np.zeros(len(ue), dtype=np.int64)
    por_mat = {m: np.zeros(len(ue), dtype=np.int64) for m in mats}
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
        ptr = np.array(dr.reinterpret_array(mi.UInt32, si.shape))
        n[idx[hit]] += 1
        for j in np.flatnonzero(hit):
            por_mat[ptr2mat[int(ptr[j])]][idx[j]] += 1
        avance = np.where(hit, t + paso, resto[idx])
        o[idx] = o[idx] + avance[:, None] * u[idx]
        resto[idx] = resto[idx] - avance
        activo[idx] = hit & (resto[idx] > 0)
    return n, por_mat


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="data/rt_munich_dualpol_32p_r2_3gnb_273t_pil_400000ue")
    ap.add_argument("--n", type=int, default=3000)
    ap.add_argument("--max_depth", type=int, default=10)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--salida", default="resultados")
    a = ap.parse_args()

    meta = json.load(open(os.path.join(a.data_dir, "meta.json")))
    gnb = np.asarray(meta["gnb_pos"], np.float64)
    h_ue = float(meta.get("ue_height", 1.5))
    xy, los, directo = carga_indicadores(a.data_dir)

    scene = load_scene(sionna.rt.scene.munich, merge_shapes=True)
    ptr2mat = {}
    for s in scene.mi_scene.shapes():
        nombre = s.id()[5:] if s.id().startswith("mesh-") else s.id()
        ptr = int(np.array(dr.reinterpret_array(mi.UInt32, mi.ShapePtr(s)))[0])
        ptr2mat[ptr] = scene.objects[nombre].radio_material.name
    print("materiales:", sorted(set(ptr2mat.values())), flush=True)

    rng = np.random.default_rng(a.seed)
    idx = rng.choice(np.flatnonzero(~los), a.n, replace=False)
    ue = np.column_stack([xy[idx], np.full(len(idx), h_ue)])
    n, por_mat = recorre(scene, gnb, ue, ptr2mat)
    d = directo[idx]
    metal = por_mat.get("metal", np.zeros_like(n))

    res = {"n": int(len(idx)), "max_depth": a.max_depth}
    for g, m in (("con_camino_recto", d), ("sin_camino_recto", ~d)):
        le = m & (n <= a.max_depth)
        res[g] = {
            "n": int(m.sum()),
            "frac_algun_metal": float((metal[m] > 0).mean()),
            "n_cruces_le_max_depth": int(le.sum()),
            "frac_algun_metal_si_cruces_le": float((metal[le] > 0).mean()) if le.any() else None,
            "cruces_medios_por_material": {k: float(v[m].mean()) for k, v in por_mat.items()},
        }
    regla = (n <= a.max_depth) & (metal == 0)
    res["regla_profundidad_y_metal"] = {
        "acierto": float((regla == d).mean()),
        "con_recto_pero_regla_no": int((d & ~regla).sum()),
        "sin_recto_pero_regla_si": int((~d & regla).sum())}
    res["regla_solo_profundidad"] = {"acierto": float(((n <= a.max_depth) == d).mean())}
    res["regla_solo_metal"] = {"acierto": float(((metal == 0) == d).mean())}
    os.makedirs(a.salida, exist_ok=True)
    json.dump(res, open(os.path.join(a.salida, "camino_recto_materiales.json"), "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
