"""Comprueba el indicador de interior: el rayo al techo de `indoor_flags` frente a rayos horizontales a
las paredes y a la prueba de paridad (cruces de superficie de un rayo hacia arriba; impar es dentro de
una malla cerrada). Necesita Sionna y una GPU con OptiX.

Desde la raíz del repositorio:
  python figuras/anexo/indicador_interior.py --data_dir src/data/<conjunto> --salida resultados
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src"))
import mitsuba as mi  # noqa: E402
from loading import lista_shards  # noqa: E402
from tracing import build_scene, config_munich  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="data/rt_munich_dualpol_32p_r2_3gnb_273t_pil_400000ue")
    ap.add_argument("--salida", default="resultados")
    a = ap.parse_args()

    meta = json.load(open(os.path.join(a.data_dir, "meta.json")))
    cfg = config_munich(1, gnb_pos=tuple(meta["gnb_pos"]), ue_height=meta.get("ue_height", 1.5))
    scene, _ = build_scene(cfg)
    zs = [np.load(s) for s in lista_shards(a.data_dir)]
    xy = np.concatenate([z["xy"] for z in zs])
    ind = np.concatenate([z["indoor"] for z in zs])
    n = len(xy)
    z = np.full(n, cfg.ue_height, np.float32)

    def lanza(dx, dy, dz):
        o = mi.Point3f(xy[:, 0].astype(np.float32), xy[:, 1].astype(np.float32), z)
        d = mi.Vector3f(np.full(n, dx, np.float32), np.full(n, dy, np.float32), np.full(n, dz, np.float32))
        si = scene.mi_scene.ray_intersect(mi.Ray3f(o, d))
        return np.array(si.is_valid()), np.array(si.t)

    res = {}
    up, tu = lanza(0, 0, 1)
    roof = up & (tu < 100)
    res["coincide_con_etiqueta"] = float((roof == ind).mean())
    print("coincide con la etiqueta guardada:", res["coincide_con_etiqueta"])
    H = [lanza(np.cos(a_), np.sin(a_), 0) for a_ in np.deg2rad(np.arange(0, 360, 45))]
    res["paredes"] = {}
    for dmax in (20, 50, 100, 1e9):
        walls4 = np.all([h & (t < dmax) for (h, t) in H[::2]], axis=0)
        walls8 = np.all([h & (t < dmax) for (h, t) in H], axis=0)
        res["paredes"][f"{dmax:g}"] = {
            "techo": float(roof.mean()), "techo_y_4_paredes": float(np.mean(roof & walls4)),
            "techo_y_8_paredes": float(np.mean(roof & walls8)),
            "techo_sin_4_paredes": float(np.mean(roof & ~walls4)),
            "4_paredes_sin_techo": float(np.mean(~roof & walls4))}
        print(f"dmax {dmax:>6}: " + "  ".join(f"{k} {v:.4f}" for k, v in res["paredes"][f"{dmax:g}"].items()))
    # paridad: cruces de un rayo hacia arriba contando todas las superficies
    cnt = np.zeros(n, int)
    o = np.c_[xy, z].astype(np.float32)
    alive = np.ones(n, bool)
    for _ in range(20):
        oo = mi.Point3f(o[:, 0], o[:, 1], o[:, 2])
        dd = mi.Vector3f(np.zeros(n, np.float32), np.zeros(n, np.float32), np.ones(n, np.float32))
        si = scene.mi_scene.ray_intersect(mi.Ray3f(oo, dd))
        h = np.array(si.is_valid()) & alive
        t = np.array(si.t)
        cnt += h
        alive &= h
        o[h, 2] += t[h] + 1e-3
    res["paridad_impar"] = float(np.mean(cnt % 2 == 1))
    res["techo_con_paridad_par"] = float(np.mean(roof & (cnt % 2 == 0)))
    print("paridad impar (dentro de malla cerrada):", res["paridad_impar"],
          " techo pero paridad par:", res["techo_con_paridad_par"])
    os.makedirs(a.salida, exist_ok=True)
    json.dump(res, open(os.path.join(a.salida, "indicador_interior.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
