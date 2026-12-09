"""Vista aérea del despliegue (figura meto_despliegue_wedge.png).

Renderiza la escena de Múnich con Sionna RT, con la estación (punto rojo) y una muestra de los
terminales guardados (puntos verdes), desde una cámara detrás de la estación, en el lado opuesto a su
eje de radiación, que mira al centro del anillo de 30 a 300 m. La posición, el acimut y el anillo salen
del meta.json del conjunto. Necesita Sionna y una GPU con OptiX.

Desde la raíz del repositorio:
  python figuras/cap4/despliegue_wedge.py --data_dir src/data/<conjunto> --salida figuras_salida
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src"))

import mitsuba as mi  # noqa: E402
from sionna.rt import Camera, Receiver  # noqa: E402

from loading import lista_shards  # noqa: E402
from tracing import build_scene, config_munich  # noqa: E402


def muestra_xy(data_dir, n, seed=0, reserva=3):
    """n posiciones [x, y] sorteadas sin repetir entre los terminales de los primeros shards, que se
    leen en orden hasta juntar reserva x n terminales."""
    xy = []
    for s in lista_shards(data_dir):
        xy.append(np.load(s)["xy"])
        if sum(len(a) for a in xy) >= n * reserva:
            break
    xy = np.concatenate(xy, 0)
    sel = np.random.default_rng(seed).choice(len(xy), size=min(n, len(xy)), replace=False)
    return xy[sel]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="data/rt_munich_dualpol_32p_r2_3gnb_273t_pil_400000ue")
    ap.add_argument("--salida", default="figuras_salida")
    ap.add_argument("--n_ue", type=int, default=400)
    ap.add_argument("--back", type=float, default=330.0, help="m detrás de la estación")
    ap.add_argument("--height", type=float, default=520.0, help="altura de la cámara (m)")
    ap.add_argument("--res", type=int, nargs=2, default=(1400, 1050))
    ap.add_argument("--ue_radius", type=float, default=2.5, help="radio del marcador de terminal (m)")
    ap.add_argument("--gnb_radius", type=float, default=7.0, help="radio del marcador de estación (m)")
    args = ap.parse_args()

    meta = json.load(open(os.path.join(args.data_dir, "meta.json")))
    g = np.asarray(meta["gnb_pos"], float)
    az = np.deg2rad(meta["gnb_azimuth_deg"])
    rmid = 0.5 * (meta["sector_r_min"] + meta["sector_r_max"])
    centro = g[:2] + rmid * np.array([np.cos(az), np.sin(az)])
    cam_xy = g[:2] - args.back * np.array([np.cos(az), np.sin(az)])

    cfg = config_munich(1, gnb_pos=tuple(g), gnb_azimuth_deg=meta["gnb_azimuth_deg"],
                        gnb_downtilt_deg=meta["gnb_downtilt_deg"], ue_height=meta["ue_height"])
    scene, _ = build_scene(cfg)
    for i, (x, y) in enumerate(muestra_xy(args.data_dir, args.n_ue)):
        scene.add(Receiver(f"ue{i}", position=[float(x), float(y), cfg.ue_height],
                           display_radius=args.ue_radius))
    for tx in scene.transmitters.values():
        tx.display_radius = args.gnb_radius
    cam = Camera(position=mi.Point3f(float(cam_xy[0]), float(cam_xy[1]), float(args.height)),
                 look_at=mi.Point3f(float(centro[0]), float(centro[1]), 0.0))
    os.makedirs(args.salida, exist_ok=True)
    out = os.path.join(args.salida, "meto_despliegue_wedge.png")
    scene.render_to_file(camera=cam, filename=out, num_samples=256, resolution=tuple(args.res),
                         show_devices=True, show_orientations=False)
    print(out)


if __name__ == "__main__":
    main()
