"""Por qué la difracción apenas cambia el canal de Múnich.

Dos medidas sobre las mismas posiciones de la estación 0:

  1. Parte difractada: con la difracción activada, la fracción de la potencia recibida por cada
     terminal que llega por caminos con al menos una difracción (InteractionType.DIFFRACTION), por grupos
     de visión directa geométrica y de camino recto.
  2. Ruido de muestreo: el cambio relativo del canal entre dos ejecuciones sin difracción que solo se
     diferencian en la semilla del trazador, frente al cambio entre sin y con difracción con la misma
     semilla. Si son parecidos, la mayor parte del cambio observado entre conjuntos es ruido de muestreo.

Los taps son los de la sinc a 100 MHz, 64 taps (H_l = suma de a_i sinc(l - B tau_i)). Necesita Sionna y
una GPU con OptiX.

Desde la raíz del repositorio:
  python figuras/anexo/difraccion_potencia.py --n_ue 200 --salida resultados
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src"))
from sionna.rt import Receiver  # noqa: E402
from sionna.rt.constants import InteractionType  # noqa: E402

from tracing import (LOS_TOL_S, SAMPLES_PER_SRC, build_scene, config_munich, sample_positions,  # noqa: E402
                     indoor_flags, _first_path_toa, _los_flags, _los_geometric)

BANDA, N_TAPS = 100e6, 64


def taps_sinc(paths, bandwidth=BANDA, n_taps=N_TAPS, lag_chunk=32):
    """Taps de la sinc a `bandwidth` calculados con torch desde paths.cir, por tramos de `lag_chunk`
    retardos. Devuelve (rx, rx_ant, tx, tx_ant, tiempo, n_taps) complex64."""
    import torch
    import drjit
    a, tau = paths.cir(sampling_frequency=bandwidth, normalize_delays=True, out_type="torch")
    partes = []
    for l0 in range(0, n_taps, lag_chunk):
        l = torch.arange(l0, min(n_taps, l0 + lag_chunk), device=tau.device, dtype=torch.float32)
        g = torch.sinc(l - tau[..., None] * bandwidth).to(a.dtype)       # (rx, tx, caminos, tramo)
        partes.append(torch.einsum("rstupk,rtpl->rstukl", a, g).cpu().numpy())
    del a, tau, g
    torch.cuda.empty_cache()
    drjit.flush_malloc_cache()
    return np.concatenate(partes, axis=-1).astype(np.complex64)


def traza(scene, solver, cfg, xy):
    """Traza los terminales de `xy` y devuelve sus taps, la potencia por camino, qué caminos tienen
    una difracción y el indicador de camino recto."""
    nombres = []
    for i, (x, y) in enumerate(xy):
        scene.add(Receiver(f"rx{i}", position=[float(x), float(y), cfg.ue_height]))
        nombres.append(f"rx{i}")
    p = solver(scene, max_depth=cfg.max_depth, los=True, specular_reflection=True,
               diffuse_reflection=True, refraction=True, diffraction=cfg.diffraction,
               edge_diffraction=False, samples_per_src=SAMPLES_PER_SRC,
               synthetic_array=True, seed=cfg.seed)
    H = taps_sinc(p)[:, :, 0, :, 0, :]
    a_re, a_im = p.a
    pw = (np.asarray(a_re) ** 2 + np.asarray(a_im) ** 2).sum(axis=(1, 3))[:, 0]   # (rx, caminos)
    inter = np.asarray(p.interactions)[:, :, 0, :]                                  # (profundidad, rx, caminos)
    valid = np.asarray(p.valid)[:, 0, :]
    diff = ((inter & int(InteractionType.DIFFRACTION)) > 0).any(axis=0) & valid
    ue = np.column_stack([xy, np.full(len(xy), cfg.ue_height)])
    directo = _los_flags(_first_path_toa(p, len(xy), 1), [cfg.gnb_pos], ue, LOS_TOL_S)[:, 0]
    for n in nombres:
        scene.remove(n)
    return H, pw * valid, diff, directo


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_ue", type=int, default=200)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--salida", default="resultados")
    args = ap.parse_args()

    runs = {"off_s1": (False, 1), "off_s2": (False, 2), "on_s1": (True, 1)}
    base = config_munich(1, seed=1)
    scene0, _ = build_scene(base)
    xy = sample_positions(base, scene0, args.n_ue, np.random.default_rng(777))
    ue0 = np.column_stack([xy, np.full(len(xy), base.ue_height)]).astype(np.float64)
    los = _los_geometric(scene0, [base.gnb_pos], ue0)[:, 0]
    ind = indoor_flags(scene0, xy, base.ue_height)

    H, share, directo = {}, None, None
    for tag, (dif, sd) in runs.items():
        cfg = config_munich(1, diffraction=dif, seed=sd)
        scene, solver = build_scene(cfg)
        hs, sh, dr = [], [], []
        for b in range(0, len(xy), args.batch):
            h, pw, dmask, d = traza(scene, solver, cfg, xy[b:b + args.batch])
            hs.append(h)
            tot = pw.sum(1)
            sh.append(np.where(tot > 0, (pw * dmask).sum(1) / np.maximum(tot, 1e-300), np.nan))
            dr.append(d)
        H[tag] = np.concatenate(hs)
        if tag == "on_s1":
            share = np.concatenate(sh)
            directo = np.concatenate(dr)
        print(tag, "hecho", flush=True)

    def rel(a, b):
        na = np.linalg.norm(a.reshape(len(a), -1), axis=1)
        return np.linalg.norm((a - b).reshape(len(a), -1), axis=1) / np.maximum(na, 1e-300), na > 0

    r_noise, ok1 = rel(H["off_s1"], H["off_s2"])
    r_diff, ok2 = rel(H["off_s1"], H["on_s1"])
    ok = ok1 & ok2
    pw = lambda h: 20 * np.log10(np.maximum(np.linalg.norm(h.reshape(len(h), -1), axis=1), 1e-300))
    dp_noise = (pw(H["off_s2"]) - pw(H["off_s1"]))[ok]
    dp_diff = (pw(H["on_s1"]) - pw(H["off_s1"]))[ok]

    s = share[np.isfinite(share)]
    grupos = {"LOS": los, "NLOS_con_directo": ~los & directo, "NLOS_sin_directo": ~los & ~directo,
              "NLOS_exterior": ~los & ~ind}
    res = {"n_ue": int(len(xy)),
           "share_all": {"p50": float(np.median(s)), "p90": float(np.percentile(s, 90)),
                         "max": float(s.max()), "frac_ue_gt_10pc": float(np.mean(s > 0.10)),
                         "frac_ue_gt_1pc": float(np.mean(s > 0.01))},
           "share_by_group": {},
           "rel_change_seed_only": {"p50": float(np.median(r_noise[ok])), "p90": float(np.percentile(r_noise[ok], 90))},
           "rel_change_diffraction": {"p50": float(np.median(r_diff[ok])), "p90": float(np.percentile(r_diff[ok], 90))},
           "dpow_db_seed_only": {"p50": float(np.median(dp_noise)), "p90": float(np.percentile(dp_noise, 90))},
           "dpow_db_diffraction": {"p50": float(np.median(dp_diff)), "p90": float(np.percentile(dp_diff, 90))}}
    for g, m in grupos.items():
        v = share[m & np.isfinite(share)]
        if len(v):
            res["share_by_group"][g] = {"n": int(len(v)), "p50": float(np.median(v)),
                                        "p90": float(np.percentile(v, 90)), "max": float(v.max())}
    os.makedirs(args.salida, exist_ok=True)
    json.dump(res, open(os.path.join(args.salida, "difraccion_potencia.json"), "w"), indent=2)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
