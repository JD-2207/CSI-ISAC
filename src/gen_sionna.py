"""Generacion de los conjuntos de Munich con Sionna 2.0.1 RT: la orden y el reparto en tramos.

    python gen_sionna.py conjunto --gnb 3 --partes 92500:700 92500:800

El trazado esta en tracing.py y el paso de los conjuntos en bruto a puertos en ports.py. Ejecutar
desde src/ en el entorno con sionna 2.0.1.
"""
import argparse
import glob
import json
import os
import re
import subprocess
import sys
import time

import numpy as np

from tracing import N_RB, RTSceneConfig, config_munich, generate_dataset, meta_dict
from ports import una_polarizacion, virtualiza


def _fmt_hms(seconds):
    seconds = max(0, int(seconds))
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    return f"{h:d}h{m:02d}m{s:02d}s"


def _cfg_de_args(args, n_ue, seed) -> RTSceneConfig:
    cfg = config_munich(args.gnb, n_ue_total=n_ue, seed=seed, batch_size=args.batch_size)
    if args.diffraction:
        cfg.diffraction = True
    if args.pol == "V":
        cfg.tx_polarization = cfg.rx_polarization = "V"
    if args.max_depth:
        cfg.max_depth = args.max_depth
    if args.sin_refraccion:
        cfg.refraction = False
    if args.difusa_asu:
        # difusa de asu_campus_3p5 de DeepMIMO (Wireless InSite): S 0,2, retrodispersion
        # alpha_r = alpha_i = 4, lambda = 0,75 y XPD 0,4
        cfg.scattering_coefficient = 0.2
        cfg.scattering_pattern = (4, 4, 0.75)
        cfg.xpd_coefficient = 0.4
    return cfg


def genera_tramo(cfg: RTSceneConfig, out_dir: str, shard_offset: int) -> int:
    """Un tramo en este proceso: traza cfg.n_ue_total terminales con cfg.seed y guarda
    shard_{shard_offset + i:04d}.npz; reescribe meta.json. Devuelve los terminales guardados."""
    os.makedirs(out_dir, exist_ok=True)
    print(f"tramo: {cfg.n_ue_total} terminales | semilla {cfg.seed} | shard inicial "
          f"{shard_offset} | gNB {cfg.n_tx} elementos x {cfg.n_gnb} | terminal "
          f"{cfg.n_rx_ant} puertos -> {out_dir}", flush=True)
    t0 = time.time()
    n_kept = n_los = n_indoor = n_shard = 0
    for i, b in enumerate(generate_dataset(cfg)):
        if len(b["xy"]) == 0:
            continue
        idx = shard_offset + i
        np.savez_compressed(os.path.join(out_dir, f"shard_{idx:04d}.npz"), **b)
        n_kept += len(b["xy"])
        n_los += int(b["los"].sum())
        n_indoor += int(b["indoor"].sum())
        n_shard = idx + 1
        if i % 50 == 0:
            el = time.time() - t0
            print(f"PROGRESS {n_kept}/{cfg.n_ue_total} | {n_kept / max(el, 1e-9):4.1f} UE/s "
                  f"| elapsed {_fmt_hms(el)}", flush=True)
    el = time.time() - t0
    print(f"CHUNK DONE kept={n_kept} los={n_los} indoor={n_indoor} next_shard={n_shard} "
          f"elapsed={_fmt_hms(el)} rate={n_kept / max(el, 1e-9):.2f}", flush=True)
    meta = meta_dict(cfg)
    meta.update(chunked=True, last_chunk_seed=cfg.seed)
    with open(os.path.join(out_dir, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    return n_kept


def _cuenta_ue(d):
    n = 0
    for f in glob.glob(os.path.join(d, "shard_*.npz")):
        try:
            n += len(np.load(f)["xy"])
        except Exception:
            pass
    return n


def _mayor_indice(d):
    idx = [int(m.group(1)) for f in os.listdir(d) if (m := re.fullmatch(r"shard_(\d+)\.npz", f))] \
        if os.path.isdir(d) else []
    return max(idx) if idx else None


def _opciones_tramo(args):
    o = ["--gnb", str(args.gnb), "--batch_size", str(args.batch_size)]
    if args.diffraction:
        o += ["--diffraction"]
    o += ["--pol", args.pol]
    if args.max_depth:
        o += ["--max_depth", str(args.max_depth)]
    if args.sin_refraccion:
        o += ["--sin_refraccion"]
    if args.difusa_asu:
        o += ["--difusa_asu"]
    return o


def genera(objetivo, por_tramo, out_dir, base_semilla, args):
    """Genera `objetivo` terminales en `out_dir` por tramos, cada uno en un proceso nuevo.

    Semilla del tramo = base_semilla + numero de tramo (las bases de cada parte no deben solaparse).
    El desplazamiento de shards es el mayor indice existente + 1, porque un lote sin terminales
    guardados deja un hueco en la numeracion. Reanuda si ya hay shards, saltando las semillas ya
    usadas (apuntadas en out_dir/semillas_tramos.txt), y se detiene si un tramo falla o no anade
    nada."""
    hechos = _cuenta_ue(out_dir)
    print(f"{time.strftime('%H:%M')} ya hay {hechos} terminales en {out_dir}", flush=True)
    os.makedirs(out_dir, exist_ok=True)
    f_sem = os.path.join(out_dir, "semillas_tramos.txt")
    usadas = set(int(s) for s in open(f_sem).read().split()) if os.path.exists(f_sem) else set()
    tramo = 0
    while hechos < objetivo:
        tramo += 1
        while base_semilla + tramo in usadas:
            tramo += 1
        semilla = base_semilla + tramo
        usadas.add(semilla)
        with open(f_sem, "a") as f:
            f.write(f"{semilla}\n")
        ult = _mayor_indice(out_dir)
        offset = 0 if ult is None else ult + 1
        pide = min(objetivo - hechos, por_tramo)
        print(f"{time.strftime('%H:%M')} tramo {tramo}: pide {pide}, semilla {semilla}, "
              f"offset {offset}", flush=True)
        rc = subprocess.call([sys.executable, "-u", os.path.abspath(__file__), "tramo",
                              "--n_ue", str(pide), "--seed", str(semilla),
                              "--shard_offset", str(offset), "--out_dir", out_dir]
                             + _opciones_tramo(args))
        if rc != 0:
            raise SystemExit(f"FALLO en el tramo {tramo} (codigo {rc}); se detiene")
        antes, hechos = hechos, _cuenta_ue(out_dir)
        print(f"{time.strftime('%H:%M')} tramo {tramo} hecho: +{hechos - antes} -> "
              f"{hechos}/{objetivo}", flush=True)
        if hechos <= antes:
            raise SystemExit("el tramo no ha anadido nada; se detiene")
    print(f"{time.strftime('%H:%M')} TERMINADO: {hechos} terminales en {out_dir}", flush=True)


def _nombres(args, partes):
    """Directorios de las partes en bruto y del conjunto final:
    rt_munich_128ant_dualpol[_3gnb]_273t[_mecanismos]_pil_<n>ue (la primera parte) / _ext<n>ue (las
    demas) y rt_munich_dualpol_32p_r2[_3gnb]_273t[_mecanismos]_pil_<total>ue. Con --pol V,
    rt_munich_64ant_V... y rt_munich_V16p..."""
    g = "" if args.gnb == 1 else f"_{args.gnb}gnb"
    t = f"_{N_RB}t"
    m = ((f"_p{args.max_depth}" if args.max_depth else "") + ("_difr" if args.diffraction else "")
         + ("_sinrefr" if args.sin_refraccion else "") + ("_difasu" if args.difusa_asu else "") + "_pil")
    total = args.n_final or sum(n for n, _ in partes)
    x = "_exteriores" if args.solo_exteriores else ""
    if args.pol == "V":
        crudos = [os.path.join(args.data_root, f"rt_munich_64ant_V{g}{t}{m}_"
                               f"{'' if k == 0 else 'ext'}{n}ue") for k, (n, _) in enumerate(partes)]
        return crudos, os.path.join(args.data_root, f"rt_munich_V16p{g}{t}{m}_{total}ue{x}")
    crudos = [os.path.join(args.data_root, f"rt_munich_128ant_dualpol{g}{t}{m}_"
                           f"{'' if k == 0 else 'ext'}{n}ue") for k, (n, _) in enumerate(partes)]
    final = os.path.join(args.data_root, f"rt_munich_dualpol_32p_r2{g}{t}{m}_{total}ue{x}")
    return crudos, final


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="orden", required=True)

    def opciones_traza(p):
        p.add_argument("--gnb", type=int, default=1, choices=(1, 3))
        p.add_argument("--batch_size", type=int, default=8)
        p.add_argument("--diffraction", action="store_true",
                       help="activa la difraccion del trazador (por defecto desactivada)")
        p.add_argument("--pol", default="cross", choices=("cross", "V"),
                       help="polarizacion de la estacion y del terminal: cross (128 elementos y 2 "
                            "puertos) o V (64 elementos y 1 puerto)")
        p.add_argument("--max_depth", type=int, default=None, help="interacciones (por defecto 10)")
        p.add_argument("--sin_refraccion", action="store_true", help="sin refraccion")
        p.add_argument("--difusa_asu", action="store_true",
                       help="difusa de asu_campus_3p5 de DeepMIMO: S 0,2, retrodispersion 4/4/0,75, XPD 0,4")

    p = sub.add_parser("conjunto", help="genera las partes por tramos y virtualiza (cadena entera)")
    p.add_argument("--partes", nargs="+", required=True,
                   help="terminales:semilla_base de cada parte, p. ej. 100000:200 20000:400")
    p.add_argument("--por_tramo", type=int, default=8000)
    p.add_argument("--data_root", default="data")
    p.add_argument("--n_final", type=int, default=None,
                   help="terminales del conjunto final (por defecto la suma de las partes)")
    p.add_argument("--solo_exteriores", action="store_true",
                   help="el conjunto final solo con terminales exteriores (indoor False)")
    p.add_argument("--reanuda", action="store_true", help="la virtualizacion sigue tras los shards ya escritos")
    p.add_argument("--procesos", type=int, default=8, help="procesos de la virtualizacion")
    opciones_traza(p)

    p = sub.add_parser("genera", help="una parte por tramos, cada uno en un proceso nuevo")
    p.add_argument("--n_ue", type=int, required=True, help="terminales objetivo de la parte")
    p.add_argument("--base_semilla", type=int, required=True)
    p.add_argument("--out_dir", required=True)
    p.add_argument("--por_tramo", type=int, default=8000)
    opciones_traza(p)

    p = sub.add_parser("tramo", help="un tramo en este proceso (lo llama `genera`)")
    p.add_argument("--n_ue", type=int, required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--shard_offset", type=int, default=0)
    p.add_argument("--out_dir", required=True)
    opciones_traza(p)

    p = sub.add_parser("virtualiza", help="128 elementos -> puertos")
    p.add_argument("--reanuda", action="store_true", help="sigue tras los shards ya escritos en --out")
    p.add_argument("--procesos", type=int, default=8)
    p.add_argument("--src", nargs="+", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--n_ue", type=int, required=True)
    p.add_argument("--n_vgroups", type=int, default=2,
                   help="grupos verticales de elementos por columna: 2 da 32 puertos, 4 da 64")
    p.add_argument("--solo_exteriores", action="store_true")

    p = sub.add_parser("una_pol", help="32 puertos de doble polarizacion -> 16 puertos V (sin trazar)")
    p.add_argument("--src", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--n_ue", type=int, required=True)
    p.add_argument("--semilla", type=int, default=0)
    p.add_argument("--solo_exteriores", action="store_true")
    p.add_argument("--estacion", type=int, default=None, help="de un conjunto de varias estaciones, cual")

    args = ap.parse_args()
    if args.orden == "tramo":
        genera_tramo(_cfg_de_args(args, args.n_ue, args.seed), args.out_dir, args.shard_offset)
    elif args.orden == "genera":
        genera(args.n_ue, args.por_tramo, args.out_dir, args.base_semilla, args)
    elif args.orden == "virtualiza":
        virtualiza(args.src, args.out, args.n_ue, args.n_vgroups,
                   solo_exteriores=args.solo_exteriores, reanuda=args.reanuda, procesos=args.procesos)
    elif args.orden == "una_pol":
        una_polarizacion(args.src, args.out, args.n_ue, args.semilla, solo_exteriores=args.solo_exteriores,
                         estacion=args.estacion)
    else:
        partes = [tuple(int(x) for x in s.split(":")) for s in args.partes]
        crudos, final = _nombres(args, partes)
        for (n, base), d in zip(partes, crudos):
            genera(n, args.por_tramo, d, base, args)
        virtualiza(crudos, final, args.n_final or sum(n for n, _ in partes), partes=partes,
                   solo_exteriores=args.solo_exteriores, reanuda=args.reanuda, procesos=args.procesos)


if __name__ == "__main__":
    main()
