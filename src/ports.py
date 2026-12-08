"""De los conjuntos en bruto a los de puertos, sin trazar: `virtualiza` junta las partes de 128
elementos en un conjunto de puertos (32 con n_vgroups = 2, rango 2) y `una_polarizacion` saca del de
32 puertos de doble polarizacion otro de 16 puertos V."""
import json
import os
import shutil
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor

import numpy as np

from loading import lista_shards
from virtualization import virtualiza_shard, virtualization_matrix


def virtualiza(src, out, n_ue, n_vgroups=2, por_shard=500, partes=None,
               solo_exteriores=False, reanuda=False, procesos=8):
    """Concatena en orden los conjuntos de 128 elementos de `src` y escribe en `out` (que se
    borra si existe) los primeros n_ue terminales con el eje de elementos pasado a puertos.

    Se conservan los dos puertos de terminal (rango 2). meta["n_pol"] = 2 indica que el eje de antena
    son dos bloques de puertos, uno por polarizacion. `partes` (terminales y semilla base de cada
    directorio de `src`) se anota en el meta.json junto con los terminales tomados de cada una.
    solo_exteriores salta los terminales con indoor True y falla si no llegan a n_ue. Los shards de
    entrada se pasan a puertos en `procesos` procesos (en orden) y los de salida se comprimen en
    hilos. reanuda: si `out` existe no se borra; se quita su ultimo shard (puede estar a medio
    escribir) y se sigue tras los terminales ya escritos."""
    hechos = []
    if reanuda and os.path.isdir(out):
        hechos = lista_shards(out)
        if hechos:
            os.remove(hechos.pop())
    elif os.path.isdir(out):
        shutil.rmtree(out)
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(src[0], "meta.json")) as f:
        meta = json.load(f)
    n_filas, n_cols = int(meta["n_tx_rows"]), int(meta["n_tx_cols"])
    V = virtualization_matrix(n_rows=n_filas, n_cols=n_cols, n_vgroups=n_vgroups)
    # una polarizacion: el bloque de la primera, 64 elementos y sus 16 puertos
    n_pol = 1 if meta.get("tx_polarization") == "V" else 2
    if n_pol == 1:
        V = V[:n_filas * n_cols, :n_cols * n_vgroups]
    n_port = V.shape[1]
    print(f"{' + '.join(src)}: {n_filas}x{n_cols} elementos x {n_pol} polarizaciones "
          f"-> {n_port} puertos ({n_cols}x{n_vgroups} por polarizacion)", flush=True)

    claves = ["H", "xy", "los", "indoor"]
    z0 = np.load(lista_shards(src[0])[0])
    claves += [k for k in ("direct", "toa") if k in z0.files]
    buf = {k: [] for k in claves}
    vistos = 0
    xy_lo = np.array([np.inf, np.inf])
    xy_hi = np.array([-np.inf, -np.inf])

    escritor = ThreadPoolExecutor(max_workers=4)
    pendientes = []

    def vuelca(forzar=False):
        nonlocal n_shard
        n = sum(len(x) for x in buf["H"])
        while n >= por_shard or (forzar and n > 0):
            todo = {k: np.concatenate(buf[k]) for k in buf}
            corte = min(por_shard, len(todo["H"]))
            pendientes.append(escritor.submit(np.savez_compressed, os.path.join(out, f"shard_{n_shard:05d}.npz"),
                                              **{k: v[:corte] for k, v in todo.items()}))
            for k in buf:
                buf[k] = [todo[k][corte:]]
            n_shard += 1
            n -= corte
        while len(pendientes) > 8:                  # no acumular shards sin escribir en memoria
            pendientes.pop(0).result()

    # terminales que se toman de cada fichero (solo se leen xy e indoor); al reanudar, los primeros
    # len(hechos) * por_shard ya estan escritos y solo cuentan para `tomados` y xy_min/xy_max
    n_shard = len(hechos)
    saltar = n_shard * por_shard
    ficheros = [(i, f) for i, d in enumerate(src) for f in lista_shards(d)]
    tomados = [0] * len(src)
    tareas = []
    for i, f in ficheros:
        resto = n_ue - vistos
        if resto <= 0:
            break
        z = np.load(f)
        xy = z["xy"]
        if solo_exteriores:
            filas = np.nonzero(~np.asarray(z["indoor"]).reshape(len(xy), -1)[:, 0].astype(bool))[0][:resto]
        else:
            filas = np.arange(min(len(xy), resto))
        if len(filas) == 0:
            continue
        vistos += len(filas)
        tomados[i] += len(filas)
        k = min(saltar, len(filas))
        if k:
            xy_lo = np.minimum(xy_lo, xy[filas[:k]].min(axis=0))
            xy_hi = np.maximum(xy_hi, xy[filas[:k]].max(axis=0))
            saltar -= k
            filas = filas[k:]
        if len(filas):
            tareas.append((f, V, claves, filas))
    print(f"{len(ficheros)} shards de entrada, {n_shard} de salida ya escritos; quedan "
          f"{sum(len(x[-1]) for x in tareas)} terminales en {procesos} procesos", flush=True)

    hecho = n_shard * por_shard
    with ProcessPoolExecutor(max_workers=procesos) as pool:
        for r in pool.map(virtualiza_shard, tareas, chunksize=4):
            for k in claves:
                buf[k].append(r[k])
            xy_lo = np.minimum(xy_lo, r["xy"].min(axis=0))
            xy_hi = np.maximum(xy_hi, r["xy"].max(axis=0))
            antes = hecho
            hecho += len(r["H"])
            vuelca()
            if hecho // 10000 > antes // 10000:
                print(f"  {hecho} terminales", flush=True)
    vuelca(forzar=True)
    for x in pendientes:
        x.result()
    escritor.shutdown()
    print(f"terminales {vistos} | {n_shard} tramos de {por_shard} | por parte {tomados}", flush=True)
    if solo_exteriores and vistos < n_ue:
        raise SystemExit(f"solo {vistos} exteriores de {n_ue}: faltan terminales en las partes")

    nuevo = dict(meta)
    nuevo.update({
        "n_tx_rows": n_cols,                  # N1 horizontal: una columna fisica -> un puerto
        "n_tx_cols": n_vgroups,               # N2 vertical: grupos de elementos por columna
        "n_pol": n_pol,
        "n_tx": int(n_port),
        "n_rx": 1,
        "n_rx_ant": int(meta.get("n_rx_ant", 1)),
        "virtualizado_desde": {
            "conjunto": src if len(src) > 1 else src[0],
            "elementos": int(V.shape[0]),
            "elementos_por_puerto": int(n_filas // n_vgroups),
            "puerto_de_terminal_conservado": "todos",
            "puertos_de_terminal_descartados": 0,
        },
    })
    if "xy_min" not in nuevo:
        nuevo["xy_min"] = [float(xy_lo[0]), float(xy_lo[1])]
        nuevo["xy_max"] = [float(xy_hi[0]), float(xy_hi[1])]
    nuevo["n_kept"] = int(vistos)
    nuevo["solo_exteriores"] = bool(solo_exteriores)
    if partes:
        nuevo["partes"] = [{"conjunto": d, "n_ue": int(n), "semilla_base": int(b), "tomados": int(t)}
                           for d, (n, b), t in zip(src, partes, tomados)]
    with open(os.path.join(out, "meta.json"), "w") as f:
        json.dump(nuevo, f, indent=2)
    print(f"escrito en {out}  |  n_tx_rows={nuevo['n_tx_rows']} n_tx_cols={nuevo['n_tx_cols']} "
          f"n_pol={n_pol} n_tx={n_port}", flush=True)


def una_polarizacion(src, out, n_ue, semilla=0, por_shard=500, solo_exteriores=False, estacion=None):
    """Del conjunto de 32 puertos de doble polarizacion `src` (rango 2), el de 16 puertos V y un
    puerto de terminal, con n_ue terminales sorteados (semilla) entre todos. Con la polarizacion
    "cross" de Sionna (elementos a -45 y +45 grados) el elemento V es la suma de los dos entre raiz
    de 2, en la estacion y en el terminal; como los pesos de virtualizacion son los mismos en las
    dos polarizaciones se combina sobre los puertos: H16 = (H32[:16] + H32[16:]) / raiz 2.
    `out` se borra si existe. solo_exteriores sortea solo entre los terminales con indoor False.
    estacion: de un conjunto de varias estaciones, el de una sola, la pedida; solo son candidatos
    los terminales a los que llega algun camino suyo (toa finito)."""
    if os.path.isdir(out):
        shutil.rmtree(out)
    os.makedirs(out)
    with open(os.path.join(src, "meta.json")) as f:
        meta = json.load(f)
    assert int(meta.get("n_pol", 1)) == 2 and int(meta.get("n_tx", 0)) == 32, "pide el de 32 puertos"
    n_gnb = int(meta.get("n_gnb", 1))
    assert (n_gnb == 1) == (estacion is None), "con varias estaciones hay que pedir una (--estacion)"
    ficheros = lista_shards(src)
    tam = [len(np.load(f)["xy"]) for f in ficheros]
    total = int(sum(tam))
    llega = np.ones(total, bool)
    if n_gnb > 1:
        llega = np.concatenate([np.isfinite(np.load(f)["toa"][:, estacion]) for f in ficheros])
    if solo_exteriores:
        exterior = np.concatenate([~np.asarray(np.load(f)["indoor"]).reshape(m, -1)[:, 0].astype(bool)
                                   for f, m in zip(ficheros, tam)])
        candidatos = np.nonzero(exterior & llega)[0]
        if len(candidatos) < n_ue:
            raise SystemExit(f"solo {len(candidatos)} exteriores de {n_ue} en {src}")
        elegidos = np.sort(np.random.default_rng(semilla).choice(candidatos, n_ue, replace=False))
    elif n_gnb > 1:
        candidatos = np.nonzero(llega)[0]
        elegidos = np.sort(np.random.default_rng(semilla).choice(candidatos, min(n_ue, len(candidatos)),
                                                                 replace=False))
    else:
        candidatos = np.arange(total)
        elegidos = np.sort(np.random.default_rng(semilla).choice(total, min(n_ue, total), replace=False))
    print(f"{src}: {total} terminales ({len(candidatos)} candidatos), se toman {len(elegidos)} "
          f"(semilla {semilla})", flush=True)
    buf, n_shard, a = {}, 0, 0
    xy_lo = np.array([np.inf, np.inf])
    xy_hi = np.array([-np.inf, -np.inf])
    for f, m in zip(ficheros, tam):
        filas = elegidos[(elegidos >= a) & (elegidos < a + m)] - a
        a += m
        if len(filas) == 0:
            continue
        z = np.load(f)
        H = z["H"][filas]                                   # (k, 2, [n_gnb,] 32, L)
        if n_gnb > 1:
            H = H[:, :, estacion]
        H = (H[:, 0] + H[:, 1]) / np.sqrt(2.0)              # terminal V
        H = (H[:, :16] + H[:, 16:]) / np.sqrt(2.0)          # estacion V, 16 puertos
        partes = {"H": H.astype(np.complex64)}
        for k in z.files:
            if k != "H":
                partes[k] = z[k][filas]
                if n_gnb > 1 and k in ("los", "direct"):        # (k, n_gnb) -> (k,)
                    partes[k] = partes[k][:, estacion]
                elif n_gnb > 1 and k == "toa":                  # (k, n_gnb) -> (k, 1)
                    partes[k] = partes[k][:, estacion:estacion + 1]
        for k, v in partes.items():
            buf.setdefault(k, []).append(v)
        xy_lo = np.minimum(xy_lo, partes["xy"].min(axis=0))
        xy_hi = np.maximum(xy_hi, partes["xy"].max(axis=0))
        while sum(len(x) for x in buf["H"]) >= por_shard:
            todo = {k: np.concatenate(v) for k, v in buf.items()}
            np.savez_compressed(os.path.join(out, f"shard_{n_shard:05d}.npz"),
                                **{k: v[:por_shard] for k, v in todo.items()})
            buf = {k: [v[por_shard:]] for k, v in todo.items()}
            n_shard += 1
    if buf and sum(len(x) for x in buf["H"]):
        todo = {k: np.concatenate(v) for k, v in buf.items()}
        np.savez_compressed(os.path.join(out, f"shard_{n_shard:05d}.npz"), **todo)
        n_shard += 1
    nuevo = dict(meta)
    nuevo.update({"n_pol": 1, "n_tx": 16, "n_rx": 1, "n_rx_ant": 1,
                  "tx_polarization": "V", "rx_polarization": "V",
                  "xy_min": [float(xy_lo[0]), float(xy_lo[1])],
                  "xy_max": [float(xy_hi[0]), float(xy_hi[1])], "n_kept": int(len(elegidos)),
                  "solo_exteriores": bool(solo_exteriores),
                  "una_polarizacion_desde": {"conjunto": src, "semilla": int(semilla),
                                             "terminales_de_origen": total,
                                             "candidatos": int(len(candidatos)),
                                             "estacion": estacion}})
    if n_gnb > 1:                                               # el meta de una estacion: la pedida
        g = meta["gnbs"][estacion]
        nuevo.update({"n_gnb": 1, "gnbs": [g], "gnb_pos": g["pos"], "gnb_azimuth_deg": g["azimuth_deg"],
                      "gnb_downtilt_deg": g["downtilt_deg"]})
    with open(os.path.join(out, "meta.json"), "w") as f:
        json.dump(nuevo, f, indent=2)
    print(f"escrito en {out}: {len(elegidos)} terminales, {n_shard} tramos, 16 puertos V", flush=True)
