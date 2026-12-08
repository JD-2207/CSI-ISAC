"""Lectura de los conjuntos de shards (.npz + meta.json): los ficheros en orden, la carga en paralelo,
la estacion pedida y la potencia recibida (RSRP) con la que se quitan los terminales sin alcance.
"""

import glob
import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np

# RSRP minima de un terminal para contarlo como alcanzado: el Qrxlevmin mas bajo de TS 38.331
# (Q-RxLevMin, -70..-22 por 2 dBm) en el criterio S de TS 38.304 cl. 5.2.3.2
MIN_RSRP_DBM = -140.0

# potencia de la estacion por elemento de recurso: TR 38.843 Tabla 6.2.1-1 da 31 dBm/MHz (51 dBm en
# 100 MHz), repartidos entre las 12 x 273 subportadoras
P_RE_DBM = 31.0 + 10 * np.log10(100.0) - 10 * np.log10(12 * 273)


def lista_shards(data_dir):
    """Los shard_<n>.npz de `data_dir` en el orden de generacion, por el numero n y no por el texto.
    Un nombre sin numero va al final."""
    def clave(s):
        n = os.path.basename(s)[len("shard_"):-len(".npz")]
        return (int(n), "") if n.isdigit() else (float("inf"), n)
    return sorted(glob.glob(os.path.join(data_dir, "shard_*.npz")), key=clave)


def load_shards(data_dir, transform, fila0=False, conserva=None):
    """Carga los shard_*.npz de `data_dir` pasando el H de cada uno por `transform`.

    `transform(H)` (o `transform(H, a)` con `fila0`, siendo `a` la fila del conjunto del primer
    terminal del shard) devuelve una tupla de arrays por terminal; cada uno se copia, para todos los
    shards, en un array reservado de una vez. `conserva`: booleano (M,) sobre las filas del
    conjunto; solo se copian las filas con True. Los shards se procesan en hilos y se copian en su
    orden.

    Devuelve (tupla de arrays, xy float32 (M, 2) en metros, los (M,) o (M, n_gnb), indoor (M,));
    xy, los e indoor salen siempre enteros."""
    shards = lista_shards(data_dir)
    if not shards:
        raise FileNotFoundError(f"No shard_*.npz found in {data_dir}")
    # etiquetas de cada shard, abriendo y cerrando cada uno (muchos abiertos a la vez pasan del
    # limite de ficheros de Windows)
    xys, loss, inds = [], [], []
    for s in shards:
        with np.load(s) as z:
            loss.append(z["los"])
            xys.append(z["xy"])
            inds.append(z["indoor"])
    n = [l.shape[0] for l in loss]
    # fila del conjunto del primer terminal de cada shard
    ini = np.concatenate([[0], np.cumsum(n)[:-1]]).astype(np.int64)
    if conserva is not None:
        conserva = np.asarray(conserva, bool)
        assert conserva.shape == (sum(n),), f"conserva {conserva.shape} frente a {sum(n)} terminales"

    hilos = min(8, os.cpu_count() or 1)

    def lee(k):
        with np.load(shards[k]) as z:
            H_k = z["H"]
        return transform(H_k, int(ini[k])) if fila0 else transform(H_k)

    def en_orden():
        # como mucho 2 x hilos shards en vuelo, para acotar la memoria
        with ThreadPoolExecutor(hilos) as ex:
            vuelo = [ex.submit(lee, k) for k in range(min(2 * hilos, len(shards)))]
            for k in range(len(shards)):
                parts = vuelo[k].result()
                vuelo[k] = None
                if k + 2 * hilos < len(shards):
                    vuelo.append(ex.submit(lee, k + 2 * hilos))
                yield parts

    n_out = sum(n) if conserva is None else int(conserva.sum())
    H, a = None, 0
    for k, (parts, m) in enumerate(zip(en_orden(), n)):
        if conserva is not None:
            sel = conserva[ini[k]:ini[k] + m]
            parts = tuple(q[sel] for q in parts)
            m = int(sel.sum())
        # los arrays de salida se reservan con la forma del primer shard
        if H is None:
            H = tuple(np.empty((n_out,) + q.shape[1:], q.dtype) for q in parts)
        for out, q in zip(H, parts):
            out[a:a + m] = q
        a += m
    xy = np.concatenate(xys).astype(np.float32)
    los = np.concatenate(loss).astype(bool)
    indoor = np.concatenate(inds).astype(bool)
    return H, xy, los, indoor


def estacion0(x):
    """De un array de un shard, lo de la estacion 0: canal (m, n_rx, n_gnb, Na, L) -> (m, n_rx, Na, L);
    etiqueta (m, n_gnb) -> (m,). Lo de un conjunto de una estacion sale tal cual."""
    x = np.asarray(x)
    if x.ndim == 5:
        return x[:, :, 0]
    if x.ndim == 2:
        return x[:, 0]
    return x


def potencia_re(H, chunk=4096):
    """Potencia media por elemento de recurso de cada (terminal, estacion), con todos los taps. En la
    rejilla de los pilotos es la energia de los taps (Parseval) media sobre los pares de puertos.
    H (m, n_gnb, ..., 273) -> (m, n_gnb)."""
    m, n_gnb = H.shape[0], H.shape[1]
    out = np.empty((m, n_gnb))
    for a in range(0, m, chunk):
        H_tramo = H[a:a + chunk]
        out[a:a + chunk] = (np.abs(H_tramo.reshape(H_tramo.shape[0], n_gnb, -1, H_tramo.shape[-1])) ** 2).sum(-1).mean(-1)
    return out


def rsrp_dbm(pot):
    """RSRP en dBm de la potencia por elemento de recurso `pot` (lineal, la de `potencia_re`)."""
    return P_RE_DBM + 10 * np.log10(np.maximum(pot, 1e-300))
