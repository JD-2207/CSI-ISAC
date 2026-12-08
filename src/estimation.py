"""La rejilla de la CSI-RS (273 bloques de 12 subportadoras de 30 kHz) y la estimacion del canal en
ella: el ruido de estimacion por bloques de terminales con semilla fija, el estimador del modelo de
36.897 y la estimacion de filas sueltas para la evaluacion. Solo numpy.
"""

import json
import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from loading import MIN_RSRP_DBM, estacion0, lista_shards, potencia_re, rsrp_dbm

N_RB = 273                               # bloques de recursos de la rejilla de pilotos
SCS = 30e3                               # separacion entre subportadoras, Hz
CDM_LEN = 8                              # longitud del CDM de la CSI-RS
BLOQUE_RUIDO = 256                       # terminales por bloque del sorteo del ruido de estimacion


def ruido_bloque(est_seed, k, shape):
    """Ruido gaussiano complejo de varianza 2 (1 por parte) del bloque k de BLOQUE_RUIDO terminales,
    con su propio generador default_rng([seed, k]): el ruido de cada terminal solo depende de la
    semilla y de su fila."""
    g = np.random.default_rng([int(est_seed), int(k)])
    e = np.empty(shape, np.complex64)
    e.real = g.standard_normal(shape, np.float32)
    e.imag = g.standard_normal(shape, np.float32)
    return e


def estimate_channel(H, est_snr_db, est_seed=0, p_ref=None, n_keep=None, repr_fn=None, n_out=None,
                     domain="taps", fila0=0, n_total=None):
    """Error de estimacion de la CSI-RS: modelo de TR 38.843 Tabla 6.2.1-1, tomado de TR 36.897
    Tabla A.1-2, H~ = alpha (H + E) con var(E) = 1 / (SINR * Delta) y alpha = sqrt(1 / (1 + var(E))).

    H esta en la rejilla de los pilotos (273 taps), donde la matriz de pilotos es una DFT y la
    cuenta se hace en los taps:
      1. la potencia por elemento de recurso de cada terminal es la energia de sus taps (Parseval);
      2. el ruido blanco por elemento de recurso, a `est_snr_db` respecto a la potencia `p_ref` (sin
         darla, la mediana de los terminales pasados), se divide por CDM_LEN por el desensanchado y
         es, en los taps, ruido blanco de varianza s2 / 273;
      3. la estimacion es alpha (H + e) en los taps; su ventana, los n_keep primeros (LS truncado).
         Con domain="rb", la misma medida por bloque, alpha A (H + e).

    `repr_fn`, `n_out`: por tramos, la estimacion pasa por `repr_fn` y se recorta a n_out. Con
    domain="rb" (exige repr_fn), a repr_fn va la estimacion por bloque.
    `fila0`, `n_total`: H son las filas fila0 .. fila0 + M - 1 de un conjunto de n_total terminales;
    el ruido de cada fila es el de su bloque de BLOQUE_RUIDO filas (`ruido_bloque`), asi que estimar
    por shards, con p_ref dado, da el mismo ruido que estimar el conjunto de una vez.

    Devuelve (estimacion (M, ..., n_keep o n_out), norm (M,), mse (M,)): norm es la norma de la
    estimacion con todos los taps (por bloque, dividida por sqrt(273)) y mse el error relativo de lo
    devuelto."""
    assert domain in ("taps", "rb"), domain
    assert domain == "taps" or repr_fn is not None, "domain='rb' pide repr_fn"
    L = H.shape[-1]
    assert L == N_RB, f"el canal tiene que estar en la rejilla de los pilotos ({N_RB} taps)"
    M = H.shape[0]
    K = L if n_keep is None else min(int(n_keep), L)
    # los ejes intermedios en uno de pares (puerto de terminal x puerto de estacion)
    H_pairs = H.reshape(M, -1, L)
    pot = potencia_re(H_pairs[:, None])[:, 0]
    if p_ref is None:
        p_ref = float(np.median(pot))
    noise_var_cdm = p_ref / 10.0 ** (est_snr_db / 10.0) / CDM_LEN
    alpha = 1.0 / np.sqrt(1.0 + noise_var_cdm / np.maximum(pot, 1e-300))
    # desviacion por tap y por parte (real o imaginaria)
    sd = np.sqrt(noise_var_cdm / L / 2.0)
    A = rb_matrix(L, ancho_pilotos()) if domain == "rb" else None

    n_last = K if (repr_fn is None or n_out is None) else int(n_out)
    out = np.empty(H_pairs.shape[:2] + (n_last,), H.dtype)
    norm = np.empty(M)
    mse = np.empty(M)
    chunk = BLOQUE_RUIDO
    fila0 = int(fila0)
    n_total = M if n_total is None else int(n_total)
    assert 0 <= fila0 and fila0 + M <= n_total, f"filas {fila0}..{fila0 + M} fuera de {n_total}"

    def tramo(k):
        # bloque k del ruido: filas g0..g1 del conjunto, de las que las de H son a..b
        g0, g1 = k * chunk, min((k + 1) * chunk, n_total)
        lo, hi = max(g0, fila0), min(g1, fila0 + M)
        a, b = lo - fila0, hi - fila0
        H_tramo = H_pairs[a:b]
        # el bloque se sortea entero (su forma fija el ruido de cada fila) y se toman sus filas
        e = sd * ruido_bloque(est_seed, k, (g1 - g0,) + H_pairs.shape[1:])[lo - g0:hi - g0]
        al = alpha[a:b, None, None]
        if domain == "rb":
            Hf, Hf_est = H_tramo @ A.T, ((H_tramo + e) @ A.T) * al
            mse[a:b] = ((np.abs(Hf_est - Hf) ** 2).sum(axis=(1, 2))
                        / np.maximum((np.abs(Hf) ** 2).sum(axis=(1, 2)), 1e-30))
            norm[a:b] = (np.linalg.norm(Hf_est.reshape(Hf_est.shape[0], -1), axis=1)
                         / np.sqrt(N_RB))
            Hf_est = Hf_est.astype(H.dtype).reshape((Hf_est.shape[0],) + H.shape[1:-1] + (N_RB,))
            out[a:b] = repr_fn(Hf_est)[..., :n_last].reshape(Hf_est.shape[0], -1, n_last)
            return
        H_est_todos = (H_tramo + e) * al
        norm[a:b] = np.linalg.norm(H_est_todos.reshape(H_est_todos.shape[0], -1), axis=1)
        H_est = H_est_todos[..., :K]
        mse[a:b] = ((np.abs(H_est - H_tramo[..., :K]) ** 2).sum(axis=(1, 2))
                    / np.maximum((np.abs(H_tramo[..., :K]) ** 2).sum(axis=(1, 2)), 1e-30))
        if repr_fn is None:
            out[a:b] = H_est.astype(H.dtype)
            return
        # representacion sobre los L taps, recortada a n_out
        H_est = H_est.astype(H.dtype)
        rep = repr_fn(H_est.reshape((H_est.shape[0],) + H.shape[1:-1] + (L,)))[..., :n_last]
        out[a:b] = rep.reshape(H_est.shape[0], -1, n_last)

    bloques = range(fila0 // chunk, (fila0 + M - 1) // chunk + 1) if M else range(0)
    # cada tramo escribe solo sus filas de out, norm y mse
    with ThreadPoolExecutor(min(8, os.cpu_count() or 1)) as ex:
        list(ex.map(tramo, bloques))
    return out.reshape(H.shape[:-1] + (n_last,)), norm, mse


def estimate_rb_rows(data_dir, rows, est_snr_db, est_seed=0, precola=0):
    """Medida por bloque alpha A (H + e) de las filas `rows` del conjunto, (len(rows), [n_rx,] Na, 273),
    con el ruido que `estimate_channel` les sortea en el alimentador (semilla `est_seed`, p_ref de los
    terminales que alcanzan la estacion 0, con norma no nula y RSRP >= MIN_RSRP_DBM). No tiene el canal
    de todos los terminales en memoria: el ruido de cada fila sale de su bloque, asi que solo se
    sortean los bloques de las filas pedidas."""
    with open(os.path.join(data_dir, "meta.json")) as f:
        meta = json.load(f)
    pide_rejilla_pilotos(meta)
    rows = np.asarray(rows, np.int64)
    pos = {int(r): k for k, r in enumerate(rows)}
    norm, pot, H_sel = [], [], {}
    forma = None
    a = 0
    for s in lista_shards(data_dir):
        H = estacion0(np.load(s)["H"])
        # el mismo giro de la precola que el alimentador
        if precola:
            H = np.roll(H, int(precola), axis=-1)
        m = H.shape[0]
        forma = H.shape[1:-1]
        H_pairs = np.ascontiguousarray(H, dtype=np.complex64).reshape(m, -1, N_RB)
        norm.append(np.linalg.norm(H_pairs.reshape(m, -1), axis=1))
        pot.append(potencia_re(H_pairs[:, None])[:, 0])
        for i in range(a, a + m):
            if i in pos:
                # copia: una vista de la fila retendria el shard entero
                H_sel[i] = H_pairs[i - a].copy()
        a += m
    norm, pot = np.concatenate(norm), np.concatenate(pot)
    M, n_par = len(norm), int(np.prod(forma))
    mask = (norm > 0) & (rsrp_dbm(pot) >= MIN_RSRP_DBM)
    p_ref = float(np.median(pot[mask]))
    noise_var_cdm = p_ref / 10.0 ** (est_snr_db / 10.0) / CDM_LEN
    alpha = 1.0 / np.sqrt(1.0 + noise_var_cdm / np.maximum(pot, 1e-300))
    sd = np.sqrt(noise_var_cdm / N_RB / 2.0)
    A = rb_matrix(N_RB, ancho_pilotos())
    out = np.empty((len(rows), n_par, N_RB), np.complex64)
    for k in sorted({int(r) // BLOQUE_RUIDO for r in rows}):
        a = k * BLOQUE_RUIDO
        e_k = ruido_bloque(est_seed, k, (min(BLOQUE_RUIDO, M - a), n_par, N_RB))
        for i in range(a, a + e_k.shape[0]):
            if i in pos:
                e = sd * e_k[i - a]
                out[pos[i]] = ((H_sel[i] + e) @ A.T) * alpha[i]
    return out.reshape((len(rows),) + forma + (N_RB,))


def rb_freqs(n_rb=273, scs=30e3):
    """Frecuencia central de cada bloque de recursos, con las subportadoras centradas en la portadora."""
    # subportadoras k = 0..12 n_rb - 1 desplazadas para centrar la banda en cero
    f_sc = (np.arange(12 * n_rb) - (12 * n_rb - 1) / 2.0) * scs
    return f_sc.reshape(n_rb, 12).mean(axis=1)


def rb_matrix(L, bandwidth, n_rb=273, scs=30e3, rbs=None):
    """A (n_rb x L), A[f, l] = exp(-j 2 pi f l / B) con f el centro de cada bloque de recursos: los L
    taps por A^T dan la respuesta del canal en cada bloque. Con `rbs`, solo esas filas."""
    f = rb_freqs(n_rb, scs) if rbs is None else rb_freqs(n_rb, scs)[rbs]
    return np.exp(-2j * np.pi * np.outer(f, np.arange(L)) / bandwidth)


def ancho_pilotos(n_rb=273, scs=30e3):
    """Ancho de banda de la rejilla de los pilotos (n_rb x 12 x scs = 98,28 MHz), con un tap cada 10,17 ns."""
    return n_rb * 12 * scs


def pide_rejilla_pilotos(meta, n_rb=273, scs=30e3):
    """Comprueba que el conjunto guarda los n_rb taps de la rejilla de los pilotos."""
    ok = (int(meta.get("n_taps", 0)) == n_rb
          and abs(float(meta.get("bandwidth", 0.0)) - ancho_pilotos(n_rb, scs)) < 1.0)
    if not ok:
        raise ValueError(f"conjunto con {meta.get('n_taps')} taps a {meta.get('bandwidth')} Hz: se pide la "
                         f"rejilla de los pilotos ({n_rb} taps a {ancho_pilotos(n_rb, scs):.0f} Hz)")
