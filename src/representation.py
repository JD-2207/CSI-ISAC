"""La representacion del canal que ve la red: el objetivo ideal, el canal explicito o la matriz de
precodificacion (en retardo o por subbanda), la DFT angular y la normalizacion con la fase de
referencia.
"""

import numpy as np

from estimation import ancho_pilotos, estimate_channel, rb_matrix
from loading import P_RE_DBM


def _clean_target(H, win, csi_repr, edges=None):
    """Objetivo ideal, sin ruido, en la representacion pedida (`_represent` sin estimacion)."""
    out = _represent(H, csi_repr, win, edges)[0]
    # el canal explicito se copia para que el objetivo no retenga el canal completo del que es vista
    return out.copy() if csi_repr == "explicit" else out


def _represent(H, csi_repr, win, edges=None, est_snr_db=None, est_seed=0, p_ref=None,
               fila0=0, n_total=None):
    """Canal explicito de una estacion con todos los taps -> (salida, norm, mse) para `_process`.

    `win` es la ventana de taps, el corte [..., :win] (None = todos). La salida es el canal
    explicito en la ventana, la matriz de precodificacion en retardo sobre todos los taps recortada
    a la ventana, o la matriz por subbanda; con est_snr_db, sobre la estimacion del canal
    (`estimate_channel`, con `fila0`, `n_total`, `est_seed` y `p_ref`). `norm` es la norma del canal
    (o de su estimacion) con todos los taps, de la que sale la log-magnitud. `mse` es el error
    relativo de la estimacion, None sin ella."""
    if est_snr_db is None:
        norm = np.linalg.norm(H.reshape(H.shape[0], -1), axis=1)
        if csi_repr == "precoding":
            # por bloques de 4096 terminales, para no tener la matriz de todos los taps a la vez
            out = np.empty(H.shape[:-1] + (H[..., :win].shape[-1],), np.complex64)
            for a in range(0, H.shape[0], 4096):
                out[a:a + 4096] = precoding_delay(H[a:a + 4096])[..., :win]
            return out, norm, None
        if csi_repr == "precoding_subband":
            return subband_from_taps(H, edges)[0], norm, None
        return H[..., :win], norm, None
    filas = dict(fila0=fila0, n_total=n_total)
    if csi_repr == "precoding_subband":
        # desde la estimacion por bloque, sin pasar por taps
        out, norm, mse = estimate_channel(H, float(est_snr_db), est_seed=est_seed, p_ref=p_ref,
                                          repr_fn=lambda X: subband_from_rb(X, edges),
                                          n_out=len(edges) - 1, domain="rb", **filas)
    elif csi_repr == "precoding":
        out, norm, mse = estimate_channel(H, float(est_snr_db), est_seed=est_seed, p_ref=p_ref,
                                          repr_fn=precoding_delay, n_out=win, **filas)
    else:
        out, norm, mse = estimate_channel(H, float(est_snr_db), est_seed=est_seed, p_ref=p_ref,
                                          n_keep=win, **filas)
    return out, norm, mse


def precoding_delay(H):
    """Matriz de precodificacion en el retardo (TR 38.843 cl. 7.1.2, opcion 1).

    H: (..., n_rx, Na, Nt) o (M, Na, Nt) con un puerto de terminal. En cada frecuencia, los
    R = n_rx vectores singulares derechos principales de Hf (n_rx x Na), ordenados por valor
    singular, con la fase del combinador: la proyeccion del combinador u_l sobre el de banda ancha
    de la capa (vector propio principal de suma_k u_l u_l^H) se deja real y positiva. Se guarda
    conj(v_l), conjugando en frecuencia, y se lleva al retardo. Sale con la forma del canal
    explicito (..., R, Na, Nt)."""
    if H.ndim == 3:
        return precoding_delay(H[:, None])[:, 0]
    eps = 1e-12
    *lead, n_rx_ant, n_ant, n_taps = H.shape
    R = n_rx_ant
    Hb = H.reshape(-1, n_rx_ant, n_ant, n_taps)
    out = np.empty((Hb.shape[0], R, n_ant, n_taps), np.complex64)
    # por bloques de 4096 canales, para acotar la memoria
    for i in range(0, Hb.shape[0], 4096):
        Hf = np.fft.fft(Hb[i:i + 4096], axis=-1, norm="ortho")             # (b, n_rx, Na, L)
        H_sc = np.moveaxis(Hf, -1, 1)                                       # (b, L, n_rx, Na)
        U, _, Vh = np.linalg.svd(H_sc, full_matrices=False)
        V = np.conj(Vh[:, :, :R, :])                                        # (b, L, R, Na)
        # combinador de banda ancha de cada capa: vector propio principal de suma_k u_l u_l^H,
        # girado para que su componente mayor sea real y positiva
        Ul = U[..., :R]
        Cu = np.einsum("bkrl,bksl->blrs", Ul, np.conj(Ul))
        _, E = np.linalg.eigh(Cu)
        e = E[..., -1]
        m = np.take_along_axis(e, np.abs(e).argmax(-1)[..., None], -1)
        e = e * np.conj(m / (np.abs(m) + eps))
        # la fase de v_l(k) es la de u_l(k): con ella e_l^H u_l queda real y positiva
        p = np.einsum("blr,bkrl->bkl", np.conj(e), Ul)
        V = V * np.conj(p / (np.abs(p) + eps))[..., None]
        V = np.conj(V)
        V_delay = np.moveaxis(V, 1, -1)                                     # (b, R, Na, L)
        out[i:i + 4096] = np.fft.ifft(V_delay, axis=-1, norm="ortho")
    return out.reshape(*lead, R, n_ant, n_taps)


def subband_from_taps(H, edges, n_rb=273, scs=30e3, block=1024):
    """Taps (M, ..., L) -> (matriz por subbanda (M, R, Na, N3), norma por bloque / sqrt(n_rb)), sin
    ruido: la respuesta por bloque con todos los taps, por tramos de `block` terminales."""
    M, L = H.shape[0], H.shape[-1]
    A = rb_matrix(L, ancho_pilotos(n_rb, scs), n_rb, scs)
    out, norm = None, np.empty(M)
    for a in range(0, M, block):
        H_tramo = H[a:a + block]
        Hf = (H_tramo.reshape(H_tramo.shape[0], -1, L) @ A.T).astype(H.dtype)
        norm[a:a + block] = np.linalg.norm(Hf.reshape(H_tramo.shape[0], -1), axis=1) / np.sqrt(n_rb)
        rep = subband_from_rb(Hf.reshape(H_tramo.shape[:-1] + (n_rb,)), edges)
        if out is None:
            out = np.empty((M,) + rep.shape[1:], np.complex64)
        out[a:a + block] = rep
    return out, norm


def subband_from_rb(Hrb, edges, eps=1e-12, block=4096):
    """Matriz de precodificacion por subbanda, en frecuencia (TR 38.843, entrada del modelo).

    Para cada unidad de `edges` (las N3 del eType-II, `subband_edges`), los R vectores propios
    principales de la covarianza de la subbanda, suma de Hf^H Hf sobre sus bloques, que son los
    vectores singulares derechos de los Hf apilados. La fase se fija con la referencia "haz"
    (`fija_fase_haz`) y se guarda conj(v_l).

    Hrb: (M, n_rx, Na, n_rb) o (M, Na, n_rb). Devuelve (M, R, Na, N3), R = n_rx, o (M, Na, N3)."""
    single_port = Hrb.ndim == 3
    if single_port:
        Hrb = Hrb[:, None]
    M, R, Na, _ = Hrb.shape
    N3 = len(edges) - 1
    out = np.empty((M, R, Na, N3), np.complex64)
    for i in range(0, M, block):
        Hb = Hrb[i:i + block]
        V = np.empty((Hb.shape[0], N3, R, Na), Hb.dtype)
        for s in range(N3):
            # bloques de la unidad apilados en una matriz (bloques x puertos de terminal) x Na
            A = np.moveaxis(Hb[..., edges[s]:edges[s + 1]], -1, 1).reshape(Hb.shape[0], -1, Na)
            _, _, Vh = np.linalg.svd(A, full_matrices=False)
            V[:, s] = np.conj(Vh[:, :R])
        V = fija_fase_haz(V, eps)
        out[i:i + block] = np.moveaxis(np.conj(V), 1, -1)
    return out[:, 0] if single_port else out


def cuantiza_log_mag(log_mag, n_pares, paso_db=1.0, rango_dbm=(-140.0, -44.0)):
    """Log-magnitud cuantizada como el L1-RSRP del terminal: 7 bits en pasos de `paso_db` en
    [-140, -44] dBm (TS 38.214 cl. 5.2.1.4.3). log_mag es log10 de la norma del canal con todos los
    taps y los n_pares pares de puertos: RSRP = P_RE + 20 log_mag - 10 log10(n_pares)."""
    rsrp = P_RE_DBM + 20 * log_mag - 10 * np.log10(n_pares)
    r = np.clip(np.round(rsrp / paso_db) * paso_db, *rango_dbm)
    return ((r - P_RE_DBM + 10 * np.log10(n_pares)) / 20).astype(np.float32)


def _process(H, target, meta, angular_dft, norm, mag_rsrp_db=1.0, n_pares=None):
    """DFT angular y normalizacion de un canal ya en su representacion (M, [n_rx,] Na, N).
    Devuelve (H_norm, log_mag, target_norm). log_mag es log10 de `norm` (la del canal entero, no la
    de la ventana), cuantizada como L1-RSRP con paso `mag_rsrp_db` (None, continua). El objetivo
    `target` (misma representacion, o None) se gira con la fase de la entrada."""
    panel = (int(meta["n_tx_rows"]), int(meta["n_tx_cols"]), int(meta.get("n_pol", 1)))
    if angular_dft:
        H = to_angular(H, *panel)
    H_norm, phase = normalize(H)
    log_mag = np.log10(norm + 1e-12).astype(np.float32)
    if mag_rsrp_db is not None:
        if n_pares is None:
            n_pares = int(np.prod(H.shape[1:-1]))
        log_mag = cuantiza_log_mag(log_mag, n_pares, mag_rsrp_db)
    target_norm = None
    if target is not None:
        if angular_dft:
            target = to_angular(target, *panel)
        target_norm, _ = normalize(target, ref_phase=phase)
    return H_norm, log_mag, target_norm


def to_angular(H, n_rows, n_cols, n_pol=1):
    """DFT 2D unitaria sobre la rejilla de la UPA: eje de puertos -> dominio angular.

    H: (..., n_ant, N) con n_ant = n_pol*n_rows*n_cols, en el orden de la virtualizacion. Con
    n_pol = 2 los puertos son dos bloques consecutivos, uno por polarizacion, y la transformada va
    dentro de cada bloque. El ultimo eje no se toca."""
    *batch, n_ant, n_last = H.shape
    assert n_ant == n_pol * n_rows * n_cols, f"{n_ant} != {n_pol}x{n_rows}x{n_cols}"
    H_grid = H.reshape(*batch, n_pol, n_rows, n_cols, n_last)
    H_grid = np.fft.fft2(H_grid, axes=(-3, -2), norm="ortho")
    return H_grid.reshape(*batch, n_ant, n_last).astype(np.complex64)


def normalize(H, eps=1e-12, ref_phase=None):
    """Normalizacion de Frobenius por terminal y eliminacion de la fase comun.
    Devuelve (H_norm complex64 de norma unidad y sin fase comun, fase usada (M,)). La referencia de
    fase es el elemento de mayor modulo; `ref_phase` (M,) de modulo 1 gira con esa fase en su lugar
    (el objetivo limpio se gira con la fase de la entrada estimada)."""
    M = H.shape[0]
    bshape = (M,) + (1,) * (H.ndim - 1)
    norm = np.linalg.norm(H.reshape(M, -1), axis=1)
    H_norm = H / (norm.reshape(bshape) + eps)
    if ref_phase is None:
        flat = H_norm.reshape(M, -1)
        idx = np.argmax(np.abs(flat), axis=1)
        ref = flat[np.arange(M), idx]
        ref_phase = ref / (np.abs(ref) + eps)
    H_norm = H_norm / ref_phase.reshape(bshape)
    return H_norm.astype(np.complex64), ref_phase


def subband_edges(R=2, n_rb=273, size=16):
    """Limites, en bloques de recursos, de las N3 unidades de frecuencia de TS 38.214 cl. 5.2.2.2.5
    con subbandas de `size` bloques desde el bloque 0. R = 1: una unidad por subbanda (18 con 273
    bloques). R = 2: dos por subbanda, salvo la ultima si tiene como mucho size/R bloques (35)."""
    assert R in (1, 2), R
    edges = [0]
    for start in range(0, n_rb, size):
        end = min(start + size, n_rb)
        if R == 2 and end - start > size // 2:
            edges.append(start + size // 2)
        edges.append(end)
    return np.asarray(edges)


def fija_fase_haz(V, eps=1e-12):
    """Referencia de fase "haz" de unas capas (b, K, R, Na) dadas en K frecuencias: cada v_l(k) se
    gira para que su proyeccion sobre el haz mas fuerte de banda ancha de la capa (vector propio
    principal de suma_k v_l v_l^H) sea real y positiva."""
    Cv = np.einsum("bkla,bklc->blac", V, np.conj(V))                    # (b, R, Na, Na)
    haz = np.linalg.eigh(Cv)[1][..., -1]                                # (b, R, Na)
    p = np.einsum("bla,bkla->bkl", np.conj(haz), V)                     # (b, K, R)
    return V * np.conj(p / (np.abs(p) + eps))[..., None]
