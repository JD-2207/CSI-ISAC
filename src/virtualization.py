"""Virtualizacion del panel fisico de doble polarizacion (128 elementos) a los 32 puertos de
CSI-RS que contempla TS 38.214, cl. 5.2.2.2.5."""
import numpy as np

N_ROWS = 8          # elementos en vertical del panel fisico
N_COLS = 8          # elementos en horizontal
N_VGROUPS = 2       # grupos verticales por columna (N2)


def virtualization_matrix(n_rows=N_ROWS, n_cols=N_COLS, n_vgroups=N_VGROUPS):
    """V fija de forma (2*n_rows*n_cols, 2*n_cols*n_vgroups), complex64.

    Cada puerto suma `n_rows // n_vgroups` elementos verticales seguidos de una columna y una
    polarizacion, con pesos iguales de norma unidad. Puerto = pol * (n_cols * n_vgroups) +
    columna * n_vgroups + grupo vertical."""
    assert n_rows % n_vgroups == 0, "n_vgroups debe dividir a n_rows"
    per = n_rows // n_vgroups
    V = np.zeros((2 * n_rows * n_cols, 2 * n_cols * n_vgroups), dtype=np.complex64)
    w = 1.0 / np.sqrt(per)
    for pol in (0, 1):
        for col in range(n_cols):
            for vg in range(n_vgroups):
                port = pol * (n_cols * n_vgroups) + col * n_vgroups + vg
                for k in range(per):
                    V[pol * (n_rows * n_cols) + col * n_rows + vg * per + k, port] = w
    return V


def apply_virtualization(H, V=None):
    """Lleva el eje de elementos de H a puertos. H: (..., n_elem, n_taps) -> (..., n_port, n_taps)."""
    if V is None:
        V = virtualization_matrix()
    H = np.asarray(H)
    assert H.shape[-2] == V.shape[0], f"H tiene {H.shape[-2]} elementos, V espera {V.shape[0]}"
    return np.einsum('...et,ep->...pt', H, V).astype(np.complex64)


def virtualiza_shard(tarea):
    """Un shard de 128 elementos pasado a puertos, para el reparto entre procesos de
    ports.virtualiza. tarea = (fichero, V, claves, filas): filas son los indices de los terminales
    que se toman. Devuelve {clave: array} con H ya en puertos."""
    f, V, claves, filas = tarea
    z = np.load(f)
    out = {k: z[k][filas] for k in claves if k != "H"}
    out["H"] = apply_virtualization(z["H"][filas], V)
    return out
