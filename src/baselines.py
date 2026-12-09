"""Comparador clasico de la realimentacion de CSI: el libro de codigos de tipo II mejorado de
Rel-16 (eType-II, TS 38.214 cl. 5.2.2.2.5) para un panel de doble polarizacion y rango R."""
import math

import numpy as np


def dft_beam_grid(n_rows, n_cols, o1=4, o2=4):
    """Rejilla de haces DFT 2D sobremuestreada -> (n_ant, n_haces), columnas de norma unidad,
    n_haces = (n_rows*o1) * (n_cols*o2).

    Las antenas se aplanan en orden C sobre (n_rows, n_cols), con el primer eje lento: el orden de
    los puertos de virtualization.virtualization_matrix (puerto = pol*16 + col*2 + grupo vertical),
    con n_rows = N1 = 8 en horizontal y n_cols = N2 = 2 en vertical.
    """
    r = np.arange(n_rows)[:, None]
    kr = np.arange(n_rows * o1)[None, :]
    Br = np.exp(1j * 2 * np.pi * r * kr / (n_rows * o1)) / np.sqrt(n_rows)   # (n_rows, n_rows*o1)
    c = np.arange(n_cols)[:, None]
    kc = np.arange(n_cols * o2)[None, :]
    Bc = np.exp(1j * 2 * np.pi * c * kc / (n_cols * o2)) / np.sqrt(n_cols)   # (n_cols, n_cols*o2)
    B = np.einsum("ra,cb->rcab", Br, Bc).reshape(n_rows * n_cols, -1)
    return B.astype(np.complex64)


# TS 38.214 Tabla 5.2.2.2.5-2: amplitud de referencia p1 (indice k1; 0 = reservado)
_AMP1 = np.array([0.0, (1/128)**0.5, (1/8192)**0.25, 1/8, (1/2048)**0.25,
                  1/(2*math.sqrt(8)), (1/512)**0.25, 1/4, (1/128)**0.25, 1/math.sqrt(8),
                  (1/32)**0.25, 1/2, (1/8)**0.25, 1/math.sqrt(2), (1/2)**0.25, 1.0])
# TS 38.214 Tabla 5.2.2.2.5-3: amplitud diferencial p2 (indice k2 = 0..7)
_AMP2 = np.array([1/(8*math.sqrt(2)), 1/8, 1/(4*math.sqrt(2)), 1/4,
                  1/(2*math.sqrt(2)), 1/2, 1/math.sqrt(2), 1.0])
# TS 38.214 Tabla 5.2.2.2.5-1: (L, pv, beta), con el pv de rango 1 y 2; 7 y 8 no se admiten con
# R = 2, con menos de 32 puertos ni con rango mayor que 1
_PARAMCOMB = {1: (2, 1/4, 1/4), 2: (2, 1/4, 1/2), 3: (4, 1/4, 1/4), 4: (4, 1/4, 1/2),
              5: (4, 1/4, 3/4), 6: (4, 1/2, 1/2), 7: (6, 1/4, 1/2), 8: (6, 1/4, 3/4)}


def _q_to_table(rel, table):
    """Cuantizacion al valor mas cercano de la tabla (rel en [0, 1]) -> (valores, indices)."""
    idx = np.abs(rel[..., None] - table).argmin(axis=-1)
    return table[idx], idx


def _ortho_groups(n_rows, n_cols, o1, o2):
    """Indices de columna de `dft_beam_grid` de cada uno de los o1*o2 grupos de haces ortogonales:
    el grupo (q1, q2) toma los indices DFT de fila {q1 + o1*a} y de columna {q2 + o2*b}, N1*N2 haces
    ortonormales; indice plano = a_idx*(n_cols*o2) + b_idx."""
    ncb = n_cols * o2
    groups = []
    for q1 in range(o1):
        for q2 in range(o2):
            a = q1 + o1 * np.arange(n_rows)
            b = q2 + o2 * np.arange(n_cols)
            groups.append((a[:, None] * ncb + b[None, :]).ravel())
    return groups


def _media_subbanda(a, edges, N3):
    """(n_ant, Nf) -> (n_ant, N3): media de las subportadoras de cada subbanda (vacias a cero)."""
    Csb = np.zeros((a.shape[0], N3), complex)
    for s in range(N3):
        lo, hi = edges[s], edges[s + 1]
        if hi > lo:
            Csb[:, s] = a[:, lo:hi].mean(axis=1)
    return Csb


def _a_subbandas(dest, W1, C_hat, edges, N3):
    """Escribe en `dest` (n_ant, Nf) el precodificador W1 @ C_hat[:, s] de cada subbanda."""
    for s in range(N3):
        lo, hi = edges[s], edges[s + 1]
        if hi > lo:
            dest[:, lo:hi] = (W1 @ C_hat[:, s])[:, None]


def _bits_fd(N3, Mv):
    """Bits de i_{1,6,l}, los Mv componentes de la base de frecuencia de una capa: combinaciones de
    N3 - 1 en Mv - 1 con N3 <= 19, de 2Mv - 1 con N3 > 19."""
    if N3 > 19:
        return int(math.ceil(math.log2(max(1, math.comb(2 * Mv - 1, Mv - 1)))))
    return int(math.ceil(math.log2(max(1, math.comb(N3 - 1, Mv - 1)))))


def _bits_m_inicial(N3, Mv):
    """Bits de i_{1,5} (M_initial en {-2Mv+1, ..., 0}), comun a las capas; solo con N3 > 19."""
    return int(math.ceil(math.log2(2 * Mv))) if N3 > 19 else 0


def _base_fd(Cfs, N3, Mv):
    """Las Mv componentes de la base de frecuencia de cada capa, n_{3,l}. Cfs: una matriz
    (filas, N3) por capa, los coeficientes en la DFT de frecuencia. Con N3 <= 19 (o si la ventana
    cubre las N3), las Mv de mas energia de cada capa. Con N3 > 19 tienen que caer en la ventana
    {M_initial + n mod N3, n = 0..2Mv - 1}, contada desde la componente del coeficiente mas fuerte
    de la capa (que pasa a 0), con M_initial en {-2Mv + 1..0} comun a las capas: para cada M_initial,
    esa componente y las Mv - 1 de mas energia de la ventana; gana la M_initial que mas energia suma
    en las capas."""
    pot = [np.abs(Cf) ** 2 for Cf in Cfs]
    if N3 <= 19 or 2 * Mv >= N3:
        return [np.argsort(-p.sum(axis=0))[:Mv] for p in pot]
    mejor = None
    for m_ini in range(-2 * Mv + 1, 1):
        sel, total = [], 0.0
        for p in pot:
            e = p.sum(axis=0)                                   # energia por componente
            f0 = int(np.argmax(p) % N3)                         # la del coeficiente mas fuerte
            ven = (f0 + m_ini + np.arange(2 * Mv)) % N3
            otras = ven[ven != f0]
            s = np.concatenate([[f0], otras[np.argsort(-e[otras])[:Mv - 1]]])
            sel.append(s)
            total += e[s].sum()
        if mejor is None or total > mejor[0]:
            mejor = (total, sel)
    return mejor[1]


def _capa_r16(C, L, Mv, K0, t, N3, Fdft, n_phase, fd_sel, nv, cuantiza=True):
    """W2 y Wf de una capa del eType-II de doble polarizacion (TS 38.214 5.2.2.2.5).

    C (2L, N3): coeficientes por subbanda sobre los L haces de cada polarizacion. Mv componentes
    DFT de frecuencia, las `fd_sel` elegidas con las demas capas; el coeficiente mas fuerte pasa a 1
    (no reporta amplitud ni fase, solo su indice); mapa de K0; una amplitud de referencia por
    polarizacion (Tabla 5.2.2.2.5-2): la de la mas fuerte vale 1 y no se reporta, la otra gasta 4
    bits; diferencial por coeficiente (Tabla 5.2.2.2.5-3) y fase n_phase-PSK. `nv` es el rango del
    informe: fija la anchura del indice del coeficiente mas fuerte (TS 38.212 Tabla 6.3.2.1.2-1A),
    log2(K_NZ) con rango 1 y log2(2L) con rango mayor. Con `cuantiza=False`, mismos haces, base y mapa
    sin cuantizar amplitud ni fase. Devuelve (C_hat (2L, N3), bits de la capa)."""
    Cf = C @ Fdft
    coeff = Cf[:, fd_sel]                                  # (2L, Mv)
    flat = np.argmax(np.abs(coeff))
    ref = coeff.ravel()[flat]
    coeff_n = coeff / (ref + 1e-12)
    rel = np.abs(coeff_n)
    pol_fuerte = flat // (L * Mv)                          # 0 o 1
    keep = np.zeros(rel.size, bool)
    keep[np.argsort(-rel.ravel())[:K0]] = True
    keep = keep.reshape(rel.shape)
    p1 = np.ones(2)
    for p in range(2):
        if p == pol_fuerte:
            continue
        m = rel[p * L:(p + 1) * L][keep[p * L:(p + 1) * L]]
        pico = np.atleast_1d(np.clip(m.max() if m.size else 0.0, 0.0, 1.0))
        p1[p] = _q_to_table(pico, _AMP1[1:])[0][0]
    p1_fila = np.repeat(p1, L)[:, None]                    # (2L, 1)
    p2_q, _ = _q_to_table(np.clip(rel / (p1_fila + 1e-12), 0, 1), _AMP2)
    ph_q = np.round(np.angle(coeff_n) / (2 * np.pi / n_phase)) * (2 * np.pi / n_phase)
    # el mapa i_{1,7,l} lo elige el terminal con K_l^NZ <= K0: un coeficiente entra solo si su valor
    # cuantizado se acerca mas que el cero, porque la Tabla 5.2.2.2.5-3 no tiene amplitud nula
    if cuantiza:
        q = p1_fila * p2_q * np.exp(1j * ph_q)
        keep &= np.abs(coeff_n - q) < np.abs(coeff_n)
        keep.ravel()[flat] = True                          # el mas fuerte siempre (vale 1)
    amp_q = (p1_fila * p2_q) * keep
    coeff_q = np.abs(ref) * amp_q * np.exp(1j * ph_q) if cuantiza else coeff * keep
    Yb = np.exp(2j * np.pi * np.outer(t, fd_sel) / N3) / np.sqrt(N3)
    Knz = int(keep.sum())
    bits = (int(math.ceil(math.log2(Knz if nv == 1 else 2 * L)))   # indice del coef. mas fuerte
            + _bits_fd(N3, Mv) + 2 * L * Mv                # base de frecuencia + mapa
            + 4                                            # p1 de la polarizacion debil
            + (Knz - 1) * (3 + int(math.log2(n_phase))))   # p2 + fase
    return coeff_q @ Yb.T, bits


def _w1_diag(Bsel, n_ant, n_port, L):
    """W1 = diag(B, B): el mismo juego de L haces en los dos bloques de polarizacion."""
    W1 = np.zeros((n_ant, 2 * L), complex)
    W1[:n_port, :L] = Bsel
    W1[n_port:, L:] = Bsel
    return W1


def _bits_w1(o1, o2, n_port, L):
    """Rotacion del grupo ortogonal y combinacion de L haces: se paga una vez por terminal."""
    return (int(math.ceil(math.log2(o1 * o2)))
            + int(math.ceil(math.log2(max(1, math.comb(n_port, L))))))


def r16_dualpol_rank(V_af, n_rows, n_cols, edges, param_comb=6, R=2, o1=4, o2=4, n_phase=16, cuantiza=True):
    """eType-II de Rel-16 de rango v sobre un panel de doble polarizacion (TS 38.214 5.2.2.2.5).

    `V_af` es (B, v, n_ant, Nf), una capa por fila: los precodificadores que el terminal quiere
    comunicar, uno por flujo. Devuelve (Vhat, bits_por_terminal), con Vhat de la misma forma. La fase
    de cada capa en cada frecuencia ha de estar fijada antes (representation.fija_fase_haz).

    Las antenas llevan las dos polarizaciones como dos bloques seguidos de n_rows*n_cols puertos,
    cada uno aplanado como en `dft_beam_grid`; para el panel de 32 puertos, n_rows=8 (N1, horizontal)
    y n_cols=2 (N2, vertical), la entrada n1-n2 = eight-two de la Tabla 5.2.2.2.1-2.

    W1 = diag(B, B), de forma (2*N1*N2, 2L), comun a todas las capas: un solo juego de L haces para
    las dos polarizaciones, elegido sobre la potencia sumada de capas y polarizaciones. W2 y Wf son
    propios de cada capa (`_capa_r16`, Tabla 5.2.2.2.5-5).

    `edges` (N3 + 1 indices sobre el eje Nf): limites de las unidades de frecuencia. `R`
    (numberOfPMI-SubbandsPerCQI-Subband, 1 o 2) fija Mv = ceil(pv*N3/R). `cuantiza=False` da el techo
    de la estructura, sin cuantizar amplitud ni fase.
    """
    assert R in (1, 2), f"R (numberOfPMI-SubbandsPerCQI-Subband) es 1 o 2, no {R}"
    assert not (R == 2 and param_comb in (7, 8)), "paramCombination 7 y 8 no se admiten con R = 2"
    Bn, nv, n_ant, Nf = V_af.shape
    n_port = n_rows * n_cols
    assert n_ant == 2 * n_port, (
        f"V_af trae {n_ant} puertos y la rejilla {n_rows}x{n_cols} con dos "
        f"polarizaciones pide {2 * n_port}; virtualiza el panel antes de llamar")
    L, pv, beta = _PARAMCOMB[param_comb]
    assert L <= n_port, f"L={L} supera los {n_port} haces ortogonales de la rejilla"
    assert not (nv > 1 and param_comb in (7, 8)), "paramCombination 7 y 8 solo con rango 1"
    edges = np.asarray(edges, int)
    N3 = len(edges) - 1
    Mv = max(1, int(math.ceil(pv * N3 / R)))
    K0 = max(1, int(math.ceil(beta * 2 * L * Mv)))
    t = np.arange(N3)
    Fdft = np.exp(-2j * np.pi * np.outer(t, t) / N3) / np.sqrt(N3)    # DFT unitaria (N3, N3)
    Bg = dft_beam_grid(n_rows, n_cols, o1, o2)
    groups = _ortho_groups(n_rows, n_cols, o1, o2)
    Vhat = np.zeros_like(V_af)
    bits_term = np.zeros(Bn, int)
    for bi in range(Bn):
        Csb = [_media_subbanda(V_af[bi, r], edges, N3) for r in range(nv)]
        best = None
        for idx in groups:
            Bgrp = Bg[:, idx]
            pr = np.stack([[Bgrp.conj().T @ c[:n_port], Bgrp.conj().T @ c[n_port:]]
                           for c in Csb])                      # (v, 2, N1N2, N3)
            pw = (np.abs(pr) ** 2).sum(axis=(0, 1, 3))
            order = np.argsort(-pw)[:L]
            cap = pw[order].sum()
            if best is None or cap > best[0]:
                best = (cap, Bgrp[:, order], pr[:, :, order, :])
        _, Bsel, pr = best
        W1 = _w1_diag(Bsel, n_ant, n_port, L)
        Cs = [np.concatenate([pr[r, 0], pr[r, 1]], axis=0) for r in range(nv)]   # (2L, N3)
        fd = _base_fd([C @ Fdft for C in Cs], N3, Mv)          # M_initial comun a las capas
        for r in range(nv):
            C_hat, bits_c = _capa_r16(Cs[r], L, Mv, K0, t, N3, Fdft, n_phase, fd[r], nv, cuantiza)
            _a_subbandas(Vhat[bi, r], W1, C_hat, edges, N3)
            bits_term[bi] += bits_c
        bits_term[bi] += _bits_w1(o1, o2, n_port, L) + _bits_m_inicial(N3, Mv)
    # la carga varia con K_NZ; la cota es la del terminal que mas gasta
    return Vhat.astype(np.complex64), int(bits_term.max())
