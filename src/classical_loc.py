"""Lineas base clasicas de posicion (sin aprendizaje) sobre los mismos terminales de prueba que la red.

Dos metodos de la caja de herramientas de posicionamiento de NR (TS 38.305 cl. 4.3):
  E-CID      la estacion de servicio (la 0): distancia de ida y vuelta y acimut del primer camino
             (filtro adaptado sobre la respuesta de los 32 puertos); la elevacion sale de la distancia
             y de la altura conocida del terminal.
  Multi-RTT  varias estaciones: distancias de ida y vuelta y multilateracion por minimos cuadrados
             a la altura conocida del terminal.
Las dos usan el primer camino detectado en el canal estimado (primer_tap, con el mismo ruido que la
entrada de la red) y los errores de reloj Rx/Tx de TR 38.857 (sorteo_reloj); la distancia es c por el
retardo, cuantizada al ancho de banda. La variedad de apuntamiento sale de la posicion conocida de la
estacion; el signo de fase y el sentido del eje vertical se calibran con terminales de entrenamiento
con vision directa (aoa_directions).

Uso, desde src/:
    python classical_loc.py --data_dir data/<conjunto> --out results/clasico/clasico.json
Solo CPU (numpy).
"""
import argparse
import json
import os

import numpy as np

from estimation import BLOQUE_RUIDO, ancho_pilotos, ruido_bloque
from loading import P_RE_DBM, lista_shards, potencia_re, rsrp_dbm
from splits import split_geo
from virtualization import N_COLS, N_ROWS, virtualization_matrix

C = 299_792_458.0


# --------------------------------------------------------------------------- #
# lectura
# --------------------------------------------------------------------------- #
def carga_instantaneas(data_dir, max_gnb):
    """Recorre los shards una vez y devuelve, por terminal y estacion (las max_gnb primeras):
    fro (M, n_gnb) la norma del canal entero, rsrp (M, n_gnb) la RSRP en dBm con todos los taps, toa
    (M, n_gnb), los (M, n_gnb), xy (M, 2) float32, indoor (M,), meta y forma, la (n_rx, Na) de una
    instantanea. Asi nunca esta el canal entero en memoria."""
    with open(os.path.join(data_dir, "meta.json")) as f:
        meta = json.load(f)
    multi = int(meta.get("n_gnb", 1)) > 1
    fro, rsrp, toa, los, xy, ind = [], [], [], [], [], []
    for sh in lista_shards(data_dir):
        z = np.load(sh)
        H = z["H"]
        m = H.shape[0]
        if multi:
            # (m, n_rx, n_gnb, Na, L) -> (m, n_gnb, n_rx, Na, L)
            H = np.moveaxis(H, 1, 2)
        else:
            H = (H if H.ndim == 4 else H[:, None])[:, None]            # (m, 1, n_rx, Na, L)
        H = H[:, :max_gnb]
        max_gnb = H.shape[1]
        fro.append(np.linalg.norm(H.reshape(m, max_gnb, -1), axis=2))
        rsrp.append(rsrp_dbm(potencia_re(H)))
        forma = H.shape[2:4]                                             # (n_rx, Na)
        toa.append(np.asarray(z["toa"], np.float64).reshape(m, -1)[:, :max_gnb])
        los.append(np.asarray(z["los"]).reshape(m, -1)[:, :max_gnb].astype(bool))
        xy.append(z["xy"])
        ind.append(z["indoor"])
    fro, rsrp, los = np.concatenate(fro), np.concatenate(rsrp), np.concatenate(los)
    if los.shape[1] < fro.shape[1]:
        los = np.repeat(los[:, :1], fro.shape[1], axis=1)
    return (fro, rsrp, np.concatenate(toa), los,
            np.concatenate(xy).astype(np.float32), np.concatenate(ind).astype(bool), meta, forma)


def primer_tap(pdp, k_db=10.0, cola=200):
    """Primer camino detectado en los perfiles de potencia por tap pdp (n, L): el primer tap que
    supera en k_db el suelo de ruido, la mediana de los taps desde `cola` (alli solo queda ruido).
    Sin ninguno, el tap mas fuerte. Devuelve (primero (n,), detectado (n,) bool)."""
    suelo = np.median(pdp[:, cola:], axis=1, keepdims=True)
    sobre = pdp > suelo * 10 ** (k_db / 10)
    detectado = sobre.any(1)
    return np.where(detectado, sobre.argmax(1), pdp.argmax(1)), detectado


def instantaneas_estimadas(data_dir, filas, est_snr_db, p_ref, n_total, est_seed=0, k_db=10.0):
    """Lo que mide un despliegue real, con el mismo ruido que la entrada de la red. Para cada
    estacion g, las filas filas[g] del conjunto (ordenadas) pasan por el modelo de estimacion de
    estimation.estimate_channel (alpha (H + e) en los taps de la rejilla de los pilotos), con la
    semilla est_seed + g, p_ref de la estacion 0 y el ruido de cada fila sacado de su bloque
    (ruido_bloque) entre los n_total terminales del conjunto. Del perfil de potencia sumado sobre
    puertos salen el primer camino detectado (primer_tap) y el tap mas fuerte. Devuelve, por
    estacion, un dict con primero, detectado, X_fuerte y X_primero, estas (n, n_rx, Na), la
    instantanea en cada uno de esos taps."""
    with open(os.path.join(data_dir, "meta.json")) as f:
        multi = int(json.load(f).get("n_gnb", 1)) > 1
    noise_var_cdm = p_ref / 10.0 ** (est_snr_db / 10.0) / 8.0    # CDM8, como estimate_channel
    filas = [np.asarray(f_, np.int64) for f_ in filas]
    res = [dict(primero=np.zeros(len(f_), np.int64), detectado=np.zeros(len(f_), bool),
                X_fuerte=None, X_primero=None) for f_ in filas]
    ruido = {}                                       # g -> (bloque, su ruido)
    a = 0
    for sh in lista_shards(data_dir):
        H = np.load(sh)["H"]
        m = H.shape[0]
        # (m, n_gnb, n_rx, Na, L)
        H = np.moveaxis(H, 1, 2) if multi else (H if H.ndim == 4 else H[:, None])[:, None]
        for g in range(len(filas)):
            lo, hi = np.searchsorted(filas[g], [a, a + m])
            if hi == lo:
                continue
            rows = filas[g][lo:hi]
            Hg = np.ascontiguousarray(H[rows - a, g], np.complex64)              # (k, n_rx, Na, L)
            k, L = len(rows), Hg.shape[-1]
            Hp = Hg.reshape(k, -1, L)
            e = np.empty_like(Hp)
            for j, r in enumerate(rows):
                b = int(r) // BLOQUE_RUIDO
                if g not in ruido or ruido[g][0] != b:
                    ruido[g] = (b, ruido_bloque(est_seed + g, b, (min(BLOQUE_RUIDO, n_total - b * BLOQUE_RUIDO),)
                                                + Hp.shape[1:]))
                e[j] = ruido[g][1][int(r) - b * BLOQUE_RUIDO]
            pot = potencia_re(Hp[:, None])[:, 0]
            alpha = 1.0 / np.sqrt(1.0 + noise_var_cdm / np.maximum(pot, 1e-300))
            He = (Hp + np.sqrt(noise_var_cdm / L / 2.0) * e) * alpha[:, None, None]
            pdp = (np.abs(He) ** 2).sum(1)                                       # (k, L)
            prim, det = primer_tap(pdp, k_db)
            fuerte = pdp.argmax(1)
            Rg = res[g]
            if Rg["X_fuerte"] is None:
                Rg["X_fuerte"] = np.zeros((len(filas[g]),) + Hg.shape[1:-1], np.complex64)
                Rg["X_primero"] = np.zeros_like(Rg["X_fuerte"])
            Rg["primero"][lo:hi], Rg["detectado"][lo:hi] = prim, det
            idx = np.arange(k)
            Rg["X_fuerte"][lo:hi] = He[idx, :, fuerte].reshape((k,) + Hg.shape[1:-1])
            Rg["X_primero"][lo:hi] = He[idx, :, prim].reshape((k,) + Hg.shape[1:-1])
        a += m
    return res


# --------------------------------------------------------------------------- #
# variedad de apuntamiento del panel
# --------------------------------------------------------------------------- #
def gnb_boresight(spec):
    """Vector unitario de apuntamiento de una estacion, de su entrada `gnbs` del meta.json."""
    pos = np.asarray(spec["pos"], np.float64)
    if spec.get("look_at") is not None:
        b = np.asarray(spec["look_at"], np.float64) - pos
    else:
        az = np.deg2rad(spec["azimuth_deg"])
        el = -np.deg2rad(spec["downtilt_deg"])          # downtilt = mirar bajo el horizonte
        b = np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
    return b / np.linalg.norm(b)


def upa_elem_positions(boresight, n_rows, n_cols, lam, spacing=0.5, sz=1.0):
    """Posiciones (n_ant, 3) de los elementos del panel respecto a la estacion, indice i = r*n_cols+c.

    En el sistema local (apuntamiento = +x) el indice lento va en horizontal, y = (r-(R-1)/2)*d, y el
    rapido en vertical, z = -sz*(c-(C-1)/2)*d. La orientacion es Rz(az)Ry(el) sin giro sobre el eje
    de apuntamiento. sz = -1 invierte el eje vertical."""
    d = spacing * lam
    i = np.arange(n_rows * n_cols)
    r, c = i // n_cols, i % n_cols
    local = np.stack([np.zeros_like(i, float),
                      (r - (n_rows - 1) / 2.0) * d,
                      -sz * (c - (n_cols - 1) / 2.0) * d], axis=1)
    x_ax = boresight / np.linalg.norm(boresight)
    az = np.arctan2(x_ax[1], x_ax[0]); el = np.arcsin(-x_ax[2])
    ca, sa, ce, se = np.cos(az), np.sin(az), np.cos(el), np.sin(el)
    R = np.array([[ca, -sa, 0], [sa, ca, 0], [0, 0, 1.0]]) @ np.array(
        [[ce, 0, se], [0, 1, 0], [-se, 0, ce]])
    return (R @ local.T).T


def steer_matrix(elem_pos, dirs, lam, sign):
    """Matriz de apuntamiento de Bartlett (n_dir, n_ant) para direcciones unitarias `dirs`."""
    k0 = 2 * np.pi / lam
    phase = sign * k0 * (dirs @ elem_pos.T)
    return np.exp(1j * phase).astype(np.complex64)


def dir_grid(az_deg, el_deg):
    """Rejilla de direcciones unitarias (n_az*n_el, 3) de los acimuts y elevaciones dados (grados)."""
    az = np.deg2rad(az_deg); el = np.deg2rad(el_deg)
    A, E = np.meshgrid(az, el, indexing="ij")
    A = A.ravel(); E = E.ravel()
    return np.stack([np.cos(E) * np.cos(A), np.cos(E) * np.sin(A), np.sin(E)], axis=1)


def steer_bloques(elem_pos, dirs, lam, sign, V):
    """Respuesta de la estacion a ondas planas de direcciones `dirs` por bloque de polarizacion:
    (n_dir, Nb) con norma 1 por fila. Es la de los puertos de una polarizacion, la de sus elementos
    por los pesos de virtualizacion V (128 x 32), S_elem V[:64, :16], igual en las dos
    polarizaciones."""
    S = steer_matrix(elem_pos, dirs, lam, sign)
    nb = V.shape[1] // 2
    S = S @ V[:V.shape[0] // 2, :nb]
    # donde los elementos de un puerto se cancelan la respuesta es nula: queda a cero (un NaN
    # ganaria el argmax)
    n = np.linalg.norm(S, axis=1, keepdims=True)
    return np.where(n > 1e-6, S / np.maximum(n, 1e-6), 0).astype(np.complex64)


def aoa_directions(X, elem_pos, lam, sign, grid, boresight, V, front_deg=88.0):
    """Direccion de llegada de cada fila de X (n, n_rx, Na): el maximo de Bartlett sobre `grid`,
    con la potencia sumada sobre los puertos de terminal y los bloques de polarizacion. Devuelve
    (n, 3) unitarias.

    Un panel plano no distingue una fuente de su simetrica respecto al plano, y las estaciones solo
    iluminan su sector delantero: la busqueda se limita al hemisferio con
    d . boresight > cos(front_deg)."""
    dirs = grid
    keep = dirs @ (boresight / np.linalg.norm(boresight)) > np.cos(np.deg2rad(front_deg))
    dirs = dirs[keep]
    S = steer_bloques(elem_pos, dirs, lam, sign, V)    # (n_dir, Nb)
    Sc = np.conj(S)
    nb = S.shape[1]
    best = np.empty((len(X), 3))
    for s in range(0, len(X), 1024):
        Xs = X[s:s + 1024]
        P = 0.0
        for b in range(Xs.shape[-1] // nb):             # bloques de polarizacion
            for r in range(Xs.shape[1]):                # puertos de terminal
                P = P + np.abs(Xs[:, r, b * nb:(b + 1) * nb] @ Sc.T) ** 2
        best[s:s + 1024] = dirs[P.argmax(axis=1)]
    return best


# --------------------------------------------------------------------------- #
# errores de reloj (TR 38.857, 38.855)
# --------------------------------------------------------------------------- #
def _trunc_gauss(rng, std, size, trunc=2.0):
    """Gaussiana de media cero y desviacion `std`, truncada a [-trunc*std, +trunc*std]
    (TR 38.855 Tabla 6.1.1-1)."""
    if std <= 0:
        return np.zeros(size)
    x = rng.normal(0.0, std, size)
    return np.clip(x, -trunc * std, trunc * std)


def sorteo_reloj(M, n_gnb, T1_rxtx, rng):
    """Errores de reloj de transmision y recepcion (gaussiana truncada a [-2 T1, 2 T1]), uno por
    equipo y terminal de prueba (TR 38.857). -> dict g_tx, g_rx (M, n_gnb) y ue_tx, ue_rx (M, 1), en s."""
    tg = lambda n: _trunc_gauss(rng, T1_rxtx, (M, n))
    return dict(g_tx=tg(n_gnb), g_rx=tg(n_gnb), ue_tx=tg(1), ue_rx=tg(1))


def toa_ida_vuelta(toa, e):
    """Retardo de la ida y vuelta con los errores e de sorteo_reloj; toa (M, n_gnb) en s. La
    sincronizacion de red se cancela y quedan los cuatro errores de reloj, y la distancia es la mitad:
    toa + (g_tx + g_rx + ue_tx + ue_rx) / 2."""
    return toa + (e["g_tx"] + e["g_rx"] + e["ue_tx"] + e["ue_rx"]) / 2


# --------------------------------------------------------------------------- #
# Multi-RTT
# --------------------------------------------------------------------------- #
def _arranques(origins, init, area):
    """Puntos de partida de Gauss-Newton: el dado, o el centro de las estaciones y una rejilla de
    3 x 3 sobre la zona area = (lo, hi)."""
    if init is not None:
        return [np.asarray(init, float)]
    pts = [origins[:, :2].mean(0)]
    if area is not None:
        lo, hi = (np.asarray(a, float) for a in area)
        pts += [lo + (hi - lo) * np.array([fx, fy]) for fx in (1 / 6, 0.5, 5 / 6) for fy in (1 / 6, 0.5, 5 / 6)]
    return pts


def _gauss_newton(p, res_jac, w, iters):
    """Gauss-Newton ponderado con busqueda en la linea: si el paso entero no baja el coste, se parte
    por la mitad hasta 10 veces; si ninguno lo baja, se para. res_jac(p) -> (res (n,), J (n, 2)).
    -> (p, coste) con coste = sum w res^2."""
    res, J = res_jac(p)
    c = float((w * res ** 2).sum())
    for _ in range(iters):
        WJ = J * w[:, None]
        paso = np.linalg.solve(WJ.T @ J + 1e-6 * np.eye(2), WJ.T @ res)
        t = 1.0
        for _ in range(10):
            pn = p - t * paso
            rn, Jn = res_jac(pn)
            cn = float((w * rn ** 2).sum())
            if cn < c:
                break
            t /= 2
        else:
            break
        p, res, J, c = pn, rn, Jn, cn
    return p, c


def range_solve_xy(origins, ranges, z, w=None, init=None, iters=8, area=None):
    """Multilateracion ponderada en (x, y) a partir de distancias 3D absolutas, a la altura z del
    terminal. origins (n, 3), ranges (n,), pesos w (n,); n >= 2. Gauss-Newton desde cada punto de
    _arranques; se queda el de menor coste ponderado."""
    n = len(origins)
    if n < 2:
        return np.array([np.nan, np.nan])
    w = np.ones(n) if w is None else np.asarray(w, float)
    def res_jac(p):
        d3 = np.sqrt(((p - origins[:, :2]) ** 2).sum(1) + (z - origins[:, 2]) ** 2)
        return d3 - ranges, (p - origins[:, :2]) / d3[:, None]          # (n,), (n,2)
    return min((_gauss_newton(p, res_jac, w, iters) for p in _arranques(origins, init, area)),
               key=lambda pc: pc[1])[0]


def _estimate_arm(n_gnb, gpos, mask, toa_rtt, bw, ue_height, r_out=None, area=None):
    """Multi-RTT con `n_gnb` estaciones -> {"multirtt": (M, 2)}, NaN con menos de 2.

    toa_rtt (M, n_gnb): retardo de ida y vuelta de toa_ida_vuelta. r_out (M, n_gnb), si se da, recibe
    la distancia de ida y vuelta de cada estacion (para el E-CID). area = (lo, hi) de la zona, para
    los puntos de partida del resolvedor."""
    M = toa_rtt.shape[0]
    P = {"multirtt": np.full((M, 2), np.nan)}
    binm = C / bw
    for i in range(M):
        anchors = [g for g in range(n_gnb) if mask[i, g]]
        if not anchors:
            continue
        r_rtt = C * toa_rtt[i, anchors]                  # distancia de ida y vuelta
        r_rtt = np.round(r_rtt / binm) * binm            # cuantizada al ancho de banda
        r_rtt = np.maximum(r_rtt, 1.0)
        if r_out is not None:
            r_out[i, anchors] = r_rtt
        if len(anchors) >= 2:
            P["multirtt"][i] = range_solve_xy(gpos[anchors], r_rtt, ue_height, area=area)
    return P


# --------------------------------------------------------------------------- #
# E-CID
# --------------------------------------------------------------------------- #
def ecid_altura(X0, r, gpos, bore, ep, lam, sign, V, ue_height, front_deg=88.0, az_step=0.5,
                el_step=0.1, el_lo=-85.0, el_hi=10.0, chunk=1024):
    """E-CID con la altura del terminal conocida y la estacion de servicio (TS 38.305 cl. 4.3.4).
    Con 2 grupos verticales de puertos la elevacion del filtro adaptado es ambigua; no se estima:
    sale de la distancia y de las alturas, sin(el) = (ue_height - z_g) / r, y el filtro adaptado busca
    solo el acimut, sobre la instantanea del primer camino (el mismo tap de la distancia). La posicion
    es la estacion mas la distancia horizontal sqrt(r^2 - dz^2) en ese acimut.
    X0 (M, n_rx, Na), r (M,) con NaN donde no hay medida -> (M, 2), NaN sin medida. La elevacion se
    redondea a la rejilla de el_step grados."""
    out = np.full((len(r), 2), np.nan)
    ok = np.flatnonzero(np.isfinite(r))
    if not len(ok):
        return out
    az = np.deg2rad(np.arange(0, 360, az_step))
    el = np.deg2rad(np.arange(el_lo, el_hi + 1e-9, el_step))
    A, E = np.meshgrid(az, el)                                    # (n_el, n_az)
    d = np.stack([np.cos(E) * np.cos(A), np.cos(E) * np.sin(A), np.sin(E)], -1).reshape(-1, 3)
    Sc = np.conj(steer_bloques(ep, d, lam, sign, V)).reshape(len(el), len(az), -1)
    delante = (d @ (bore / np.linalg.norm(bore)) > np.cos(np.deg2rad(front_deg))).reshape(len(el), len(az))
    rr = r[ok]
    dz = ue_height - gpos[2]
    e_idx = np.clip(np.round((np.degrees(np.arcsin(np.clip(dz / rr, -1, 1))) - el_lo) / el_step),
                    0, len(el) - 1).astype(int)
    nb = Sc.shape[-1]
    x = X0[ok]
    az_est = np.empty(len(ok))
    for s in range(0, len(ok), chunk):
        Ss = Sc[e_idx[s:s + chunk]]                               # (n, n_az, nb)
        P = 0.0
        for b in range(x.shape[-1] // nb):                        # bloques de polarizacion
            for p in range(x.shape[1]):                           # puertos de terminal
                P = P + np.abs(np.einsum("naj,nj->na", Ss, x[s:s + chunk, p, b * nb:(b + 1) * nb])) ** 2
        P = np.where(delante[e_idx[s:s + chunk]], P, -1.0)
        az_est[s:s + chunk] = az[P.argmax(1)]
    dh = np.sqrt(np.maximum(rr ** 2 - dz ** 2, 0.0))
    out[ok] = gpos[:2] + dh[:, None] * np.column_stack([np.cos(az_est), np.sin(az_est)])
    return out


# --------------------------------------------------------------------------- #
# particion y ejecucion
# --------------------------------------------------------------------------- #
def alcance_y_particion(fro, rsrp, los, xy, indoor, gpos0, fold=0, n_folds=5, split_seed=0,
                        split_block_m=25.0, split_margin_m=5.0, min_rsrp_dbm=-140.0,
                        split_filas_ref=None):
    """El alcance y la particion de processing._build: por estacion, norma del canal entera no nula y
    RSRP >= min_rsrp_dbm (TS 38.304 cl. 5.2.3.2); se conservan los que alcanzan la estacion 0;
    pliegue geografico con celdas de split_block_m, banda de split_margin_m, estratos (vision
    directa de la estacion 0, interior y mitad lejana) y reparto de las celdas fijado por las
    split_filas_ref primeras filas. Devuelve (keep (M,), mask (M, n_gnb), (tr, va, te)) con los
    indices de las particiones sobre los conservados: la misma prueba que la red si los parametros
    son los de su entrenamiento."""
    mask = (fro > 0) & (rsrp >= min_rsrp_dbm)
    keep = mask[:, 0]
    xk = xy[keep]
    ref = None if split_filas_ref is None else np.flatnonzero(keep) < int(split_filas_ref)
    d_g = np.linalg.norm(xk - np.asarray(gpos0, np.float64)[:2], axis=1)
    d_med = np.median(d_g if ref is None else d_g[ref])
    estratos = np.column_stack([los[keep, 0], indoor[keep], d_g > d_med]).astype(np.int64)
    return keep, mask, split_geo(xk, (0.8, 0.1, 0.1), split_block_m, split_margin_m, fold=fold,
                                 n_folds=n_folds, split_seed=split_seed, estratos=estratos, ref=ref)


def run(data_dir, max_gnb=3, ue_height=1.5, rng_seed=0, t_rxtx_ns=(2.0, 10.0), per_ue_out=None,
        fold=0, n_folds=5, split_seed=0, est_snr_db=35.5, est_seed=0, split_block_m=25.0,
        split_margin_m=5.0, split_filas_ref=200000):
    """E-CID (con una estacion) y Multi-RTT (con 2 y 3) sobre los terminales de prueba del pliegue,
    para cada T1 de t_rxtx_ns (ns). Devuelve el resumen (error horizontal por metodo, brazo y T1;
    p50/p67/p80/p90 y media, en todos, vision directa y sin ella). Con `per_ue_out` (dict) guarda el
    error de cada terminal de prueba y su fila del conjunto (_te_raw)."""
    fro, rsrp, toa, los, xy, indoor, meta, forma = carga_instantaneas(data_dir, max_gnb)
    M, max_gnb = fro.shape
    n_total = M                                          # filas del conjunto, para el ruido de cada una
    assert est_snr_db is not None and int(meta["n_taps"]) > 200, \
        "hace falta est_snr_db y mas de 200 taps (la cola de ruido de primer_tap)"
    assert "virtualizado_desde" in meta, "el conjunto ha de ser de 32 puertos virtualizados"
    V = virtualization_matrix()
    n_rows, n_cols = N_COLS, N_ROWS                      # indice lento horizontal, rapido vertical
    lam = C / float(meta["fc"])
    bw = float(meta["bandwidth"])
    specs = meta["gnbs"][:max_gnb]
    gpos = np.array([s["pos"] for s in specs], np.float64)
    bores = np.array([gnb_boresight(s) for s in specs])

    keep, mask, (tr, va, te) = alcance_y_particion(fro, rsrp, los, xy, indoor, gpos[0], fold,
                                                   n_folds, split_seed, split_block_m, split_margin_m,
                                                   split_filas_ref=split_filas_ref)
    # p_ref del ruido de estimacion: la mediana de la potencia por elemento de recurso de la
    # estacion 0 entre los que la alcanzan (rsrp es P_RE_DBM + 10 log10 pot)
    p_ref = float(np.median(10.0 ** ((rsrp[mask[:, 0], 0] - P_RE_DBM) / 10.0)))
    raw_index = np.flatnonzero(keep)
    xy, los, mask, toa = xy[keep], los[keep], mask[keep], toa[keep]
    M = len(xy)
    print(f"[classical] {M} terminales que alcanzan la estacion 0 | n_gnb={max_gnb} | lam={lam*100:.2f} cm "
          f"BW={bw/1e6:.0f} MHz (celda de distancia {C/bw:.1f} m)")
    ue_xyz = np.concatenate([xy, np.full((M, 1), ue_height)], axis=1)

    # rejilla de direcciones de la calibracion del signo de fase y del eje vertical
    grid = dir_grid(np.arange(0, 360, 1.5), np.arange(-50.0, 10.0 + 1e-6, 1.0))

    # la calibracion usa la posicion verdadera: solo con terminales de entrenamiento con vision directa
    en_tr = np.zeros(M, bool)
    en_tr[tr] = True
    en_te = np.zeros(M, bool)
    en_te[te] = True
    cal_lg = [np.where(mask[:, g] & los[:, g] & en_tr)[0][:200] for g in range(max_gnb)]

    # lo que mide el despliegue: el canal estimado con el ruido de la red, en los terminales de
    # prueba que alcanza cada estacion y en los de calibracion
    filas_g = [np.union1d(np.where(mask[:, g] & en_te)[0], cal_lg[g]) for g in range(max_gnb)]
    med = instantaneas_estimadas(data_dir, [raw_index[f_] for f_ in filas_g], est_snr_db, p_ref,
                                 n_total, est_seed)
    X = np.zeros((M, max_gnb) + tuple(forma), np.complex64)   # tap mas fuerte del canal estimado
    X0 = np.zeros_like(X)                                # primer camino detectado, para el E-CID
    toa_det = np.full((M, max_gnb), np.nan)              # ToA detectado
    for g, (f_, d) in enumerate(zip(filas_g, med)):
        X[f_, g], X0[f_, g] = d["X_fuerte"], d["X_primero"]
        toa_det[f_, g] = toa[f_, g] + d["primero"] / ancho_pilotos()
        de_te = en_te[f_]
        print(f"[classical] gNB{g}: canal estimado a {est_snr_db} dB (p_ref {p_ref:.3g}) en {de_te.sum()} de "
              f"prueba; sin primer camino detectado {np.mean(~d['detectado'][de_te]) * 100:.2f} % (tap mas "
              f"fuerte); primer tap p50 {np.median(d['primero'][de_te]):.0f}, p90 "
              f"{np.percentile(d['primero'][de_te], 90):.0f}")
    cal_X = [(g, lg, X[lg, g]) for g, lg in enumerate(cal_lg) if len(lg)]

    def pooled_err(sign, sz=1.0):
        errs = []
        for g, lg, Xc in cal_X:
            ep = upa_elem_positions(bores[g], n_rows, n_cols, lam, sz=sz)
            dd = aoa_directions(Xc, ep, lam, sign, grid, bores[g], V)
            td = ue_xyz[lg] - gpos[g]; td /= np.linalg.norm(td, axis=1, keepdims=True)
            errs.append(np.degrees(np.arccos(np.clip((dd * td).sum(1), -1, 1))))
        return np.concatenate(errs)
    _cal = {(sg, sz): float(np.median(pooled_err(sg, sz))) for sg in (1.0, -1.0) for sz in (1.0, -1.0)}
    sign, sz = min(_cal, key=_cal.get)
    print(f"[classical] signo de fase {sign:+.0f} | eje vertical {sz:+.0f} | error angular mediano "
          f"con vision directa {_cal[(sign, sz)]:.1f} grados")

    # el panel de cada estacion, con el signo y el eje vertical calibrados
    ep_g = [upa_elem_positions(bores[g], n_rows, n_cols, lam, sz=sz) for g in range(max_gnb)]

    lo = np.asarray(meta["xy_min"], float); hi = np.asarray(meta["xy_max"], float)
    # un caso de reloj por T1: error Rx/Tx de estacion y terminal sorteado por equipo (sorteo_reloj)
    timings = [(f"rxtx{t:g}", t * 1e-9) for t in t_rxtx_ns]
    mask_pos = mask & en_te[:, None]                     # posiciones solo de los de prueba
    results = {}
    for tname, Tr in timings:
        rng = np.random.default_rng(rng_seed)
        toa_rtt = toa_ida_vuelta(toa_det, sorteo_reloj(M, max_gnb, Tr, rng))
        results[tname] = {}
        for n_gnb in range(1, max_gnb + 1):
            r_rtt = np.full((M, n_gnb), np.nan)
            P = _estimate_arm(n_gnb, gpos, mask_pos, toa_rtt, bw, ue_height,
                              r_out=r_rtt, area=(lo, hi))
            if n_gnb == 1:          # E-CID: la estacion de servicio, altura conocida, acimut en el primer camino
                P["ecid"] = ecid_altura(X0[:, 0], r_rtt[:, 0], gpos[0], bores[0], ep_g[0],
                                        lam, sign, V, ue_height)
            for p in P.values():                       # recortado a la zona de servicio
                np.clip(p, lo, hi, out=p)
            results[tname][f"{n_gnb}gNB"] = _metric_block(P, xy, te, los[:, 0])
            if per_ue_out is not None:
                per_ue_out[f"{tname}|{n_gnb}gNB"] = {
                    lab: np.linalg.norm(pos[te] - xy[te], axis=1)
                    for lab, pos in P.items()}
    if per_ue_out is not None:
        per_ue_out["_te_los0"] = los[te, 0]
        per_ue_out["_te_xy"] = xy[te]
        per_ue_out["_te_raw"] = raw_index[te]          # fila del conjunto de cada terminal de prueba
        per_ue_out["_te_nanc"] = mask[te].sum(1)       # estaciones que lo alcanzan
    return _summarize(results, data_dir, split_seed, max_gnb, meta)


def _metric_block(method_pos, xy, te, los0):
    """Por metodo y subconjunto (todos, vision directa, sin ella), la CDF del error horizontal
    (TR 38.843 cl. 6.4.1: p50/67/80/90 y media)."""
    def err(pos, idx):
        e = np.linalg.norm(pos[idx] - xy[idx], axis=1)
        return e[np.isfinite(e)]
    out = {}
    losb = los0[te]
    for label, pos in method_pos.items():
        for sub, idx in (("all", te), ("los", te[losb]), ("nlos", te[~losb])):
            e = err(pos, idx)
            if len(e) == 0:
                continue
            out[f"{label}_{sub}"] = dict(
                mae=float(e.mean()), p50=float(np.median(e)),
                p67=float(np.percentile(e, 67)), p80=float(np.percentile(e, 80)),
                p90=float(np.percentile(e, 90)), n=int(len(e)))
    return out


_MNAMES = {"ecid": "E-CID", "multirtt": "Multi-RTT"}


def _summarize(results, data_dir, split_seed, max_gnb, meta):
    """Resumen (dict) de los resultados y su tabla por pantalla."""
    summary = dict(data_dir=data_dir, split_seed=split_seed, max_gnb=max_gnb,
                   bandwidth=meta["bandwidth"], fc=meta["fc"], timings=results,
                   methods=list(_MNAMES.keys()))
    print("\n=== Posicionamiento clasico (prueba geografica; CDF p50/67/80/90) ===")
    for tname, arms in results.items():
        print(f"\n########## reloj: {tname} ##########")
        for arm, r in arms.items():
            print(f"\n[{arm}]")
            for meth in _MNAMES:
                row = r.get(f"{meth}_all")
                if not row:
                    continue
                los_r, nl_r = r.get(f"{meth}_los"), r.get(f"{meth}_nlos")
                extra = ""
                if los_r:
                    extra += f" | LOS p50 {los_r['p50']:.1f}/p90 {los_r['p90']:.1f}"
                if nl_r:
                    extra += f" | NLOS p50 {nl_r['p50']:.1f}/p90 {nl_r['p90']:.1f}"
                print(f"  {_MNAMES[meth]:<15} p50 {row['p50']:6.1f}  p67 {row['p67']:6.1f}  "
                      f"p80 {row['p80']:6.1f}  p90 {row['p90']:6.1f}  (n={row['n']}){extra}")
    return summary


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data_dir", default="data/rt_munich_dualpol_32p_r2_3gnb_273t_pil_400000ue")
    ap.add_argument("--max_gnb", type=int, default=3)
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--n_folds", type=int, default=5)
    ap.add_argument("--split_seed", type=int, default=0)
    ap.add_argument("--split_block_m", type=float, default=25.0)
    ap.add_argument("--split_margin_m", type=float, default=5.0)
    ap.add_argument("--split_filas_ref", type=int, default=200000)
    ap.add_argument("--est_snr_db", type=float, default=35.5,
                    help="SNR de estimacion de la entrada de la red; de ese canal salen las medidas")
    ap.add_argument("--est_seed", type=int, default=0)
    ap.add_argument("--t_rxtx_ns", type=float, nargs="+", default=[2.0, 10.0],
                    help="T1 del error Rx/Tx de estacion y terminal (ns), un caso de reloj por valor")
    ap.add_argument("--out", default="results/clasico/clasico.json")
    ap.add_argument("--por_terminal", default=None,
                    help=".npz con el error de cada metodo por terminal de prueba y su fila del conjunto")
    args = ap.parse_args()
    por = {} if args.por_terminal else None
    summary = run(args.data_dir, max_gnb=args.max_gnb, t_rxtx_ns=args.t_rxtx_ns, per_ue_out=por,
                  fold=args.fold, n_folds=args.n_folds, split_seed=args.split_seed,
                  est_snr_db=args.est_snr_db, est_seed=args.est_seed, split_block_m=args.split_block_m,
                  split_margin_m=args.split_margin_m, split_filas_ref=args.split_filas_ref)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\n-> {args.out}")
    if por is not None:
        plano = {}
        for k, v in por.items():
            if isinstance(v, dict):
                for lab, e in v.items():
                    plano[f"{k}|{lab}"] = np.asarray(e, np.float32)
            else:
                plano[k] = np.asarray(v)
        np.savez_compressed(args.por_terminal, **plano)
        print(f"-> {args.por_terminal}")


if __name__ == "__main__":
    main()
