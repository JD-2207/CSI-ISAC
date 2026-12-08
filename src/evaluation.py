"""Evaluacion multiusuario: canal por bloque de recursos, capas por SVD, SGCS por capa, tasa MU-MIMO
con RZF y receptor MMSE por capa, y calibracion de sigma."""
import inspect

import numpy as np
import torch
from scipy.stats import norm

from model import MultiTaskAE
from estimation import rb_matrix
from representation import subband_edges, subband_from_rb

# rejilla de evaluacion: 273 bloques de recursos de 30 kHz
N_RB, SCS = 273, 30e3
# cadencia de los taps de la rejilla de los pilotos (estimation.ancho_pilotos)
B_TAP = N_RB * 12 * SCS


# ----------------------------------------------------------------- puntos de control
def load_model(ckpt, device):
    """Reconstruye el MultiTaskAE con la configuracion guardada en el punto de control y carga sus
    pesos. Devuelve (red en modo evaluacion, cfg)."""
    ck = torch.load(ckpt, map_location=device)
    cfg = ck.get("cfg", {})
    assert cfg.get("n_gnb") is None, "punto de control multiestacion: no es un MultiTaskAE"
    # cuantiza_modo no se pasa: la red evaluada cuantiza siempre con redondeo duro
    opciones = {k: cfg[k] for k in inspect.signature(MultiTaskAE).parameters
                if k in cfg and k != "cuantiza_modo"}
    if "mu_ley" in cfg and "mu" in inspect.signature(MultiTaskAE).parameters:
        opciones["mu"] = cfg["mu_ley"]
    if "loc_hidden" in opciones:
        opciones["loc_hidden"] = tuple(opciones["loc_hidden"])
    net = MultiTaskAE(**opciones).to(device)
    net.load_state_dict(ck["model"])
    net.eval()
    return net, cfg


# --------------------------------------------------- de la salida del modelo al canal por bloque
def pct(x, q=(10, 50, 90)):
    """Percentiles de x como dict {"p10": ..., ...}."""
    return {f"p{p}": float(np.percentile(x, p)) for p in q}


def a_complejo(t, n_rx):
    """(B, 2*n_rx, Na, Nt) real del alimentador -> (B, n_rx, Na, Nt) complejo."""
    a = t.detach().cpu().numpy()
    B, C, Na, Nt = a.shape
    a = a.reshape(B, 2, n_rx, Na, Nt)
    return a[:, 0] + 1j * a[:, 1]


def deshace_angular(Hc, n_rows, n_cols, n_pol):
    """Deshace la DFT angular (representation.to_angular): (..., Na, Nt) angular -> antena."""
    *b, Na, Nt = Hc.shape
    Hg = Hc.reshape(*b, n_pol, n_rows, n_cols, Nt)
    return np.fft.ifft2(Hg, axes=(-3, -2), norm="ortho").reshape(*b, Na, Nt)


def canal_por_rb(H, rbs):
    """(m, n_rx, Na, L) antena-retardo -> (m, RB, n_rx, Na) en el centro de cada bloque `rbs`.
    Los taps son los de la rejilla de los pilotos, de cadencia B_TAP."""
    L = H.shape[-1]
    A = rb_matrix(L, B_TAP, N_RB, SCS, rbs)
    return np.einsum("mrnl,fl->mfrn", H, A)


def bordes_subbanda(rbs, R, n_rb=N_RB, size=16):
    """Limites, sobre el eje de bloques muestreados `rbs`, de las N3 unidades de frecuencia del
    eType-II (TS 38.214 cl. 5.2.2.2.5): N3 = 18 con R = 1 y 35 con R = 2."""
    return np.searchsorted(rbs, subband_edges(R, n_rb, size))


def normaliza_filas(V):
    """Cada vector del ultimo eje a norma unidad."""
    return (V / (np.linalg.norm(V, axis=-1, keepdims=True) + 1e-12)).astype(np.complex64)


def por_bloque(Vsb, rbs, edges):
    """(m, R, Na, N3) por subbanda (conj(v_l), como lo da el modelo) -> (m, RB, R, Na): el
    precodificador v_l unitario de la unidad de cada bloque muestreado."""
    unidad = np.searchsorted(edges, rbs, side="right") - 1
    return normaliza_filas(np.conj(np.transpose(Vsb, (0, 3, 1, 2))))[:, unidad]


def capas(Hf):
    """(m, RB, n_rx, Na) -> (m, RB, n_rx, Na): fila l = vector singular derecho l, con la fase que
    deja numpy en cada bloque (indiferente para la SGCS y la tasa)."""
    _, _, vh = np.linalg.svd(Hf, full_matrices=False)
    return vh.conj().astype(np.complex64)


def reortogonaliza(V):
    """(m, RB, R, Na) -> lo mismo con las capas ortonormales por QR en el orden de las capas (la
    primera conserva su direccion)."""
    Q, _ = np.linalg.qr(np.swapaxes(V, -1, -2))                        # (m, RB, Na, R)
    return np.swapaxes(Q, -1, -2).astype(np.complex64)


# ------------------------------------------------------------------------------- metricas
def sgcs(v, w):
    """(m, RB, R, Na) unitarios -> (m, R): SGCS por capa, media sobre bloques."""
    return (np.abs(np.einsum("mfln,mfln->mfl", v.conj(), w)) ** 2).mean(1)


def unidades_de_canal(Hrb, edges):
    """Canal por bloque (m, RB, n_rx, Na), con todos los bloques, -> vector de cada unidad de
    frecuencia (m, R, Na, N3) como conj(v_l): los vectores propios de la covarianza del canal en la
    unidad (representation.subband_from_rb), el objetivo por unidad de TR 38.843."""
    return subband_from_rb(np.transpose(Hrb, (0, 2, 3, 1)), edges)


def unidades_de_capas(Crb, edges):
    """Capas por bloque como conj(v_l) (m, RB, R, Na), con todos los bloques, -> vector de cada
    unidad (m, R, Na, N3) como conj(v_l): por capa, el vector propio principal de la suma de
    v_l v_l^H sobre los bloques de la unidad."""
    return np.stack([subband_from_rb(np.transpose(Crb[:, :, l, :], (0, 2, 1)), edges)
                     for l in range(Crb.shape[2])], axis=1)


def sgcs_unidad(A, B):
    """(m, R, Na, N3) frente a (m, R, Na, N3), los dos como conj(v_l) -> (m, R): SGCS por capa en
    cada unidad de frecuencia, media sobre las unidades (TR 38.843 cl. 6.2.1)."""
    num = np.abs(np.einsum("mlas,mlas->mls", np.conj(A), B)) ** 2
    den = (np.abs(A) ** 2).sum(2) * (np.abs(B) ** 2).sum(2) + 1e-30
    return (num / den).mean(-1)


# ------------------------------------------------------------------- tasa MU-MIMO y Delta_C
def _agrupa(Hf, orden, K):
    """Canal (m, RB, n_rx, Na) de los terminales `orden`, cada uno normalizado a ganancia media
    unidad sobre sus bloques, puertos y antenas, en grupos de K -> (n_grupos, K, RB, n_rx, Na)."""
    m, F, n_rx, Na = Hf.shape
    g = np.mean(np.abs(Hf[orden]) ** 2, axis=(1, 2, 3), keepdims=True)
    return (Hf[orden] / np.sqrt(g + 1e-30)).reshape(len(orden) // K, K, F, n_rx, Na)


def delta_c(Hf, orden, K, snr_db):
    """Distancia a la propagacion favorable, Marzetta et al., ec. (7.5):
    Delta_C = log2|I_M + rho G G^H| / sum_k log2(1 + rho ||g_k||^2), que vale 1 con propagacion
    favorable. Cada puerto de terminal es una columna de G, sobre los mismos grupos de K terminales y
    la misma normalizacion que `tasa_desglosada`. Devuelve el cociente por grupo (media de numerador
    y denominador sobre bloques)."""
    Hn = _agrupa(Hf, orden, K)
    n_grupos, _, F, n_rx, Na = Hn.shape
    rho = 10 ** (snr_db / 10)
    num = np.zeros(n_grupos); den = np.zeros(n_grupos)
    for f in range(F):
        Gm = np.transpose(Hn[:, :, f].reshape(n_grupos, K * n_rx, Na).conj(), (0, 2, 1))   # (n_grupos, Na, K n_rx)
        gram = np.conj(np.transpose(Gm, (0, 2, 1))) @ Gm
        num += np.linalg.slogdet(np.eye(K * n_rx) + rho * gram)[1] / np.log(2)
        den += np.log2(1 + rho * np.real(np.einsum("gii->gi", gram))).sum(1)
    return num / den


def tasa_desglosada(Hf, V, orden, K, snr_db):
    """Tasa MU-MIMO con RZF sobre las capas realimentadas y receptor MMSE por capa.

    Hf: (m, RB, n_rx, Na) canal verdadero; V: (m, RB, R, Na) capas realimentadas; `orden`: los
    terminales que entran, en grupos consecutivos de K. Devuelve, por terminal de `orden`, la
    eficiencia espectral media sobre bloques y, por flujo, la potencia util, la fuga desde las otras
    capas del mismo terminal y la interferencia de los demas terminales a la salida del receptor
    MMSE, relativas al ruido de esa salida; util / (fuga + interferencia + 1) es la SINR del flujo.
    """
    Hn = _agrupa(Hf, orden, K)
    n_grupos, _, F, n_rx, Na = Hn.shape
    R = V.shape[2]
    Vg = V[orden].reshape(n_grupos, K, F, R, Na)
    snr = 10 ** (snr_db / 10)
    RK = K * R
    se = np.zeros((n_grupos, K))
    pot = np.zeros((n_grupos, K, R, 3))
    eye = np.eye(n_rx)
    propio = np.zeros((K, RK), bool)
    for k in range(K):
        propio[k, k * R:(k + 1) * R] = True
    for f in range(F):
        T = Vg[:, :, f].reshape(n_grupos, RK, Na)
        T = T / (np.linalg.norm(T, axis=2, keepdims=True) + 1e-12)
        Vm = np.transpose(T, (0, 2, 1))                                     # (n_grupos, Na, RK)
        gram = np.conj(np.transpose(Vm, (0, 2, 1))) @ Vm
        P = Vm @ np.linalg.inv(gram + (RK / snr) * np.eye(RK))
        P *= np.sqrt(snr / (np.sum(np.abs(P) ** 2, axis=(1, 2), keepdims=True) + 1e-12))
        A = np.einsum("gkrn,gnj->gkrj", Hn[:, :, f], P)                    # (n_grupos, K, n_rx, RK)
        Rfull = eye + A @ np.conj(np.transpose(A, (0, 1, 3, 2)))           # (n_grupos, K, n_rx, n_rx)
        for k in range(K):
            for r in range(R):
                j = k * R + r
                a = A[:, k, :, j]                                           # (n_grupos, n_rx)
                Rint = Rfull[:, k] - a[:, :, None] * np.conj(a[:, None, :])
                w = np.linalg.solve(Rint, a[:, :, None])[..., 0]           # filtro MMSE
                s = np.real(np.einsum("gi,gi->g", np.conj(a), w))
                se[:, k] += np.log2(1 + np.maximum(s, 0)) / F
                p = np.abs(np.einsum("gi,gij->gj", np.conj(w), A[:, k])) ** 2
                p /= np.sum(np.abs(w) ** 2, axis=1, keepdims=True) + 1e-30  # ruido de salida = 1
                pot[:, k, r, 0] += p[:, j] / F
                pot[:, k, r, 1] += (p[:, propio[k]].sum(1) - p[:, j]) / F
                pot[:, k, r, 2] += p[:, ~propio[k]].sum(1) / F
    return se.reshape(-1), pot.reshape(n_grupos * K, R, 3)


def tasas(Hf_rb, comparados, Ks, snrs, seed, sub, res, con_delta_c=False):
    """Tasa desglosada de cada metodo de `comparados` ((nombre, V), ...) para cada K y cada SNR, sobre
    los mismos grupos aleatorios para todos los metodos y SNR (una permutacion por K con la misma
    semilla). `snrs` es un numero o una lista. El primer par (Ks[0], snrs[0]) es la fila "tasa", con
    los arrays de `res` sin sufijo; con mas de un par todas las filas van ademas a "tasa_barrido" y los
    arrays de los demas pares llevan el sufijo _K<k>_snr<s>."""
    db = lambda x: float(10 * np.log10(np.mean(x) + 1e-30))
    snrs = [float(snrs)] if np.isscalar(snrs) else [float(s) for s in snrs]
    m = len(Hf_rb)
    filas_todas = []
    for K in Ks:
        orden = np.random.default_rng(seed).permutation(m)[:m // K * K]
        for snr_db in snrs:
            suf = "" if (K, snr_db) == (Ks[0], snrs[0]) else f"_K{K}_snr{snr_db:g}"
            filas = {}
            for nombre, V in comparados:
                se, pot = tasa_desglosada(Hf_rb, V, orden, K, snr_db)
                res[f"tasa_{nombre}_idx{suf}"] = sub[orden]
                res[f"se_{nombre}{suf}"] = se.astype(np.float32)
                res[f"potencias_{nombre}{suf}"] = pot.astype(np.float32)
                filas[nombre] = dict(tasa_agregada=float(se.sum() / (len(se) / K)),
                                     se_media=float(se.mean()), se_p5=float(np.percentile(se, 5)),
                                     util_db=db(pot[..., 0]), fuga_capas_db=db(pot[..., 1]),
                                     interferencia_db=db(pot[..., 2]))
            fila = dict(K=K, rate_snr=snr_db, n=int(len(sub)), **filas)
            if con_delta_c:
                _dc = delta_c(Hf_rb, orden, K, snr_db)
                fila["delta_C"] = dict(media=float(_dc.mean()), **pct(_dc))
            filas_todas.append(fila)
    out = {"tasa": filas_todas[0]}
    if len(filas_todas) > 1:
        out["tasa_barrido"] = filas_todas
    return out


# ----------------------------------------------------------------- calibracion de sigma
# probabilidades nominales de la calibracion
NIVELES = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99]


def calibracion(e, s, dist):
    """Cobertura de los intervalos centrales de probabilidad nominal p de la sigma predicha: e (n, 2)
    errores por eje, s (n, 2) sigmas, dist "gauss" o laplaciana. Devuelve la cobertura medida por eje
    y si la sigma es ancha o estrecha."""
    filas = {}
    for p in NIVELES:
        # cuantil del intervalo central en desviaciones tipicas: gaussiana Phi^-1((1 + p)/2);
        # laplaciana -ln(1 - p) escalas b, con b = sigma / raiz de 2
        q = norm.ppf((1 + p) / 2) if dist == "gauss" else -np.log(1 - p) / np.sqrt(2.0)
        cob = (np.abs(e) <= q * s).mean(axis=0)
        filas[f"{p:g}"] = dict(nominal=p, x=float(cob[0]), y=float(cob[1]))
    medio = np.mean([(v["x"] + v["y"]) / 2 - v["nominal"] for v in filas.values()])
    return dict(distribucion=dist, cobertura=filas,
                direccion=("sigma demasiado ancha (conservadora)" if medio > 0.01 else
                           "sigma demasiado estrecha (optimista)" if medio < -0.01 else
                           "calibrada dentro de 1 punto"),
                desviacion_media=float(medio))
