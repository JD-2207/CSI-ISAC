"""Canal en taps del panel de la estacion a partir de rayos sueltos (coeficiente, retardo y direccion
de salida), con las mismas cuentas que Sionna 2.0.1 RT con agrupacion sintetica. Lo usan gen_deepmimo
y gen_cdl para que sus canales tengan el mismo panel, diagrama y taps que los conjuntos de Sionna.

  - panel: posiciones de PlanarArray 8 x 8 (indice lento horizontal, rapido vertical, media longitud
    de onda), giradas con la orientacion de la estacion (acimut y elevacion de look_at, sin alabeo);
  - fase de cada elemento: e^(+j 2 pi / lambda (posicion girada . direccion de salida));
  - diagrama: elemento V de TR 38.901, Tabla 7.3-1 (8 dBi, 65 grados, 30 dB), en el sistema del panel;
  - banda base: a e^(-j 2 pi fc (tau - tau_min)) y los 273 taps exactos de la rejilla de los pilotos
    (nucleo_pilotos, como tracing._taps_pilotos).
"""
import numpy as np

C = 299_792_458.0
N_RB, SCS_RB = 273, 30e3
N_FILAS, N_COLS, SEPARACION = 8, 8, 0.5


def nucleo_pilotos(t_rel):
    """(P, 273) complex: lo que cada camino de retardo t_rel [s] aporta a los 273 taps de la rejilla
    de los pilotos, g_p(l) = (1/273) suma_i exp(-j 2 pi f_i t_p) exp(+j 2 pi f_i l / B_p), con f_i el
    centro del bloque i y B_p = 273 x 360 kHz."""
    f = (np.arange(12 * N_RB) - (12 * N_RB - 1) / 2.0).reshape(N_RB, 12).mean(1) * SCS_RB
    l = np.arange(N_RB)
    E = np.exp(-2j * np.pi * np.asarray(t_rel, np.float64)[:, None] * f[None, :])     # (P, 273)
    A = np.exp(2j * np.pi * np.outer(f, l) / (N_RB * 12 * SCS_RB)) / N_RB              # (273, 273)
    return E @ A


def posiciones_panel():
    """Posiciones (en longitudes de onda) de los elementos del panel en su sistema (eje x =
    apuntamiento), (64, 3)."""
    k = np.arange(N_FILAS * N_COLS)
    h, v = k // N_FILAS, k % N_FILAS
    y = (h - (N_COLS - 1) / 2.0) * SEPARACION
    z = -(v - (N_FILAS - 1) / 2.0) * SEPARACION
    return np.stack([np.zeros_like(y, float), y, z], axis=1)


def rotacion(apuntamiento):
    """Matriz de giro del panel (sistema del panel -> escena) para un vector de apuntamiento:
    Rz(acimut) Ry(elevacion) sin alabeo, como Transmitter.look_at."""
    b = np.asarray(apuntamiento, float)
    b = b / np.linalg.norm(b)
    az = np.arctan2(b[1], b[0])
    el = np.arcsin(-b[2])
    ca, sa, ce, se = np.cos(az), np.sin(az), np.cos(el), np.sin(el)
    return np.array([[ca, -sa, 0], [sa, ca, 0], [0, 0, 1.0]]) @ np.array(
        [[ce, 0, se], [0, 1, 0], [-se, 0, ce]])


def apuntamiento_de(pos, acimut_deg, inclinacion_deg):
    """Vector de apuntamiento hacia el punto del suelo que dan el acimut y la inclinacion."""
    az, dt = np.deg2rad(acimut_deg), np.deg2rad(inclinacion_deg)
    d = pos[2] / np.tan(dt)
    objetivo = np.array([pos[0] + d * np.cos(az), pos[1] + d * np.sin(az), 0.0])
    return objetivo - np.asarray(pos, float)


def diagrama_tr38901(theta, phi):
    """Amplitud del campo (raiz de la ganancia lineal) del elemento V de TR 38.901 Tabla 7.3-1;
    theta cenital y phi acimutal en radianes, en el sistema del panel."""
    phi = (phi + np.pi) % (2 * np.pi) - np.pi
    t3 = p3 = np.deg2rad(65.0)
    a_v = -np.minimum(12.0 * ((theta - np.pi / 2) / t3) ** 2, 30.0)
    a_h = -np.minimum(12.0 * (phi / p3) ** 2, 30.0)
    a_db = -np.minimum(-(a_v + a_h), 30.0) + 8.0
    return np.sqrt(10.0 ** (a_db / 10.0))


def direccion(theta, phi):
    """Vector unitario de los angulos cenital theta y acimutal phi (radianes)."""
    st = np.sin(theta)
    return np.stack([st * np.cos(phi), st * np.sin(phi), np.cos(theta)], axis=-1)


def taps_panel(a, tau, theta_t, phi_t, R, fc):
    """Taps (64, 273) complex64 de un terminal de un elemento.

    a: (P,) coeficientes complejos de los rayos sin diagrama de la estacion, tau: (P,) retardos [s],
    theta_t, phi_t: (P,) direccion de salida en la escena [rad], R: rotacion del panel. Los rayos no
    validos (tau < 0 o no finito) se ignoran."""
    pos_norm = posiciones_panel()
    ok = np.isfinite(tau) & (tau >= 0) & np.isfinite(a)
    a, tau, theta_t, phi_t = a[ok], tau[ok], theta_t[ok], phi_t[ok]
    if a.size == 0:
        return np.zeros((pos_norm.shape[0], N_RB), np.complex64)
    lam = C / fc
    k_glob = direccion(theta_t, phi_t)                         # (P, 3)
    k_loc = k_glob @ R                                         # R^T k: al sistema del panel
    th_l = np.arccos(np.clip(k_loc[:, 2], -1.0, 1.0))
    ph_l = np.arctan2(k_loc[:, 1], k_loc[:, 0])
    a = a * diagrama_tr38901(th_l, ph_l)
    pos = (R @ (pos_norm * lam).T).T                           # (64, 3) en la escena
    fase_elem = np.exp(1j * 2 * np.pi / lam * (pos @ k_glob.T))   # (64, P)
    t_rel = tau - tau.min()
    a_b = a * np.exp(-1j * 2 * np.pi * fc * t_rel)             # banda base
    H = (fase_elem * a_b[None, :]) @ nucleo_pilotos(t_rel)     # (64, 273)
    return H.astype(np.complex64)
