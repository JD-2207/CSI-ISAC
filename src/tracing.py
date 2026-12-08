"""Trazado de rayos de Munich con Sionna 2.0.1 RT: configuracion (RTSceneConfig, config_munich),
escena y estaciones, sorteo de posiciones en el sector, trazado de un lote con sus taps en la rejilla
de los pilotos y sus etiquetas (interior, vision directa, camino directo y ToA) y meta.json.

Lo usa gen_sionna. Necesita el entorno con sionna 2.0.1."""
from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np
import mitsuba as mi
import sionna
from sionna.rt import load_scene, PlanarArray, Transmitter, Receiver, PathSolver

from estimation import rb_freqs, rb_matrix, ancho_pilotos


C = 299_792_458.0                 # velocidad de la luz [m/s]
FC = 3.5e9                        # portadora de bajada FDD [Hz]
N_RB, SCS_RB = 273, 30e3          # rejilla de la CSI-RS: 273 bloques de 12 subportadoras de 30 kHz
N_TX_FILAS = N_TX_COLS = 8        # panel de la estacion 8 x 8
SAMPLES_PER_SRC = 1_000_000       # muestras del lanzamiento de rayos (el de Sionna)
LOS_TOL_S = 2.0e-9                # `direct`: |retardo del primer camino - geometrico| < tol


@dataclass
class RTSceneConfig:
    """Configuracion del trazado; los valores por defecto son los del conjunto de una estacion."""
    # "cross" = 2 elementos por posicion (128 elementos); "V" = 64 elementos
    tx_polarization: str = "cross"
    rx_polarization: str = "cross"        # "cross" -> 2 puertos de terminal (rango 2); "V" -> 1

    gnb_pos: Tuple[float, float, float] = (8.5, 21.0, 29.0)  # tejado, mastil de 3 m
    gnb_azimuth_deg: float = 60.0         # acimut del eje del panel
    gnb_downtilt_deg: float = 10.0        # inclinacion mecanica
    sector_span_deg: float = 120.0        # apertura en acimut en la que se sortean los terminales
    sector_r_min: float = 30.0            # [m] radio interior del sector
    sector_r_max: float = 300.0           # [m] radio exterior del sector
    ue_height: float = 1.5                # [m]
    roof_zmax: float = 100.0              # prueba de interior: techo a menos de esta altura sobre el terminal

    # Si se da, sustituye a los campos de una estacion. Cada entrada es un dict
    # {"pos": (x,y,z), "azimuth_deg": float, "downtilt_deg": float} o {"pos": (x,y,z), "look_at": (x,y,z)}.
    # Los terminales se sortean en el sector de la primera.
    gnbs: Optional[list] = None

    # dispersion difusa (patron y XPD de Sionna si son None)
    scattering_coefficient: float = 0.5
    scattering_pattern: Optional[tuple] = None   # (alpha_r, alpha_i, lambda) de BackscatteringPattern
    xpd_coefficient: Optional[float] = None

    max_depth: int = 10                   # interacciones
    refraction: bool = True
    diffraction: bool = False             # cuna UTD

    n_ue_total: int = 200                 # terminales conservados que se buscan (se sortean de mas)
    batch_size: int = 8                   # terminales por llamada al trazador
    seed: int = 40

    @property
    def n_tx(self) -> int:
        return N_TX_FILAS * N_TX_COLS * (2 if self.tx_polarization == "cross" else 1)

    @property
    def n_rx_ant(self) -> int:
        return 2 if self.rx_polarization == "cross" else 1

    @property
    def gnb_specs(self) -> list:
        """Lista de estaciones (al menos una)."""
        if self.gnbs:
            return [dict(s) for s in self.gnbs]
        return [{"pos": tuple(self.gnb_pos), "azimuth_deg": self.gnb_azimuth_deg,
                 "downtilt_deg": self.gnb_downtilt_deg}]

    @property
    def n_gnb(self) -> int:
        return len(self.gnb_specs)


def config_munich(gnb=1, **cambios) -> RTSceneConfig:
    """Configuracion de Munich de una estacion o del triangulo de tres. La estacion 0 es la de una
    estacion y fija el muestreo de terminales; las otras dos estan en tejados alrededor del
    centroide de la zona y apuntan a el."""
    cfg = RTSceneConfig(**cambios)
    if gnb == 3:
        centroide = (91.0, 163.894, cfg.ue_height)
        cfg.gnbs = [
            {"pos": tuple(cfg.gnb_pos), "azimuth_deg": cfg.gnb_azimuth_deg,
             "downtilt_deg": cfg.gnb_downtilt_deg},
            {"pos": (197.0, 140.0, 20.8), "look_at": centroide},
            {"pos": (73.0, 342.0, 25.3), "look_at": centroide},
        ]
    elif gnb != 1:
        raise ValueError(f"gnb={gnb}: solo hay configuracion de 1 o 3 estaciones")
    return cfg


def _set_scattering(scene, coeff: float, patron=None, xpd=None) -> None:
    """Pone el coeficiente de dispersion difusa en todos los materiales (Sionna lo deja a 0). Con
    `patron`, BackscatteringPattern(alpha_r, alpha_i, lambda); `xpd` es el coeficiente de
    polarizacion cruzada de la difusa."""
    for _, mat in scene.radio_materials.items():
        mat.scattering_coefficient = coeff
        if patron is not None:
            mat.scattering_pattern = sionna.rt.BackscatteringPattern(
                alpha_r=patron[0], alpha_i=patron[1], lambda_=patron[2])
        if xpd is not None:
            mat.xpd_coefficient = xpd


def _gnb_target_from_spec(spec: dict) -> list:
    """Punto al que apunta una estacion: el 'look_at' o el punto del suelo donde el eje del panel
    (acimut y inclinacion) lo corta."""
    pos = spec["pos"]
    if spec.get("look_at") is not None:
        return [float(c) for c in spec["look_at"]]
    az = np.deg2rad(spec["azimuth_deg"])
    dt = np.deg2rad(spec["downtilt_deg"])
    d = pos[2] / np.tan(dt)               # distancia horizontal a la que el eje corta el suelo
    return [float(pos[0] + d * np.cos(az)), float(pos[1] + d * np.sin(az)), 0.0]


def build_scene(cfg: RTSceneConfig) -> Tuple["sionna.rt.Scene", PathSolver]:
    """Carga la escena, activa la dispersion, configura los paneles y las estaciones orientadas y
    devuelve (escena, trazador)."""
    scene = load_scene(sionna.rt.scene.munich, merge_shapes=True)
    scene.frequency = FC
    _set_scattering(scene, cfg.scattering_coefficient, cfg.scattering_pattern, cfg.xpd_coefficient)

    # panel de la estacion con 0,5 lambda entre elementos en las dos direcciones
    scene.tx_array = PlanarArray(num_rows=N_TX_FILAS, num_cols=N_TX_COLS,
                                 vertical_spacing=0.5, horizontal_spacing=0.5,
                                 pattern="tr38901", polarization=cfg.tx_polarization)
    scene.rx_array = PlanarArray(num_rows=1, num_cols=1,
                                 vertical_spacing=0.5, horizontal_spacing=0.5,
                                 pattern="iso", polarization=cfg.rx_polarization)

    for k, spec in enumerate(cfg.gnb_specs):
        name = "gnb" if cfg.n_gnb == 1 else f"gnb{k}"
        tx = Transmitter(name, position=[float(c) for c in spec["pos"]])
        scene.add(tx)
        tx.look_at(_gnb_target_from_spec(spec))
    return scene, PathSolver()


def sample_positions(cfg: RTSceneConfig, scene, n: int,
                     rng: np.random.Generator) -> np.ndarray:
    """Sortea n posiciones [X, Y] de terminal, uniformes por area en el sector de la estacion
    (acimut uniforme en el eje +- apertura/2, radio entre r_min y r_max), recortadas a la escena."""
    az0 = np.deg2rad(cfg.gnb_azimuth_deg)
    half = np.deg2rad(cfg.sector_span_deg / 2.0)
    az = rng.uniform(az0 - half, az0 + half, size=n)
    r = np.sqrt(rng.uniform(cfg.sector_r_min ** 2, cfg.sector_r_max ** 2, size=n))
    x = cfg.gnb_pos[0] + r * np.cos(az)
    y = cfg.gnb_pos[1] + r * np.sin(az)
    xy = np.stack([x, y], axis=1).astype(np.float32)
    bbox = scene.mi_scene.bbox()
    lo = np.array([bbox.min.x, bbox.min.y], dtype=np.float64)
    hi = np.array([bbox.max.x, bbox.max.y], dtype=np.float64)
    xy[:, 0] = np.clip(xy[:, 0], lo[0], hi[0])
    xy[:, 1] = np.clip(xy[:, 1], lo[1], hi[1])
    return xy


def indoor_flags(scene, ue_xy: np.ndarray, ue_height: float,
                 zmax: float = 100.0) -> np.ndarray:
    """True si hay geometria (techo) a menos de zmax justo encima del terminal."""
    n = ue_xy.shape[0]
    o = mi.Point3f(ue_xy[:, 0], ue_xy[:, 1], np.full(n, ue_height, np.float32))
    d = mi.Vector3f(np.zeros(n, np.float32), np.zeros(n, np.float32), np.ones(n, np.float32))
    si = scene.mi_scene.ray_intersect(mi.Ray3f(o, d))
    hit = np.array(si.is_valid())
    dist = np.array(si.t)
    return hit & (dist < zmax)


def _los_geometric(scene, gnb_positions, ue: np.ndarray, eps: float = 0.3) -> np.ndarray:
    """Vision directa por (terminal, estacion): el segmento recto de la estacion al terminal no toca
    geometria. `eps` [m] se recorta en los dos extremos para que el rayo no empiece ni acabe en una
    superficie. ue: (n, 3) posiciones de los terminales. Devuelve (n_ue, n_gnb) bool."""
    out = np.zeros((ue.shape[0], len(gnb_positions)), dtype=bool)
    for g, pos in enumerate(gnb_positions):
        p = np.asarray(pos, np.float64)
        v = ue - p
        L = np.linalg.norm(v, axis=1)
        u = v / L[:, None]
        o = p[None] + eps * u
        ray = mi.Ray3f(mi.Point3f(*o.T.astype(np.float32)),
                       mi.Vector3f(*u.T.astype(np.float32)))
        ray.maxt = mi.Float(np.maximum(L - 2 * eps, 0.0).astype(np.float32))
        out[:, g] = ~np.array(scene.mi_scene.ray_test(ray))
    return out


def _los_flags(toa: np.ndarray, gnb_positions, ue: np.ndarray, tol_s: float) -> np.ndarray:
    """Camino directo por (terminal, estacion): True si el retardo del primer camino es el
    geometrico ||estacion - terminal|| / c. Con refraccion, un camino recto a traves de paredes llega
    con ese mismo retardo, asi que no equivale a la vision directa. toa: (n_ue, n_gnb), NaN si no
    llega (la comparacion da False)."""
    los = np.zeros(toa.shape, dtype=bool)
    for g, pos in enumerate(gnb_positions):
        geo_delay = np.linalg.norm(np.asarray(pos, np.float64) - ue, axis=1) / C
        los[:, g] = np.abs(toa[:, g] - geo_delay) < tol_s
    return los


def _first_path_toa(paths, n_ue: int, n_gnb: int) -> np.ndarray:
    """Retardo absoluto del primer camino por (terminal, estacion) [s] -> (n_ue, n_gnb) float64. Es
    el primer camino real (el directo o, sin vision directa, la primera reflexion), con su sesgo
    positivo sin vision directa. NaN si no llega ningun camino."""
    _, tau = paths.cir(normalize_delays=False, out_type="numpy")
    tau = np.asarray(tau).reshape(n_ue, n_gnb, -1)
    tau = np.where(np.isfinite(tau) & (tau > 0), tau, np.inf)
    toa = tau.min(axis=-1).astype(np.float64)
    toa[~np.isfinite(toa)] = np.nan
    return toa


def _taps_pilotos(paths, f_chunk: int = 64) -> np.ndarray:
    """Los 273 taps de la rejilla de los pilotos, exactos: la respuesta de los caminos en el centro
    de cada bloque, Hf(f_i) = suma_p a_p exp(-j 2 pi f_i tau_p), y su IDFT, los taps
    H_l = (1/273) suma_i Hf(f_i) exp(+j 2 pi f_i l / B_p), con B_p = 273 x 360 kHz (un tap cada
    10,17 ns). Sin sinc ni recorte: un retardo de mas de 273 taps se pliega. La fase f tau va en
    float64. Devuelve (rx, rx_ant, tx, tx_ant, tiempo, 273) complex64."""
    import torch, drjit
    a, tau = paths.cir(normalize_delays=True, out_type="torch")         # a (rx, rxa, tx, txa, P, t)
    f_t = torch.tensor(rb_freqs(N_RB, SCS_RB), dtype=torch.float64, device=tau.device)
    tau = tau.to(torch.float64)
    Hf = []
    for i0 in range(0, N_RB, f_chunk):                                  # por tramos de frecuencias
        E = torch.exp(-2j * np.pi * tau[..., None] * f_t[i0:i0 + f_chunk]).to(a.dtype)  # (rx, tx, P, f)
        Hf.append(torch.einsum("rstupk,rtpf->rstukf", a, E))
    Hf = torch.cat(Hf, dim=-1)
    A = torch.tensor(rb_matrix(N_RB, ancho_pilotos(N_RB, SCS_RB)), device=tau.device).to(a.dtype)   # (273, 273)
    H = (Hf @ A.conj() / N_RB).cpu().numpy()
    del a, tau, E, Hf; torch.cuda.empty_cache(); drjit.flush_malloc_cache()
    return H.astype(np.complex64)


def generate_batch(scene, solver, ue_xy: np.ndarray, cfg: RTSceneConfig) -> dict:
    """Traza un lote de terminales.

    Devuelve, despues de quitar los terminales sin potencia, un dict con
        H:      (M, n_rx_ant[, n_gnb], n_tx, 273) complex64 en retardo (sin el eje de puertos
                si n_rx_ant == 1 y sin el de estaciones si n_gnb == 1)
        xy:     (M, 2) float32
        los:    (M[, n_gnb]) bool    vision directa geometrica
        indoor: (M,) bool            techo encima del terminal
        direct: (M[, n_gnb]) bool    primer camino con el retardo geometrico
        toa:    (M, n_gnb) float64   retardo absoluto del primer camino [s] (NaN si no llega)
    """
    indoor = indoor_flags(scene, ue_xy, cfg.ue_height, cfg.roof_zmax)

    rx_names = []
    for i, (x, y) in enumerate(ue_xy):
        scene.add(Receiver(f"rx{i}", position=[float(x), float(y), cfg.ue_height]))
        rx_names.append(f"rx{i}")

    paths = solver(scene, max_depth=cfg.max_depth, los=True,
                   specular_reflection=True, diffuse_reflection=True,
                   refraction=cfg.refraction,
                   diffraction=cfg.diffraction,
                   edge_diffraction=False, diffraction_lit_region=True,
                   samples_per_src=SAMPLES_PER_SRC,
                   synthetic_array=True, seed=cfg.seed)

    H = _taps_pilotos(paths)[:, :, :, :, 0, :]                  # (B, n_rx_ant, n_gnb, n_tx, 273)
    # se quitan los ejes de tamano 1: el de puertos con n_rx_ant == 1 y el de estaciones con n_gnb == 1
    if cfg.n_rx_ant == 1:
        H = H[:, 0]
        if cfg.n_gnb == 1:
            H = H[:, 0]
    elif cfg.n_gnb == 1:
        H = H[:, :, 0]

    gnb_positions = [s["pos"] for s in cfg.gnb_specs]
    ue = np.column_stack([ue_xy[:, 0], ue_xy[:, 1],
                          np.full(len(ue_xy), cfg.ue_height)]).astype(np.float64)
    toa = _first_path_toa(paths, len(ue_xy), len(gnb_positions))   # antes de quitar los receptores
    direct = _los_flags(toa, gnb_positions, ue, LOS_TOL_S)
    los = _los_geometric(scene, gnb_positions, ue)
    if len(gnb_positions) == 1:
        direct, los = direct[:, 0], los[:, 0]

    for n in rx_names:
        scene.remove(n)

    # fuera los terminales sin ningun camino hacia ninguna estacion; en multiestacion se conserva el
    # que llega a una al menos
    power = np.sum(np.abs(H) ** 2, axis=tuple(range(1, H.ndim)))
    keep = power > 0
    return {"H": H[keep], "xy": ue_xy[keep].astype(np.float32), "los": los[keep],
            "indoor": indoor[keep], "direct": direct[keep], "toa": toa[keep]}


def generate_dataset(cfg: RTSceneConfig):
    """Genera el conjunto lote a lote, sorteando hasta tener n_ue_total terminales conservados
    (tope de 6 * n_ue_total intentos). Devuelve (yield) el dict de `generate_batch` de cada lote."""
    scene, solver = build_scene(cfg)
    rng = np.random.default_rng(cfg.seed)

    n_kept = 0
    n_attempts = 0
    max_attempts = 6 * cfg.n_ue_total
    shard = 0
    while n_kept < cfg.n_ue_total and n_attempts < max_attempts:
        b = cfg.batch_size
        ue_xy = sample_positions(cfg, scene, b, rng)
        # un lote con muchos caminos puede pasar el limite de memoria: se descarta y se sigue
        try:
            batch = generate_batch(scene, solver, ue_xy, cfg)
        except Exception as e:
            print(f"  [aviso] lote descartado ({type(e).__name__})", flush=True)
            for i in range(b):
                try:
                    scene.remove(f"rx{i}")
                except Exception:
                    pass
            n_attempts += b
            continue
        n_attempts += b
        n_kept += len(batch["xy"])
        shard += 1
        print(f"shard {shard}: attempted {b}, kept {len(batch['xy'])} "
              f"(LOS={int(batch['los'].sum())} directo={int(batch['direct'].sum())} | "
              f"indoor={int(batch['indoor'].sum())})  kept total={n_kept}/{cfg.n_ue_total}")
        yield batch

    if n_kept < cfg.n_ue_total:
        print(f"AVISO: tope de intentos ({max_attempts}); conservados {n_kept}/{cfg.n_ue_total}")


def meta_dict(cfg: RTSceneConfig) -> dict:
    """El meta.json de un tramo (serializable)."""
    return {
        "sionna_version": sionna.__version__,
        "scene": "munich",
        "fc": FC,
        "bandwidth": N_RB * 12 * SCS_RB,
        "n_sub": N_RB * 12,
        "n_taps": N_RB,
        "subcarrier_spacing": SCS_RB,
        "n_tx_rows": N_TX_FILAS,
        "n_tx_cols": N_TX_COLS,
        "n_tx": cfg.n_tx,
        "n_rx": 1,
        "tx_polarization": cfg.tx_polarization,
        "rx_polarization": cfg.rx_polarization,
        "n_rx_ant": cfg.n_rx_ant,
        "gnb_pos": list(cfg.gnb_pos),
        "gnb_azimuth_deg": cfg.gnb_azimuth_deg,
        "gnb_downtilt_deg": cfg.gnb_downtilt_deg,
        "n_gnb": cfg.n_gnb,
        "gnbs": [{"pos": [float(c) for c in s["pos"]],
                  "azimuth_deg": s.get("azimuth_deg"),
                  "downtilt_deg": s.get("downtilt_deg"),
                  "look_at": ([float(c) for c in s["look_at"]]
                              if s.get("look_at") is not None else None)}
                 for s in cfg.gnb_specs],
        "sector_span_deg": cfg.sector_span_deg,
        "sector_r_min": cfg.sector_r_min,
        "sector_r_max": cfg.sector_r_max,
        "ue_height": cfg.ue_height,
        "enable_scattering": True,
        "scattering_coefficient": cfg.scattering_coefficient,
        "scattering_pattern": cfg.scattering_pattern,
        "xpd_coefficient": cfg.xpd_coefficient,
        "max_depth": cfg.max_depth,
        "synthetic_array": True,
        "specular_reflection": True,
        "diffuse_reflection": True,
        "refraction": cfg.refraction,
        "diffraction": cfg.diffraction,
        "edge_diffraction": False,
        "diffraction_lit_region": True,
        "samples_per_src": SAMPLES_PER_SRC,
        "normalize_cfr": False,
        "nlos_only": False,
        "los_mode": "geometric",
        "save_toa": True,
        "delay_method": "pilotos_exactos",
        "seed": cfg.seed,
        "units": "meters, Hz",
        "rejilla_taps": "pilotos",
    }
