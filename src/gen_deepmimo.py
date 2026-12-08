"""Conjuntos de DeepMIMO (escenarios trazados con Remcom Wireless InSite) con el formato de los de
Sionna, para la comparacion entre simuladores.

    python gen_deepmimo.py --escenario asu_campus_3p5 --n_ue 50000

El canal se calcula desde los rayos del escenario con canal_rayos.py (panel 8 x 8 V, diagrama tr38901,
agrupacion sintetica y 273 taps de la rejilla de los pilotos de los conjuntos de Sionna) y se
virtualiza a 16 puertos V, en el sector de 120 grados con mas terminales. Escribe
data/dm_<escenario>_V16p_273t_pil_<n>ue. Corre en la CPU (DeepMIMO 4.0.0b11, sin Sionna).
"""
import argparse
import contextlib
import io
import json
import os
import time

import numpy as np
import deepmimo as dm

import canal_rayos as cr
from virtualization import virtualization_matrix, apply_virtualization


def _fmt_hms(seconds):
    seconds = max(0, int(seconds))
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    return f"{h:d}h{m:02d}m{s:02d}s"


def sector_mas_poblado(rx_xy, tx_xy, activos, r_min=30.0, r_max=300.0, apertura=120.0, paso=5):
    """Acimut (grados) del sector de `apertura` grados, entre r_min y r_max de la estacion, con mas
    terminales activos, y la mascara de los que caen en el."""
    v = rx_xy - tx_xy
    r = np.linalg.norm(v, axis=1)
    az = np.degrees(np.arctan2(v[:, 1], v[:, 0]))
    en_r = activos & (r >= r_min) & (r <= r_max)
    dentro = lambda a: en_r & (np.abs((az - a + 180) % 360 - 180) <= apertura / 2)
    mejor = max(range(0, 360, paso), key=lambda a: int(dentro(a).sum()))
    return float(mejor), dentro(mejor)


def genera_rayos(escenario, n_ue=50000, semilla=0, inclinacion=10.0, data_root="data", por_shard=500,
                 fc=3.5e9):
    """Conjunto de una estacion, 16 puertos V, desde los rayos del escenario: n_ue terminales activos
    del sector de 120 grados (30-300 m) con mas terminales, sorteados con `semilla`, con los 273 taps
    exactos de la rejilla de los pilotos."""
    with contextlib.redirect_stdout(io.StringIO()):
        if escenario not in dm.get_available_scenarios():
            dm.download(escenario)
        d = dm.load(escenario, matrices=["rx_pos", "tx_pos", "delay", "phase", "power",
                                         "aod_az", "aod_el", "inter"])
    while not np.isscalar(getattr(d, "n_ue", 0)):
        d = d[0]                                         # primera estacion del escenario
    rx = np.asarray(d.rx_pos, np.float64)
    tx = np.asarray(d.tx_pos, np.float64).reshape(-1, 3)[0]
    tau = np.asarray(d.delay, np.float64)
    activos = (np.nan_to_num(tau, nan=-1.0) > 0).any(axis=1)
    acimut, sel = sector_mas_poblado(rx[:, :2], tx[:2], activos)
    idx = np.flatnonzero(sel)
    rng = np.random.default_rng(semilla)
    idx = np.sort(rng.choice(idx, min(n_ue, len(idx)), replace=False))
    print(f"{escenario}: estacion {tx.round(2)}, {int(activos.sum())} activos, sector centrado en "
          f"{acimut:.0f} grados con {int(sel.sum())}, se toman {len(idx)}", flush=True)
    R = cr.rotacion(cr.apuntamiento_de(tx, acimut, inclinacion))
    V = virtualization_matrix()[:64, :16]                # una polarizacion: 64 elementos -> 16 puertos
    fase = np.asarray(d.phase, np.float64)
    pot = np.asarray(d.power, np.float64)
    el, az = np.asarray(d.aod_el, np.float64), np.asarray(d.aod_az, np.float64)
    inter = np.asarray(d.inter)
    out = os.path.join(data_root, f"dm_{escenario}_V16p_{cr.N_RB}t_pil_{len(idx)}ue")
    os.makedirs(out, exist_ok=True)
    buf = {"H": [], "xy": [], "los": [], "indoor": [], "toa": []}
    n_shard, t0 = 0, time.time()
    for k, u in enumerate(idx):
        ok = np.isfinite(tau[u]) & (tau[u] > 0)
        # coeficiente sin la fase del retardo (canal_rayos la pone con el retardo relativo); la fase
        # del rayo es -360 fc tau + constante, y aod_el es el angulo cenital
        a = (np.sqrt(10.0 ** (pot[u, ok] / 10.0))
             * np.exp(1j * (np.deg2rad(fase[u, ok]) + 2 * np.pi * fc * tau[u, ok])))
        H = cr.taps_panel(a, tau[u, ok], np.deg2rad(el[u, ok]), np.deg2rad(az[u, ok]), R, fc)
        buf["H"].append(apply_virtualization(H, V))      # (16, 273)
        buf["xy"].append(rx[u, :2].astype(np.float32))
        buf["los"].append(bool((inter[u, ok] == 0).any()))
        buf["indoor"].append(False)
        buf["toa"].append(float(tau[u, ok].min()) if ok.any() else np.nan)
        if len(buf["H"]) == por_shard or k == len(idx) - 1:
            np.savez_compressed(os.path.join(out, f"shard_{n_shard:05d}.npz"),
                                H=np.stack(buf["H"]).astype(np.complex64),
                                xy=np.stack(buf["xy"]), los=np.array(buf["los"]),
                                indoor=np.array(buf["indoor"]), toa=np.array(buf["toa"])[:, None])
            n_shard += 1
            buf = {kk: [] for kk in buf}
            el_t = time.time() - t0
            print(f"PROGRESS {k + 1}/{len(idx)} | {(k + 1) / max(el_t, 1e-9):.0f} UE/s | {_fmt_hms(el_t)}",
                  flush=True)
    xy_sel = rx[idx, :2]
    meta = {
        "source": "deepmimo", "scenario": escenario, "deepmimo_version": getattr(dm, "__version__", "?"),
        "canal": "rayos de DeepMIMO por canal_rayos.py (panel, diagrama tr38901, agrupacion sintetica "
                 "de Sionna 2.0.1, taps de la rejilla de los pilotos), polarizacion V, virtualizado a 16 "
                 "puertos",
        "fc": fc, "bandwidth": cr.N_RB * 12 * cr.SCS_RB, "n_taps": cr.N_RB,
        "rejilla_taps": "pilotos", "delay_method": "pilotos_exactos",
        "n_tx_rows": 8, "n_tx_cols": 2, "n_pol": 1, "n_tx": 16, "n_rx": 1, "n_rx_ant": 1,
        "tx_polarization": "V", "rx_polarization": "V",
        "gnb_pos": [float(c) for c in tx], "gnb_azimuth_deg": acimut, "gnb_downtilt_deg": inclinacion,
        "n_gnb": 1, "gnbs": [{"pos": [float(c) for c in tx], "azimuth_deg": acimut,
                              "downtilt_deg": inclinacion, "look_at": None}],
        "sector_span_deg": 120.0, "sector_r_min": 30.0, "sector_r_max": 300.0, "ue_height": float(rx[idx, 2].mean()),
        "xy_min": [float(xy_sel[:, 0].min()), float(xy_sel[:, 1].min())],
        "xy_max": [float(xy_sel[:, 0].max()), float(xy_sel[:, 1].max())],
        "n_kept": int(len(idx)), "semilla": int(semilla),
        "virtualizado_desde": {"elementos": 64, "elementos_por_puerto": 4},
        "units": "meters, Hz",
    }
    with open(os.path.join(out, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print(f"escrito en {out}: {len(idx)} terminales, {n_shard} tramos", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser(description="Conjuntos DeepMIMO con el formato de Sionna (16 puertos V)")
    ap.add_argument("--escenario", default="asu_campus_3p5")
    ap.add_argument("--n_ue", type=int, default=50000,
                    help="50 000 (reconstruccion) o 54 720, el sector entero de asu (posicion)")
    ap.add_argument("--data_root", default="data")
    ap.add_argument("--semilla", type=int, default=0, help="sorteo de terminales")
    a = ap.parse_args()
    genera_rayos(a.escenario, a.n_ue, a.semilla, data_root=a.data_root)


if __name__ == "__main__":
    main()
