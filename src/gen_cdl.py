"""Canal CDL de 3GPP (TR 38.901, cl. 7.7.1) con el formato de los conjuntos del proyecto, para la
comparacion entre simuladores. Solo reconstruccion: cada realizacion de CDL sortea de nuevo los
clusters, asi que no hay posicion asociada y `xy` se escribe a cero.

Corre en el entorno con Sionna 0.19.1 y TensorFlow 2.15 (no en el de Sionna 2.0 RT), en la CPU.
Misma configuracion que los conjuntos V de Munich y de DeepMIMO: panel 8 x 8 V con el diagrama de
TR 38.901, terminal de un elemento V omni, 273 taps exactos de la rejilla de los pilotos
(canal_rayos.nucleo_pilotos) y virtualizacion a 16 puertos (virtualization.py).

    python gen_cdl.py --profile B --n 50000 --out data/cdl_B_V16p_273t_pil_50000
"""
import os
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import sys
import types
# Sionna 0.19 importa sionna.rt (mitsuba), que falla en Windows sin la libreria LLVM de Dr.Jit; solo
# hace falta sionna.channel, asi que sionna.rt se sustituye por un modulo vacio.
sys.modules["sionna.rt"] = types.ModuleType("sionna.rt")

import json
import argparse
import numpy as np
import sionna

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from canal_rayos import nucleo_pilotos
from virtualization import virtualization_matrix

FC = 3.5e9
DELAY_SPREAD = 100e-9    # TR 38.901 v19.2.0, Tabla 7.7.3-1: dispersion de retardo nominal


def build_cdl(profile, fc):
    """Modelo CDL de Sionna 0.19 con un panel 8 x 8 V en la estacion y un terminal de una antena."""
    ue_array = sionna.channel.tr38901.PanelArray(
        num_rows_per_panel=1, num_cols_per_panel=1,
        polarization="single", polarization_type="V",
        antenna_pattern="omni", carrier_frequency=fc)
    gnb_array = sionna.channel.tr38901.PanelArray(
        num_rows_per_panel=8, num_cols_per_panel=8,
        polarization="single", polarization_type="V",
        antenna_pattern="38.901", carrier_frequency=fc)
    cdl = sionna.channel.tr38901.CDL(
        model=profile, delay_spread=DELAY_SPREAD, carrier_frequency=fc,
        ut_array=ue_array, bs_array=gnb_array, direction="downlink", min_speed=0.0)
    return cdl, gnb_array.num_ant


def cir_to_taps(a, tau):
    """(a, tau) -> taps (M, n_ant, 273) con retardos relativos al primer camino valido y los 273
    taps exactos de la rejilla de los pilotos (canal_rayos.nucleo_pilotos)."""
    a = np.asarray(a)[:, 0, 0, 0, :, :, 0]                # (B, n_ant, n_paths)
    tau = np.asarray(tau)[:, 0, 0, :].astype(np.float64)  # (B, n_paths)
    validos = tau >= 0
    tau = tau - np.min(np.where(validos, tau, np.inf), axis=1, keepdims=True)
    B, P = tau.shape
    g = nucleo_pilotos(np.where(validos, tau, 0.0).reshape(-1)).reshape(B, P, -1)   # (B, P, 273)
    g = np.where(validos[:, :, None], g, 0.0)
    return np.einsum("bap,bpl->bal", a, g).astype(np.complex64)


def _save_shard(out, shard_id, H):
    """Escribe un shard con etiquetas ficticias (sin localizacion)."""
    m = len(H)
    np.savez_compressed(
        os.path.join(out, f"shard_{shard_id:04d}.npz"),
        H=H.astype(np.complex64),
        xy=np.zeros((m, 2), np.float32),
        los=np.zeros(m, bool),                    # CDL-B/C son perfiles NLOS
        indoor=np.zeros(m, bool))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", required=True, choices=["A", "B", "C", "D", "E"])
    ap.add_argument("--n", type=int, default=10000, help="numero de realizaciones CDL")
    ap.add_argument("--out", required=True, help="directorio de salida (data/cdl_<P>_<n>)")
    ap.add_argument("--batch", type=int, default=500)
    ap.add_argument("--shard", type=int, default=5000, help="muestras por shard .npz")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    sionna.config.seed = args.seed
    np.random.seed(args.seed)
    os.makedirs(args.out, exist_ok=True)
    cdl, n_ant = build_cdl(args.profile, FC)
    V = virtualization_matrix()[:64, :16]                  # una polarizacion: 64 elementos -> 16 puertos
    print(f"[cdl] profile CDL-{args.profile}  n={args.n}  n_ant={n_ant}  fc={FC/1e9:g}GHz "
          f"273 taps de la rejilla de los pilotos  DS={DELAY_SPREAD*1e9:g}ns")

    buf, made, shard_id = [], 0, 0
    while made < args.n:
        b = min(args.batch, args.n - made)
        a, tau = cdl(batch_size=b, num_time_steps=1, sampling_frequency=1.0)
        H = cir_to_taps(a, tau)                                                  # (b, 64, 273)
        buf.append(np.einsum("bel,ep->bpl", H, V).astype(np.complex64))          # (b, 16, 273)
        made += b
        while sum(len(x) for x in buf) >= args.shard:
            allH = np.concatenate(buf)
            _save_shard(args.out, shard_id, allH[:args.shard])
            shard_id += 1
            buf = [allH[args.shard:]]
        print(f"  {made}/{args.n} samples ({shard_id} shards)", end="\r")
    if sum(len(x) for x in buf):
        _save_shard(args.out, shard_id, np.concatenate(buf))
        shard_id += 1

    meta = dict(source="cdl", cdl_profile=args.profile, n_tx_rows=8, n_tx_cols=2, n_pol=1, n_tx=16,
                n_rx=1, n_rx_ant=1, tx_polarization="V", rx_polarization="V",
                antenna_pattern_bs="38.901", fc=FC, bandwidth=273 * 12 * 30e3, n_taps=273,
                rejilla_taps="pilotos", delay_method="pilotos_exactos",
                delay_spread=DELAY_SPREAD, n_samples=int(args.n),
                virtualizado_desde={"elementos": 64, "elementos_por_puerto": 4},
                # sin posiciones (xy = 0) el alimentador da una sola clase de estrato; CDL va con
                # particion aleatoria
                gnb_pos=[0.0, 0.0, 0.0], n_gnb=1,
                xy_min=[0.0, 0.0], xy_max=[1.0, 1.0],
                note="stochastic 38.901 CDL; NO position labels (xy=0); recon-only.")
    with open(os.path.join(args.out, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print(f"\n[done] {shard_id} shards + meta.json -> {args.out}")


if __name__ == "__main__":
    main()
