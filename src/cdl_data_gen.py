"""Stochastic 3GPP CDL channel generator (TR 38.901 §7.7.1) -> project shard contract.

Produces a recon-only CSI dataset from Sionna's VALIDATED CDL implementation, so we can
show the CSI-compression model generalizes to the SPEC (statistical 38.901) channel that
the 38.843 CSI EVM uses as baseline -- closing the "only tested on ray tracing" gap for the
COMMS half. There are NO position labels: CDL re-randomizes clusters per realization, so the
geometry->position map localization needs is UNDEFINED here (that is precisely why the sensing
half requires the deterministic RT channel -- the ISAC trade). `xy` is written as zeros.

RUNS IN THE `chgen` ENV (Sionna 0.19.1 + TensorFlow 2.15), NOT `venv` (which is Sionna-2.0 RT,
no TF). CPU is fine -- CDL is cheap. Output is consumed back in `venv` by build_multitask_feeds.

Geometry mirrors the RT datasets: 8x8 single-pol-V UPA gNB (64 elem), single-antenna UE,
3.5 GHz, 100 MHz / 1024 subcarriers, first-path-normalized delay, truncated to n_taps=64.
Each batch element is an independent CDL realization (random ray phases / coupling / XPR /
cluster rotation) = one "UE-like" sample of the same profile.

Usage (from src/, chgen env):
  mamba run -n chgen python cdl_data_gen.py --profile B --n 10000 --out data/cdl_B_10000
  mamba run -n chgen python cdl_data_gen.py --profile C --n 10000 --out data/cdl_C_10000
  mamba run -n chgen python cdl_data_gen.py --profile B --n 200 --out data/cdl_B_smoke --smoke
"""
import os
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")   # CPU: CDL is cheap, avoids GPU/driver juggling
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import sys
import types
# Sionna 0.19's __init__ does `from . import rt` (mitsuba), which FATALLY fails on Windows when
# the Dr.Jit LLVM backend (LLVM-C.dll) is absent. We only need `sionna.channel` (the TF-based CDL),
# which is imported BEFORE rt in sionna/__init__. Stub `sionna.rt` so the rt import is a no-op --
# the CDL path never touches ray tracing.
sys.modules["sionna.rt"] = types.ModuleType("sionna.rt")

import json
import argparse
import numpy as np
import tensorflow as tf
import sionna

C = 299_792_458.0

# 38.901 CDL nominal delay spreads (seconds) -- representative dense-urban NLOS values.
# CDL profiles are DS-normalized; you scale by delay_spread. B/C are the NLOS dense-multipath
# profiles closest to our Munich NLOS regime.
DEFAULT_DS = {"A": 100e-9, "B": 100e-9, "C": 100e-9, "D": 100e-9, "E": 100e-9}


def build_cdl(profile, fc, ue_speed):
    """Sionna-0.19 CDL model with an 8x8 single-pol-V UPA gNB and a single-antenna UE."""
    ue_array = sionna.channel.tr38901.PanelArray(
        num_rows_per_panel=1, num_cols_per_panel=1,
        polarization="single", polarization_type="V",
        antenna_pattern="omni", carrier_frequency=fc)
    gnb_array = sionna.channel.tr38901.PanelArray(
        num_rows_per_panel=8, num_cols_per_panel=8,          # 64-elem UPA, matches RT geometry
        polarization="single", polarization_type="V",
        antenna_pattern="omni", carrier_frequency=fc)
    cdl = sionna.channel.tr38901.CDL(
        model=profile, delay_spread=DEFAULT_DS[profile], carrier_frequency=fc,
        ut_array=ue_array, bs_array=gnb_array, direction="downlink", min_speed=ue_speed)
    return cdl, gnb_array.num_ant


def cir_to_delay_csi(a, tau, n_sub, bandwidth, n_taps):
    """(a, tau) CIR -> first-path-normalized delay-domain CSI (M, n_ant, n_taps).

    Builds the wideband CFR H(f)=sum_p a_p exp(-j2pi f (tau_p - tau_min)) on a contiguous
    baseband subcarrier grid (f_k = k*B/n_sub), then IFFT over frequency and keep n_taps --
    the SAME delay contract as sionna_rt_gen.cfr_to_delay. Subtracting tau_min per sample =
    normalize_delays=True (first arrival at tap 0, energy delay-compact).
    """
    a = np.asarray(a)          # DL: [B, num_rx=1, rx_ant=1, num_tx=1, tx_ant=n_ant, n_paths, time=1]
    tau = np.asarray(tau)      # [B, num_rx=1, num_tx=1, n_paths]
    B = a.shape[0]
    # DL gNB (tx) carries the 64 antennas at axis 4; collapse singleton rx/tx/time -> (B, n_ant, n_paths)
    a = a[:, 0, 0, 0, :, :, 0]
    tau = tau[:, 0, 0, :]                                   # (B, n_paths)
    tau = tau - np.nanmin(np.where(tau >= 0, tau, np.inf), axis=1, keepdims=True)  # normalize_delays
    scs = bandwidth / n_sub
    fk = (np.arange(n_sub) * scs).astype(np.float64)        # (n_sub,) baseband grid
    # CFR: sum over paths of gain * exp(-j2pi f tau). einsum over (ant,path) x (freq,path).
    phase = np.exp(-2j * np.pi * tau[:, None, :] * fk[None, :, None])  # (B, n_sub, n_paths)
    cfr = np.einsum("bap,bfp->baf", a, phase)               # (B, n_ant, n_sub)
    h_delay = np.fft.ifft(cfr, axis=-1)[..., :n_taps]
    return h_delay.astype(np.complex64)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", required=True, choices=["A", "B", "C", "D", "E"])
    ap.add_argument("--n", type=int, default=10000, help="number of CDL realizations (samples)")
    ap.add_argument("--out", required=True, help="output dataset dir (data/cdl_<P>_<n>)")
    ap.add_argument("--fc", type=float, default=3.5e9)
    ap.add_argument("--bandwidth", type=float, default=100e6)
    ap.add_argument("--n_sub", type=int, default=1024)
    ap.add_argument("--n_taps", type=int, default=64)
    ap.add_argument("--ue_speed", type=float, default=0.0)
    ap.add_argument("--batch", type=int, default=500)
    ap.add_argument("--shard", type=int, default=5000, help="samples per .npz shard")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    if args.smoke:
        args.n = min(args.n, 200); args.batch = min(args.batch, 100); args.shard = 200

    sionna.config.seed = args.seed
    np.random.seed(args.seed)
    os.makedirs(args.out, exist_ok=True)
    cdl, n_ant = build_cdl(args.profile, args.fc, args.ue_speed)
    print(f"[cdl] profile CDL-{args.profile}  n={args.n}  n_ant={n_ant}  fc={args.fc/1e9:g}GHz "
          f"BW={args.bandwidth/1e6:g}MHz/{args.n_sub}sc  DS={DEFAULT_DS[args.profile]*1e9:g}ns")

    buf, made, shard_id = [], 0, 0
    while made < args.n:
        b = min(args.batch, args.n - made)
        a, tau = cdl(batch_size=b, num_time_steps=1, sampling_frequency=1.0)
        H = cir_to_delay_csi(a, tau, args.n_sub, args.bandwidth, args.n_taps)   # (b, n_ant, n_taps)
        buf.append(H); made += b
        # flush full shards
        while sum(len(x) for x in buf) >= args.shard or (made >= args.n and buf):
            allH = np.concatenate(buf); take = min(args.shard, len(allH))
            _save_shard(args.out, shard_id, allH[:take])
            shard_id += 1
            rem = allH[take:]
            buf = [rem] if len(rem) else []
            if made >= args.n and not buf:
                break
        print(f"  {made}/{args.n} samples ({shard_id} shards)", end="\r")

    meta = dict(source="cdl", cdl_profile=args.profile, n_tx_rows=8, n_tx_cols=8, n_rx_ant=1,
                fc=args.fc, bandwidth=args.bandwidth, n_sub=args.n_sub, n_taps=args.n_taps,
                delay_spread=DEFAULT_DS[args.profile], n_samples=int(args.n),
                xy_min=[0.0, 0.0], xy_max=[1.0, 1.0],   # dummy: loc UNDEFINED for CDL
                note="stochastic 38.901 CDL; NO position labels (xy=0); recon-only.")
    with open(os.path.join(args.out, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print(f"\n[done] {shard_id} shards + meta.json -> {args.out}")


def _save_shard(out, shard_id, H):
    """Write one shard with dummy loc labels (recon-only)."""
    m = len(H)
    np.savez_compressed(
        os.path.join(out, f"shard_{shard_id:04d}.npz"),
        H=H.astype(np.complex64),
        xy=np.zeros((m, 2), np.float32),          # loc undefined for CDL
        los=np.zeros(m, bool),                    # CDL-B/C are NLOS profiles
        indoor=np.zeros(m, bool))


if __name__ == "__main__":
    main()
