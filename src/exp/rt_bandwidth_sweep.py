"""Bandwidth sweep for the sub-meter localization experiment (3.5 GHz / n78).

Generates 40k-UE RT datasets at 200 MHz and 400 MHz, modelling intra-band
carrier aggregation in n78 (3300-3800 MHz, 500 MHz total): 200 MHz = 2x100 MHz
CC (realistic), 400 MHz = 4x100 MHz CC (band-edge / peak). Everything else is
identical to the 100 MHz set so ONLY delay resolution (c/B) changes:
  100 MHz -> 3.0 m,  200 MHz -> 1.5 m,  400 MHz -> 0.75 m.

n_taps stays 64 (same model + same eta=1/32): at higher B those 64 taps are
finer delay bins, which is precisely the ranging-resolution gain. batch_size and
cfr_chunk stay 25/64 -- the generator chunks the frequency axis, so wider B just
adds chunks (Dr.Jit per-call tensor unchanged). Compare against the existing
40k @ 100 MHz = 6.3 m / p50 4.1 m point.

Run in the `venv` env. Heavy: ray tracing is bandwidth-independent but the CFR
eval grows with n_sub, so expect somewhat longer than the 100 MHz run.
"""
import os
import json
import time

import numpy as np

from sionna_rt_gen import RTSceneConfig, build_scene, generate_dataset, meta_dict

DATA_ROOT = "data"
N_UE = 40000
# (bandwidth Hz, n_sub, dir tag) -- SCS stays 97.66 kHz (= B/n_sub) as at 100 MHz.
SWEEP = [(200e6, 2048, "200mhz"),
         (400e6, 4096, "400mhz")]


def _fmt_hms(seconds):
    seconds = max(0, int(seconds))
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    return f"{h:d}h{m:02d}m{s:02d}s"


def _progress_line(done, total, elapsed, tag, width=30):
    frac = min(1.0, done / max(1, total))
    bar = "#" * int(width * frac) + "-" * (width - int(width * frac))
    rate = done / elapsed if elapsed > 0 else 0.0
    eta = (total - done) / rate if rate > 0 else float("inf")
    return (f"[{tag}] [{bar}] {frac*100:5.1f}% | {done:>6}/{total} UE | "
            f"{rate:4.1f} UE/s | elapsed {_fmt_hms(elapsed)} | "
            f"ETA {_fmt_hms(eta) if rate>0 else '...'}"), frac, rate, eta


def generate_one(bandwidth, n_sub, tag):
    cfg = RTSceneConfig(
        scene_name="munich", fc=3.5e9,
        bandwidth=bandwidth, n_sub=n_sub, n_taps=64,   # finer delay bins, same tap count
        n_tx_rows=8, n_tx_cols=8, n_rx=1,
        gnb_azimuth_deg=235.0, gnb_downtilt_deg=10.0, sector_span_deg=120.0,
        sector_r_min=30.0, sector_r_max=300.0,
        enable_scattering=True, scattering_coefficient=0.5,
        n_ue_total=N_UE, batch_size=25, max_depth=10,
        synthetic_array=True, diffuse_reflection=True, refraction=True,
        nlos_only=False, normalize_cfr=False, seed=40,
    )
    out_dir = os.path.join(DATA_ROOT, f"rt_{cfg.scene_name}_{cfg.n_tx}ant_{N_UE}ue_{tag}")
    os.makedirs(out_dir, exist_ok=True)
    progress_path = os.path.join(out_dir, "progress.json")
    print(f"\n########## {tag}: {bandwidth/1e6:.0f} MHz, n_sub={n_sub}, "
          f"delay res {3e8/bandwidth:.2f} m -> {out_dir} ##########", flush=True)

    t0 = time.time()
    n_kept = n_los = n_indoor = 0
    xy_all = []
    for shard_idx, (H, xy, los, indoor) in enumerate(generate_dataset(cfg)):
        if len(xy) == 0:
            continue
        np.savez_compressed(os.path.join(out_dir, f"shard_{shard_idx:03d}.npz"),
                            H=H, xy=xy, los=los, indoor=indoor)
        n_kept += len(xy); n_los += int(los.sum()); n_indoor += int(indoor.sum())
        xy_all.append(xy)
        elapsed = time.time() - t0
        line, frac, rate, eta = _progress_line(n_kept, cfg.n_ue_total, elapsed, tag)
        print("PROGRESS " + line, flush=True)
        with open(progress_path, "w") as pf:
            json.dump(dict(tag=tag, bandwidth=bandwidth, done=n_kept, total=cfg.n_ue_total,
                           shards=shard_idx + 1, frac=frac, rate_ue_per_s=rate,
                           elapsed_s=elapsed, eta_s=(None if rate <= 0 else eta),
                           done_flag=False, updated=time.strftime("%Y-%m-%d %H:%M:%S")),
                      pf, indent=2)

    print(f"\nDONE {tag}: kept {n_kept} UEs ({n_los} LOS / {n_kept-n_los} NLOS | "
          f"{n_indoor} indoor / {n_kept-n_indoor} outdoor) -> {out_dir}", flush=True)

    scene, _, _ = build_scene(cfg)
    meta = meta_dict(cfg, scene)
    meta["n_kept"] = n_kept; meta["n_los"] = n_los; meta["n_indoor"] = n_indoor
    xy_cat = np.concatenate(xy_all, axis=0)
    meta["xy_min"] = [float(xy_cat[:, 0].min()), float(xy_cat[:, 1].min())]
    meta["xy_max"] = [float(xy_cat[:, 0].max()), float(xy_cat[:, 1].max())]
    with open(os.path.join(out_dir, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    with open(progress_path, "w") as pf:
        json.dump(dict(tag=tag, done=n_kept, total=cfg.n_ue_total, frac=1.0,
                       elapsed_s=time.time() - t0, eta_s=0.0, done_flag=True,
                       updated=time.strftime("%Y-%m-%d %H:%M:%S")), pf, indent=2)
    print(f"meta.json written -> {out_dir}", flush=True)


if __name__ == "__main__":
    for bw, n_sub, tag in SWEEP:
        generate_one(bw, n_sub, tag)
    print("\n==== BANDWIDTH SWEEP COMPLETE (200 + 400 MHz) ====")
