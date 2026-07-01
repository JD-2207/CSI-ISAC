#%% Import Modules
"""RT dual-polarized (rank-2) UE dataset runner — Tier-4 rank>1 CSI.

Same pipeline as rt_localization_data_gen.py but with a CROSS-POLARIZED UE antenna
(`munich_dualpol_config`, rx_polarization="cross" -> 2 ports), so each saved channel is
(M, 2, 64, n_taps) = the rank-2 source for per-layer feedback / per-layer SGCS. Legacy rank-1
shards/shapes are untouched (this writes a NEW dir). Run in the `venv` env (Sionna RT, GPU).

  N_UE=300  python rt_dualpol_data_gen.py     # smoke (gate before the 10k)
  N_UE=10000 python rt_dualpol_data_gen.py     # full Tier-4 dataset
"""
import os
import json
import time

import numpy as np

from sionna_rt_gen import munich_dualpol_config, build_scene, generate_dataset, meta_dict


def _fmt_hms(seconds):
    seconds = max(0, int(seconds))
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    return f"{h:d}h{m:02d}m{s:02d}s"


#%% [SIONNA ENV] Configure + generate
N_UE = int(os.environ.get("N_UE", "300"))
cfg = munich_dualpol_config(n_ue=N_UE)

DATA_ROOT = "data"
out_dir = os.path.join(DATA_ROOT, f"rt_{cfg.scene_name}_{cfg.n_tx}ant_{cfg.n_ue_total}ue_dualpol")
os.makedirs(out_dir, exist_ok=True)
progress_path = os.path.join(out_dir, "progress.json")

print(f"dual-pol UE (rx_polarization={cfg.rx_polarization}) -> 2 ports | target {N_UE} UEs -> {out_dir}")
t0 = time.time()
n_kept = n_los = n_indoor = 0
xy_all = []
ch_shape = None
for shard_idx, (H, xy, los, indoor) in enumerate(generate_dataset(cfg)):
    if len(xy) == 0:
        continue
    if ch_shape is None:
        ch_shape = H.shape
        print(f"  [shape check] channel shard H{H.shape} (expect (M, 2, 64, {cfg.n_taps}))", flush=True)
    np.savez_compressed(os.path.join(out_dir, f"shard_{shard_idx:03d}.npz"),
                        H=H, xy=xy, los=los, indoor=indoor)
    n_kept += len(xy)
    n_los += int(los.sum())
    n_indoor += int(indoor.sum())
    xy_all.append(xy)
    elapsed = time.time() - t0
    rate = n_kept / elapsed if elapsed > 0 else 0.0
    eta = (cfg.n_ue_total - n_kept) / rate if rate > 0 else 0.0
    print(f"PROGRESS {n_kept}/{cfg.n_ue_total} UEs | {rate:4.1f} UE/s | "
          f"elapsed {_fmt_hms(elapsed)} | ETA {_fmt_hms(eta)}", flush=True)
    with open(progress_path, "w") as pf:
        json.dump(dict(done=n_kept, total=cfg.n_ue_total, shards=shard_idx + 1,
                       rate_ue_per_s=rate, elapsed_s=elapsed, eta_s=eta,
                       done_flag=False, updated=time.strftime("%Y-%m-%d %H:%M:%S")), pf, indent=2)

print(f"\nDONE: kept {n_kept} UEs ({n_los} LOS / {n_kept - n_los} NLOS | "
      f"{n_indoor} indoor / {n_kept - n_indoor} outdoor) -> {out_dir}")

#%% [SIONNA ENV] Save metadata sidecar
scene, _, _ = build_scene(cfg)
meta = meta_dict(cfg, scene)
meta["n_kept"] = n_kept
meta["n_los"] = n_los
meta["n_indoor"] = n_indoor
meta["channel_shape"] = list(ch_shape) if ch_shape else None
xy_all = np.concatenate(xy_all, axis=0)
meta["xy_min"] = [float(xy_all[:, 0].min()), float(xy_all[:, 1].min())]
meta["xy_max"] = [float(xy_all[:, 0].max()), float(xy_all[:, 1].max())]
with open(os.path.join(out_dir, "meta.json"), "w") as f:
    json.dump(meta, f, indent=2)
with open(progress_path, "w") as pf:
    json.dump(dict(done=n_kept, total=cfg.n_ue_total, done_flag=True,
                   updated=time.strftime("%Y-%m-%d %H:%M:%S")), pf, indent=2)
print(f"meta.json written (n_rx_ant={meta['n_rx_ant']}, channel_shape={meta['channel_shape']})")
