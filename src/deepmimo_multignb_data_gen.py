#%% Import Modules
"""DeepMIMO MULTI-gNB localization dataset runner (cross-simulator analogue of the
Munich rt_munich_*_3gnb datasets). Emits H (M, G, 64, 64) + per-anchor los (M, G)
+ shared xy, so exp/exp_multignb.py runs the identical 1/2/3-gNB cooperative-loc
A/B on DeepMIMO. CPU-only (no Sionna). Run in the `venv` env:

    python deepmimo_multignb_data_gen.py [scenario] [n_ue]
    # default: city_0_newyork_3p5 (3 BS), 10000 UE
"""
import os
import sys
import json
import time

import numpy as np

from deepmimo_data_gen import (DeepMIMOConfig, generate_multignb_dataset,
                               meta_dict_multignb, load_macro)


def _fmt_hms(seconds):
    seconds = max(0, int(seconds))
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    return f"{h:d}h{m:02d}m{s:02d}s"


DATA_ROOT = "data"

#%% Configure + generate
_scenario = sys.argv[1] if len(sys.argv) > 1 else "city_0_newyork_3p5"
_n_ue = int(sys.argv[2]) if len(sys.argv) > 2 else 10000
cfg = DeepMIMOConfig(
    scenario=_scenario,
    fc=3.5e9, bandwidth=100e6, n_sub=1024, n_taps=64,
    n_tx_rows=8, n_tx_cols=8, n_rx=1, rx_polarization="V",
    n_ue_total=_n_ue, batch_size=500, uniform_steps=[1, 1], seed=40,
    didactic=True,
)

bs_list, _ = load_macro(cfg)            # peek BS count for the output-dir name
G = len(bs_list)
out_dir = os.path.join(DATA_ROOT, f"dm_{cfg.scenario}_{cfg.n_tx}ant_{cfg.n_ue_total}ue_{G}gnb")
os.makedirs(out_dir, exist_ok=True)
del bs_list

progress_path = os.path.join(out_dir, "progress.json")
t0 = time.time()
n_kept = 0
n_los = np.zeros(G, dtype=int)
xy_all = []
for shard_idx, (H, xy, los, indoor, toa) in enumerate(generate_multignb_dataset(cfg)):
    if len(xy) == 0:
        continue
    np.savez_compressed(os.path.join(out_dir, f"shard_{shard_idx:03d}.npz"),
                        H=H, xy=xy, los=los, indoor=indoor, toa=toa)
    n_kept += len(xy)
    n_los += los.sum(axis=0)
    xy_all.append(xy)
    elapsed = time.time() - t0
    rate = n_kept / elapsed if elapsed > 0 else 0.0
    eta = (cfg.n_ue_total - n_kept) / rate if rate > 0 else float("inf")
    print(f"PROGRESS {n_kept:>6}/{cfg.n_ue_total} UE | {rate:4.1f} UE/s | "
          f"elapsed {_fmt_hms(elapsed)} | ETA {_fmt_hms(eta) if rate>0 else '...'}",
          flush=True)
    with open(progress_path, "w") as pf:
        json.dump(dict(done=n_kept, total=cfg.n_ue_total, shards=shard_idx + 1,
                       rate_ue_per_s=rate, elapsed_s=elapsed, done_flag=False,
                       updated=time.strftime("%Y-%m-%d %H:%M:%S")), pf, indent=2)

print(f"\nDONE: kept {n_kept} UEs | per-anchor LOS "
      f"{', '.join(f'gNB{g}={n_los[g]}' for g in range(G))} -> {out_dir}")
with open(progress_path, "w") as pf:
    json.dump(dict(done=n_kept, total=cfg.n_ue_total, shards=len(xy_all),
                   elapsed_s=time.time() - t0, done_flag=True,
                   updated=time.strftime("%Y-%m-%d %H:%M:%S")), pf, indent=2)

#%% Save metadata sidecar
bs_list, _ = load_macro(cfg)
meta = meta_dict_multignb(cfg, bs_list)
meta["n_kept"] = n_kept
meta["n_los"] = [int(x) for x in n_los]
meta["n_indoor"] = 0
xy_all = np.concatenate(xy_all, axis=0)
meta["xy_min"] = [float(xy_all[:, 0].min()), float(xy_all[:, 1].min())]
meta["xy_max"] = [float(xy_all[:, 0].max()), float(xy_all[:, 1].max())]
with open(os.path.join(out_dir, "meta.json"), "w") as f:
    json.dump(meta, f, indent=2)
print("meta.json written:")
print(json.dumps(meta, indent=2))
