#%% Import Modules
"""DeepMIMO localization dataset runner (mirrors rt_localization_data_gen.py).

Generates a DeepMIMO dataset of paired (CSI, [X, Y], LOS) samples, saved as the
same sharded compressed .npz + meta.json sidecar the Sionna pipeline produces, so
training/eval runs unchanged. CPU-only (no Sionna import); run in the `venv` env.

    python deepmimo_localization_data_gen.py
"""
import os
import sys
import json
import time

import numpy as np

from deepmimo_data_gen import DeepMIMOConfig, generate_dataset, meta_dict, load_scenario


def _fmt_hms(seconds):
    seconds = max(0, int(seconds))
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    return f"{h:d}h{m:02d}m{s:02d}s"


def _progress_line(done, total, elapsed, width=30):
    frac = min(1.0, done / max(1, total))
    filled = int(width * frac)
    bar = "#" * filled + "-" * (width - filled)
    rate = done / elapsed if elapsed > 0 else 0.0          # UE/s
    eta = (total - done) / rate if rate > 0 else float("inf")
    return (f"[{bar}] {frac*100:5.1f}% | {done:>6}/{total} UE | "
            f"{rate:4.1f} UE/s | elapsed {_fmt_hms(elapsed)} | "
            f"ETA {_fmt_hms(eta) if rate>0 else '...'}"), frac, rate, eta


DATA_ROOT = "data"

#%% Configure + generate
# Optional CLI override: `python deepmimo_localization_data_gen.py <scenario> [n_ue]`
_scenario = sys.argv[1] if len(sys.argv) > 1 else "asu_campus_3p5"
_n_ue = int(sys.argv[2]) if len(sys.argv) > 2 else 10000
cfg = DeepMIMOConfig(
    scenario=_scenario,
    fc=3.5e9,
    bandwidth=100e6,
    n_sub=1024,
    n_taps=64,
    n_tx_rows=8,
    n_tx_cols=8,
    n_rx=1,
    rx_polarization="V",
    n_ue_total=_n_ue,
    batch_size=500,
    uniform_steps=[1, 1],
    seed=40,
    didactic=True,
)

out_dir = os.path.join(DATA_ROOT, f"dm_{cfg.scenario}_{cfg.n_tx}ant_{cfg.n_ue_total}ue")
os.makedirs(out_dir, exist_ok=True)

progress_path = os.path.join(out_dir, "progress.json")
t0 = time.time()
n_kept = 0
n_los = 0
n_indoor = 0
xy_all = []
for shard_idx, (H, xy, los, indoor) in enumerate(generate_dataset(cfg)):
    if len(xy) == 0:
        continue
    np.savez_compressed(os.path.join(out_dir, f"shard_{shard_idx:03d}.npz"),
                        H=H, xy=xy, los=los, indoor=indoor)
    n_kept += len(xy)
    n_los += int(los.sum())
    n_indoor += int(indoor.sum())
    xy_all.append(xy)

    elapsed = time.time() - t0
    line, frac, rate, eta = _progress_line(n_kept, cfg.n_ue_total, elapsed)
    print("PROGRESS " + line, flush=True)
    with open(progress_path, "w") as pf:
        json.dump(dict(done=n_kept, total=cfg.n_ue_total, shards=shard_idx + 1,
                       frac=frac, rate_ue_per_s=rate, elapsed_s=elapsed,
                       eta_s=(None if rate <= 0 else eta), done_flag=False,
                       updated=time.strftime("%Y-%m-%d %H:%M:%S")), pf, indent=2)

print(f"\nDONE: kept {n_kept} UEs ({n_los} LOS / {n_kept - n_los} NLOS | "
      f"{n_indoor} indoor / {n_kept - n_indoor} outdoor) -> {out_dir}")
with open(progress_path, "w") as pf:
    json.dump(dict(done=n_kept, total=cfg.n_ue_total, shards=len(xy_all),
                   frac=1.0, elapsed_s=time.time() - t0, eta_s=0.0,
                   done_flag=True, updated=time.strftime("%Y-%m-%d %H:%M:%S")),
              pf, indent=2)

#%% Save metadata sidecar
# Reload the (cheap, cached) scenario just to read tx position for the meta.
meta = meta_dict(cfg, load_scenario(cfg))
meta["n_kept"] = n_kept
meta["n_los"] = n_los
meta["n_indoor"] = n_indoor
xy_all = np.concatenate(xy_all, axis=0)
meta["xy_min"] = [float(xy_all[:, 0].min()), float(xy_all[:, 1].min())]
meta["xy_max"] = [float(xy_all[:, 0].max()), float(xy_all[:, 1].max())]
with open(os.path.join(out_dir, "meta.json"), "w") as f:
    json.dump(meta, f, indent=2)
print("meta.json written:")
print(json.dumps(meta, indent=2))
