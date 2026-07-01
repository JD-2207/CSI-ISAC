#%% Import Modules
"""Toy street-canyon RT dataset runner (mirrors rt_localization_data_gen.py).

Generates a small `simple_street_canyon_with_cars` dataset of paired (CSI, [X,Y],
LOS, indoor) samples for clean ray-tracing visualization and simulator demos —
NOT a replacement for the 100k Munich set. Same shard/meta layout as the Munich
runner, so scene_maps.py / scene_render.py work on it unchanged. Run in `venv`.
"""
import os
import json
import time

import numpy as np

from sionna_rt_gen import (canyon_with_cars_config, build_scene,
                           generate_dataset, meta_dict)

DATA_ROOT = "data"

#%% [SIONNA ENV] Configure + generate
# Plain street canyon (no cars): cleanest, canonical LOS + wall/ground multipath for
# ray-tracing figures. Same geometry/preset as the with-cars variant (cars are
# performance-neutral, only add visual clutter). Swap scene_name back to add cars.
cfg = canyon_with_cars_config(scene_name="simple_street_canyon",
                              n_ue_total=2000, seed=40)

out_dir = os.path.join(DATA_ROOT, f"rt_{cfg.scene_name}_{cfg.n_tx}ant_{cfg.n_ue_total}ue")
os.makedirs(out_dir, exist_ok=True)

t0 = time.time()
n_kept = n_los = n_indoor = 0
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
    print(f"PROGRESS kept {n_kept}/{cfg.n_ue_total} | "
          f"elapsed {time.time() - t0:.0f}s", flush=True)

print(f"\nDONE: kept {n_kept} UEs ({n_los} LOS / {n_kept - n_los} NLOS | "
      f"{n_indoor} indoor / {n_kept - n_indoor} outdoor) -> {out_dir}")

#%% [SIONNA ENV] Save metadata sidecar
scene, _, _ = build_scene(cfg)
meta = meta_dict(cfg, scene)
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
