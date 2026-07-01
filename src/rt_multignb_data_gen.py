#%% Import Modules
"""Multi-gNB RT dataset runner — cooperative localization (geometric diversity).

Generates a Sionna-RT dataset where each UE has a channel to EVERY gNB, for the
roadmap multi-gNB localization experiment. Mirrors rt_localization_data_gen.py but
uses `munich_2gnb_config` (gNB0 = los15 primary, gNB1 = perpendicular triangulation
baseline aimed at the same UE region). Run in the `venv` env (Sionna, GPU/OptiX).

Shard / data layout (vs the single-gNB sets):
  H      complex64 (M, n_gnb, 64, n_taps)   per-gNB delay-domain CSI  (was (M,64,n_taps))
  xy     float32   (M, 2)                   UE [X,Y] in meters        (unchanged)
  los    bool      (M, n_gnb)               per-gNB LOS flag          (was (M,))
  indoor bool      (M,)                      UE roof-above flag        (unchanged)
  meta.json carries n_gnb + the gnbs list (positions / boresights).

NOTE — DOWNSTREAM (the BUILD phase, not this scaffold): `load_rt_shards` concatenates
the new H transparently, and `angular_dft_upa` already handles the extra batch axis
((M,n_gnb) batch dims). What still needs writing for TRAINING is a multi-anchor feed +
fusion model: build_multitask_feeds currently assumes (M,64,n_taps) and yields one
(2,64,64) tensor per UE. The fusion model must take n_gnb codewords/channels and
regress ONE position (a per-anchor encoder + a fusion head, masking unreached anchors
by per-anchor Frobenius norm). Sketch left as a TODO; gate on the scope decision.

WORKFLOW: this defaults to a 200-UE SMOKE (verify shapes, gNB placement, yield) — run
it once the GPU frees, eyeball the meta + an inspect_dataset pass, adjust gnb2 placement
if the side gNB is poorly sited, THEN bump N_UE to 100000 for the real set.
"""
import os
import json
import time

import numpy as np

from sionna_rt_gen import munich_2gnb_config, build_scene, generate_dataset, meta_dict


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


def _los_any_count(los):
    """UEs with LOS to >=1 gNB (los is (M,) single-gNB or (M,n_gnb) multi)."""
    los = np.asarray(los)
    return int((los if los.ndim == 1 else los.any(axis=1)).sum())


DATA_ROOT = "data"
N_UE = 10000        # 10k PoC (smoke-validated at 200, 150m baseline); bump to 100000 for full set
GNB_SEPARATION_M = 150.0   # gNB1 perpendicular offset (triangulation baseline); 86% reach, 80% dual-cover

#%% [SIONNA ENV] Configure + generate

cfg = munich_2gnb_config(separation_m=GNB_SEPARATION_M, n_ue_total=N_UE, seed=40)

out_dir = os.path.join(DATA_ROOT,
                       f"rt_{cfg.scene_name}_{cfg.n_tx}ant_{cfg.n_ue_total}ue_{cfg.n_gnb}gnb")
os.makedirs(out_dir, exist_ok=True)
print(f"multi-gNB gen: n_gnb={cfg.n_gnb} | gNBs:")
for k, s in enumerate(cfg.gnb_specs):
    tgt = s.get("look_at") or f"az{s.get('azimuth_deg')}/dt{s.get('downtilt_deg')}"
    print(f"  gnb{k}: pos={tuple(round(c,1) for c in s['pos'])}  ->  {tgt}")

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
    n_los += _los_any_count(los)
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

print(f"\nDONE: kept {n_kept} UEs ({n_los} LOS-to-any / {n_kept - n_los} NLOS-all | "
      f"{n_indoor} indoor / {n_kept - n_indoor} outdoor) -> {out_dir}")
with open(progress_path, "w") as pf:
    json.dump(dict(done=n_kept, total=cfg.n_ue_total, shards=len(xy_all),
                   frac=1.0, elapsed_s=time.time() - t0, eta_s=0.0,
                   done_flag=True, updated=time.strftime("%Y-%m-%d %H:%M:%S")),
              pf, indent=2)

#%% [SIONNA ENV] Save metadata sidecar
scene, _, _ = build_scene(cfg)
meta = meta_dict(cfg, scene)
meta["n_kept"] = n_kept
meta["n_los_any"] = n_los
meta["n_indoor"] = n_indoor
xy_all = np.concatenate(xy_all, axis=0)
meta["xy_min"] = [float(xy_all[:, 0].min()), float(xy_all[:, 1].min())]
meta["xy_max"] = [float(xy_all[:, 0].max()), float(xy_all[:, 1].max())]
with open(os.path.join(out_dir, "meta.json"), "w") as f:
    json.dump(meta, f, indent=2)
print("meta.json written:")
print(json.dumps(meta, indent=2))
