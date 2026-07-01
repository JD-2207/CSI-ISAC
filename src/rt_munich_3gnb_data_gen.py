#%% Import Modules
"""Three-gNB RT dataset runner — cooperative-localization scaling study (1->2->3).

Same as rt_multignb_data_gen.py but uses `munich_3gnb_config`: gNB0/gNB1 are the
byte-identical 2-gNB placements (so a 1/2/3-anchor A/B reproduces the 1/2 numbers),
plus gNB2 BRACKETING the UE cloud (opposite perpendicular side -> triangle GDOP).
Run in the `venv` env (Sionna, GPU/OptiX).

Shard / data layout is identical to the 2-gNB set, just n_gnb=3:
  H complex64 (M,3,64,n_taps) | xy (M,2) | los bool (M,3) | indoor bool (M,).
batch_size/cfr_chunk are reduced in the config so the Dr.Jit CFR tensor stays
<= the validated 2-gNB peak (3 TX = 1.5x the tensor). ~20 min for 10k on the GPU.
"""
import os
import json
import time

import numpy as np

from sionna_rt_gen import (munich_3gnb_config, munich_3gnb_tri_config,
                           build_scene, generate_dataset, meta_dict)


def _fmt_hms(seconds):
    seconds = max(0, int(seconds))
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    return f"{h:d}h{m:02d}m{s:02d}s"


def _progress_line(done, total, elapsed, width=30):
    frac = min(1.0, done / max(1, total))
    filled = int(width * frac)
    bar = "#" * filled + "-" * (width - filled)
    rate = done / elapsed if elapsed > 0 else 0.0
    eta = (total - done) / rate if rate > 0 else float("inf")
    return (f"[{bar}] {frac*100:5.1f}% | {done:>6}/{total} UE | "
            f"{rate:4.1f} UE/s | elapsed {_fmt_hms(elapsed)} | "
            f"ETA {_fmt_hms(eta) if rate>0 else '...'}"), frac, rate, eta


def _los_any_count(los):
    los = np.asarray(los)
    return int((los if los.ndim == 1 else los.any(axis=1)).sum())


DATA_ROOT = "data"
N_UE = int(os.environ.get("N_UE", 10000))   # default 10k PoC; set N_UE=100000 for the full set
GNB_SEPARATION_M = 150.0   # both side anchors at +/-perp 150m (triangulation baseline)
SAVE_TOA = bool(int(os.environ.get("SAVE_TOA", 0)))  # also emit per-anchor absolute
#   first-path delay (M,n_gnb) for classical ToA/RTT/TDoA baselines -> "_toa" dir suffix.
#   Same seed/config as the plain run, so UEs/H/xy are identical; only an extra key is added.
GEOM = os.environ.get("GEOM", "collinear").lower()   # "collinear" (legacy mirror) or "tri"
#   "tri" -> munich_3gnb_tri_config: NON-collinear triangle anchors (good GDOP, makes classical
#   TDOA/RTT a fair baseline). "_tri" dir suffix; the collinear shard is left intact.

#%% [SIONNA ENV] Configure + generate

if GEOM == "tri":
    cfg = munich_3gnb_tri_config(n_ue_total=N_UE, seed=40)
else:
    cfg = munich_3gnb_config(separation_m=GNB_SEPARATION_M, n_ue_total=N_UE, seed=40)
cfg.save_toa = SAVE_TOA

out_dir = os.path.join(DATA_ROOT,
                       f"rt_{cfg.scene_name}_{cfg.n_tx}ant_{cfg.n_ue_total}ue_{cfg.n_gnb}gnb"
                       + ("_tri" if GEOM == "tri" else "")
                       + ("_toa" if SAVE_TOA else ""))
os.makedirs(out_dir, exist_ok=True)
print(f"multi-gNB gen: n_gnb={cfg.n_gnb} | batch={cfg.batch_size} cfr_chunk={cfg.cfr_chunk} | gNBs:")
for k, s in enumerate(cfg.gnb_specs):
    tgt = s.get("look_at") or f"az{s.get('azimuth_deg')}/dt{s.get('downtilt_deg')}"
    print(f"  gnb{k}: pos={tuple(round(c,1) for c in s['pos'])}  ->  {tgt}")

progress_path = os.path.join(out_dir, "progress.json")
t0 = time.time()
n_kept = n_los = n_indoor = 0
xy_all = []
for shard_idx, batch in enumerate(generate_dataset(cfg)):
    if cfg.save_toa:
        H, xy, los, indoor, toa = batch
    else:
        H, xy, los, indoor = batch
        toa = None
    if len(xy) == 0:
        continue
    shard_kw = dict(H=H, xy=xy, los=los, indoor=indoor)
    if toa is not None:
        shard_kw["toa"] = toa          # (M, n_gnb) absolute first-path delay [s]
    np.savez_compressed(os.path.join(out_dir, f"shard_{shard_idx:03d}.npz"), **shard_kw)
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
