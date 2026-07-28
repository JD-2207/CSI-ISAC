#%% Import Modules
"""RT localization dataset runner (mirrors thtt_data_gen.py, cell-style #%%).

Generates a Sionna-RT dataset of paired (CSI, [X, Y], LOS) samples, saved as
sharded compressed .npz + a meta.json sidecar. Run in the `venv` env (Sionna).
"""
import os
import json
import time

import numpy as np

from sionna_rt_gen import RTSceneConfig, build_scene, generate_dataset, meta_dict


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

# Output location: data/<scene>_<n_tx>x..._<n_ue>/
DATA_ROOT = "data"

#%% [SIONNA ENV] Configure + generate

cfg = RTSceneConfig(
    scene_name="munich",
    fc=3.5e9,
    bandwidth=100e6,        # FLnet-aligned wideband
    n_sub=1024,             # contiguous subcarriers
    n_taps=64,              # delay-domain truncation (~93% energy @100MHz urban)
    n_tx_rows=8,
    n_tx_cols=8,
    n_rx=1,
    gnb_azimuth_deg=235.0,  # sector boresight toward scene interior
    gnb_downtilt_deg=10.0,
    sector_span_deg=120.0,
    sector_r_min=30.0,
    sector_r_max=300.0,
    enable_scattering=True,
    scattering_coefficient=0.5,
    n_ue_total=100000,
    batch_size=25,          # keeps 1024-sc x scattering CFR under Dr.Jit 2^32 limit
    max_depth=10,
    synthetic_array=True,
    diffuse_reflection=True,
    refraction=True,
    nlos_only=False,
    normalize_cfr=False,   # keep path-loss magnitude (localization cue)
    seed=40,
    didactic=True,         # print one fully worked UE example at the start of the run
)

out_dir = os.path.join(DATA_ROOT, f"rt_{cfg.scene_name}_{cfg.n_tx}ant_{cfg.n_ue_total}ue")
os.makedirs(out_dir, exist_ok=True)

# Record the live didactic dump to ONE file next to the dataset. After generation
# we append offline LOS/NLOS views (see end of script) to the SAME file, so each
# dataset gets a single self-contained didactic.txt.
import didactic
didactic.set_logfile(os.path.join(out_dir, "didactic.txt"))

#%% [SIONNA ENV] Scene preview — general view of the loaded scene (before generation)
# Lightweight aerial + top-down renders of the scene, gNB, and a sample of candidate UE
# positions, so the deployment can be eyeballed before the long ray-tracing run.
MAKE_PREVIEW = True
if MAKE_PREVIEW:
    fig_dir = os.path.join(out_dir, "figures")
    try:
        from scene_render import preview_scene
        print("scene preview ...", flush=True)
        preview_scene(cfg, fig_dir, n_ue=200, show_candidates=True)
    except Exception as e:
        import traceback
        print(f"  !! scene preview failed (continuing to generation): {e}")
        traceback.print_exc()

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
    # Status sidecar so ETA is checkable any time (even from another process).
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

#%% [SIONNA ENV] Save metadata sidecar
# Rebuild a scene just to read bounds for the meta (cheap relative to ray tracing).
scene, _, _ = build_scene(cfg)
meta = meta_dict(cfg, scene)
meta["n_kept"] = n_kept
meta["n_los"] = n_los
meta["n_indoor"] = n_indoor
# Actual kept-position extent -> used for min-max position normalization in training.
xy_all = np.concatenate(xy_all, axis=0)
meta["xy_min"] = [float(xy_all[:, 0].min()), float(xy_all[:, 1].min())]
meta["xy_max"] = [float(xy_all[:, 0].max()), float(xy_all[:, 1].max())]
with open(os.path.join(out_dir, "meta.json"), "w") as f:
    json.dump(meta, f, indent=2)
print("meta.json written:")
print(json.dumps(meta, indent=2))

#%% Append offline LOS/NLOS didactic views to the SAME didactic.txt (one file per
# dataset). The live dump (during generation) only caught the first valid UE — usually
# NLOS in Munich — so we add a stored-shard LOS example (and an NLOS one) for a complete,
# self-contained record. Reuses inspect_dataset's finders; guarded so a finished run is
# never lost to a formatting hiccup.
try:
    from inspect_dataset import didactic_view, find_ue, load_shard
    rng_dv = np.random.default_rng(0)
    for kind in ("los", "nlos"):
        m = find_ue(out_dir, kind, rng_dv)
        if m is None:
            didactic.emit(f"\n>>> OFFLINE {kind.upper()} example: none in dataset <<<")
            continue
        si, li = m
        Hs, xys, loss, indoors, _ = load_shard(out_dir, si)
        didactic.emit(f"\n>>> OFFLINE {kind.upper()} example (stored shard {si}, UE {li}) <<<")
        didactic_view(meta, Hs, xys, loss, indoors, li)   # emit -> same didactic.txt
    print(f"didactic.txt written -> {os.path.join(out_dir, 'didactic.txt')}")
except Exception as e:
    print(f"  (offline didactic consolidation skipped: {e})")
