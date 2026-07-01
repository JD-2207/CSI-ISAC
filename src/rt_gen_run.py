"""Parametrized RT dataset generator (CLI variant of rt_localization_data_gen.py).

Identical pipeline + outputs (sharded .npz + meta.json + progress.json), but the
boresight azimuth, size, sampling radius and output suffix are CLI args, so we can
build comparison datasets without editing the canonical runner. Used to make the
LOS-richer set by re-pointing the gNB (see exp/diag_los_coverage.py: az~145 -> ~15%
LOS vs az=235 -> ~0.5%).

Run in the venv from src/:
  python rt_gen_run.py --n_ue 10000 --azimuth 145 --suffix los15
"""
import os
import json
import time
import argparse

import numpy as np

from sionna_rt_gen import RTSceneConfig, build_scene, generate_dataset, meta_dict


def _fmt_hms(seconds):
    seconds = max(0, int(seconds))
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    return f"{h:d}h{m:02d}m{s:02d}s"


def _progress_line(done, total, elapsed, width=30):
    frac = min(1.0, done / max(1, total))
    bar = "#" * int(width * frac) + "-" * (width - int(width * frac))
    rate = done / elapsed if elapsed > 0 else 0.0
    eta = (total - done) / rate if rate > 0 else float("inf")
    return (f"[{bar}] {frac*100:5.1f}% | {done:>6}/{total} UE | {rate:4.1f} UE/s | "
            f"elapsed {_fmt_hms(elapsed)} | ETA {_fmt_hms(eta) if rate>0 else '...'}"), frac, rate, eta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", default="munich")
    ap.add_argument("--n_ue", type=int, default=10000)
    ap.add_argument("--gnb_x", type=float, default=8.5, help="gNB x (default = Munich macro site)")
    ap.add_argument("--gnb_y", type=float, default=21.0)
    ap.add_argument("--gnb_z", type=float, default=27.0)
    ap.add_argument("--azimuth", type=float, default=235.0, help="gNB boresight azimuth (deg)")
    ap.add_argument("--downtilt", type=float, default=10.0)
    ap.add_argument("--span", type=float, default=120.0)
    ap.add_argument("--r_min", type=float, default=30.0)
    ap.add_argument("--r_max", type=float, default=300.0)
    ap.add_argument("--batch", type=int, default=25)
    ap.add_argument("--cfr_chunk", type=int, default=64,
                    help="subcarriers per cfr() call; lower bounds the Dr.Jit 2^32 tensor "
                         "(dense scenes at depth 10 explode path count -> overflow)")
    ap.add_argument("--max_depth", type=int, default=10)
    ap.add_argument("--seed", type=int, default=40)
    ap.add_argument("--suffix", default="", help="output dir suffix, e.g. 'los15'")
    ap.add_argument("--no_preview", action="store_true")
    ap.add_argument("--didactic", action="store_true")
    args = ap.parse_args()

    cfg = RTSceneConfig(
        scene_name=args.scene, fc=3.5e9, bandwidth=100e6, n_sub=1024, n_taps=64,
        n_tx_rows=8, n_tx_cols=8, n_rx=1,
        gnb_pos=(args.gnb_x, args.gnb_y, args.gnb_z),
        gnb_azimuth_deg=args.azimuth, gnb_downtilt_deg=args.downtilt,
        sector_span_deg=args.span, sector_r_min=args.r_min, sector_r_max=args.r_max,
        enable_scattering=True, scattering_coefficient=0.5,
        n_ue_total=args.n_ue, batch_size=args.batch, cfr_chunk=args.cfr_chunk,
        max_depth=args.max_depth,
        synthetic_array=True, diffuse_reflection=True, refraction=True,
        nlos_only=False, normalize_cfr=False, seed=args.seed, didactic=args.didactic,
    )

    name = f"rt_{cfg.scene_name}_{cfg.n_tx}ant_{cfg.n_ue_total}ue"
    if args.suffix:
        name += f"_{args.suffix}"
    out_dir = os.path.join("data", name)
    os.makedirs(out_dir, exist_ok=True)
    print(f"generating {cfg.n_ue_total} UEs -> {out_dir}  "
          f"(boresight az={cfg.gnb_azimuth_deg} deg, span={cfg.sector_span_deg}, "
          f"r=[{cfg.sector_r_min},{cfg.sector_r_max}])", flush=True)

    if not args.no_preview:
        try:
            from scene_render import preview_scene
            print("scene preview ...", flush=True)
            preview_scene(cfg, os.path.join(out_dir, "figures"), n_ue=200, show_candidates=True)
        except Exception as e:
            print(f"  !! scene preview failed (continuing): {e}")

    progress_path = os.path.join(out_dir, "progress.json")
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

        elapsed = time.time() - t0
        line, frac, rate, eta = _progress_line(n_kept, cfg.n_ue_total, elapsed)
        print("PROGRESS " + line, flush=True)
        with open(progress_path, "w") as pf:
            json.dump(dict(done=n_kept, total=cfg.n_ue_total, shards=shard_idx + 1,
                           frac=frac, rate_ue_per_s=rate, elapsed_s=elapsed,
                           eta_s=(None if rate <= 0 else eta), done_flag=False,
                           los=n_los, indoor=n_indoor,
                           updated=time.strftime("%Y-%m-%d %H:%M:%S")), pf, indent=2)

    print(f"\nDONE: kept {n_kept} UEs ({n_los} LOS {100*n_los/max(1,n_kept):.1f}% / "
          f"{n_kept - n_los} NLOS | {n_indoor} indoor / {n_kept - n_indoor} outdoor) -> {out_dir}")
    with open(progress_path, "w") as pf:
        json.dump(dict(done=n_kept, total=cfg.n_ue_total, shards=len(xy_all),
                       frac=1.0, elapsed_s=time.time() - t0, eta_s=0.0, los=n_los,
                       indoor=n_indoor, done_flag=True,
                       updated=time.strftime("%Y-%m-%d %H:%M:%S")), pf, indent=2)

    scene, _, _ = build_scene(cfg)
    meta = meta_dict(cfg, scene)
    meta["n_kept"], meta["n_los"], meta["n_indoor"] = n_kept, n_los, n_indoor
    xy_all = np.concatenate(xy_all, axis=0)
    meta["xy_min"] = [float(xy_all[:, 0].min()), float(xy_all[:, 1].min())]
    meta["xy_max"] = [float(xy_all[:, 0].max()), float(xy_all[:, 1].max())]
    with open(os.path.join(out_dir, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print(f"meta.json written ({n_los} LOS / {n_kept} kept = "
          f"{100*n_los/max(1,n_kept):.1f}% LOS)")


if __name__ == "__main__":
    main()
