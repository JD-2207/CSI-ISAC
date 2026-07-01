"""2D bird's-eye scene/result maps (no Sionna render needed -- stored data + ckpt).

Figures:
  1. deployment_map   -- all UEs over the scene, colored indoor/outdoor, LOS marked,
                         gNB + illuminated 120deg sector wedge (r 30-300 m).
  2. los_map          -- UEs colored LOS vs NLOS (shows ~99.5% NLOS).
  3. loc_error_map    -- TEST UEs colored by localization error (m) from a checkpoint.
  4. error_quiver     -- true->predicted arrows (subsampled): error magnitude + bias.
  5. rho_map          -- TEST UEs colored by per-UE beamforming gain rho.

Usage: python scene_maps.py --data_dir data/rt_munich_64ant_100000ue \
           --ckpt checkpoint/joint_best_100k.pt
"""
import os
import argparse

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Wedge, Rectangle
from torch.utils.data import DataLoader

from data_feed import load_rt_shards, build_multitask_feeds, denorm_xy
from multitask_train import add_awgn
from beamforming_eval import load_model, to_antenna_freq, cosine_sim_persc


def _gnb_and_sector(meta):
    gnb = np.asarray(meta["gnb_pos"])[:2]
    az, span = meta["gnb_azimuth_deg"], meta["sector_span_deg"]
    return gnb, az, span, meta["sector_r_min"], meta["sector_r_max"]


def _add_gnb_sector(ax, meta):
    gnb, az, span, rmin, rmax = _gnb_and_sector(meta)
    if meta.get("sampling") == "corridor":
        cx, cy = meta["corridor_x"], meta["corridor_y"]
        ax.add_patch(Rectangle((cx[0], cy[0]), cx[1] - cx[0], cy[1] - cy[0],
                               facecolor="gold", alpha=0.12, edgecolor="goldenrod", lw=0.8))
    else:
        ax.add_patch(Wedge(gnb, rmax, az - span / 2, az + span / 2, width=rmax - rmin,
                           facecolor="gold", alpha=0.12, edgecolor="goldenrod", lw=0.8))
    ax.plot(*gnb, marker="^", ms=13, mfc="red", mec="k", mew=1.2, zorder=5, label="gNB")


def _finish(ax, meta, title):
    ax.set_xlabel("x (m)"); ax.set_ylabel("y (m)"); ax.set_title(title)
    ax.set_aspect("equal"); ax.legend(loc="upper right", fontsize=8)
    ax.grid(True, alpha=0.25)


def deployment_map(xy, los, indoor, meta, out):
    fig, ax = plt.subplots(figsize=(7.5, 6))
    _add_gnb_sector(ax, meta)
    out_ue, in_ue = ~indoor, indoor
    ax.scatter(xy[out_ue, 0], xy[out_ue, 1], s=4, c="#2c7fb8", alpha=0.5, label=f"outdoor ({out_ue.sum()})")
    ax.scatter(xy[in_ue, 0], xy[in_ue, 1], s=4, c="#d95f0e", alpha=0.5, label=f"indoor ({in_ue.sum()})")
    if los.sum():
        ax.scatter(xy[los, 0], xy[los, 1], s=18, facecolors="none", edgecolors="lime",
                   lw=0.8, label=f"LOS ({int(los.sum())})")
    _finish(ax, meta, f"UE deployment ({len(xy)} UEs) — {meta.get('scene','?')}, "
                      f"gNB {meta['gnb_pos'][2]:.0f} m")
    fig.tight_layout(); fig.savefig(out, dpi=160); plt.close(fig)
    print(f"  -> {out}")


def los_map(xy, los, meta, out):
    fig, ax = plt.subplots(figsize=(7.5, 6))
    _add_gnb_sector(ax, meta)
    ax.scatter(xy[~los, 0], xy[~los, 1], s=4, c="#3182bd", alpha=0.5, label=f"NLOS ({int((~los).sum())})")
    ax.scatter(xy[los, 0], xy[los, 1], s=10, c="crimson", alpha=0.8, label=f"LOS ({int(los.sum())})")
    _finish(ax, meta, "LOS / NLOS distribution")
    fig.tight_layout(); fig.savefig(out, dpi=160); plt.close(fig)
    print(f"  -> {out}")


@torch.no_grad()
def _predict(net, feed, device, use_mag, snr_db=10.0, want_rho=False,
             angular_dft=True, n_rows=8, n_cols=8):
    """Return true_xy(m), pred_xy(m), err(m)[, rho] for the feed in order."""
    loader = DataLoader(feed, batch_size=256)
    preds, rhos = [], []
    for batch in loader:
        ch = batch[0].to(device)
        mag = batch[2].to(device) if use_mag else None
        noisy = add_awgn(ch, snr_db)
        out = net(noisy, mag)
        preds.append(out["xy"].cpu().numpy())
        if want_rho:
            a = ch.cpu().numpy(); r = out["csi"].cpu().numpy()
            ht = to_antenna_freq(a[:, 0] + 1j * a[:, 1], angular_dft, n_rows, n_cols)
            hh = to_antenna_freq(r[:, 0] + 1j * r[:, 1], angular_dft, n_rows, n_cols)
            rhos.append(cosine_sim_persc(ht, hh))
    pred = np.concatenate(preds)
    idx = feed.indices
    true_m = denorm_xy(feed.xy[idx], feed.xy_min, feed.xy_max, feed.pos_norm)
    pred_m = denorm_xy(pred, feed.xy_min, feed.xy_max, feed.pos_norm)
    err = np.linalg.norm(pred_m - true_m, axis=1)
    rho = np.concatenate(rhos) if want_rho else None
    return true_m, pred_m, err, rho


def loc_error_map(true_m, err, meta, out, vmax=20.0):
    fig, ax = plt.subplots(figsize=(8, 6))
    _add_gnb_sector(ax, meta)
    sc = ax.scatter(true_m[:, 0], true_m[:, 1], s=7, c=np.clip(err, 0, vmax),
                    cmap="viridis", alpha=0.8)
    cb = fig.colorbar(sc, ax=ax); cb.set_label("localization error (m)")
    _finish(ax, meta, f"Localization error map (test, p50 {np.median(err):.1f} m / "
                      f"p90 {np.percentile(err,90):.1f} m)")
    fig.tight_layout(); fig.savefig(out, dpi=160); plt.close(fig)
    print(f"  -> {out}")


def error_quiver(true_m, pred_m, meta, out, n=400, seed=0):
    rng = np.random.default_rng(seed)
    sel = rng.choice(len(true_m), size=min(n, len(true_m)), replace=False)
    fig, ax = plt.subplots(figsize=(8, 6))
    _add_gnb_sector(ax, meta)
    d = pred_m[sel] - true_m[sel]
    ax.quiver(true_m[sel, 0], true_m[sel, 1], d[:, 0], d[:, 1], angles="xy",
              scale_units="xy", scale=1, width=0.003, color="#cb181d", alpha=0.7)
    ax.scatter(true_m[sel, 0], true_m[sel, 1], s=3, c="k", alpha=0.4)
    _finish(ax, meta, f"True→predicted error vectors ({len(sel)} UEs)")
    fig.tight_layout(); fig.savefig(out, dpi=160); plt.close(fig)
    print(f"  -> {out}")


def rho_map(true_m, rho, meta, out):
    fig, ax = plt.subplots(figsize=(8, 6))
    _add_gnb_sector(ax, meta)
    sc = ax.scatter(true_m[:, 0], true_m[:, 1], s=7, c=np.clip(rho, 0, 1),
                    cmap="plasma", alpha=0.8, vmin=0.4, vmax=1.0)
    cb = fig.colorbar(sc, ax=ax); cb.set_label(r"beamforming gain $\rho$")
    _finish(ax, meta, f"Per-UE beamforming gain (test, mean ρ {np.mean(rho):.3f})")
    fig.tight_layout(); fig.savefig(out, dpi=160); plt.close(fig)
    print(f"  -> {out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="data/rt_munich_64ant_100000ue")
    ap.add_argument("--ckpt", default="checkpoint/joint_best_100k.pt")
    ap.add_argument("--out_dir", default="results/figures")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    H, xy, los, indoor, meta = load_rt_shards(args.data_dir)
    print(f"loaded {len(xy)} UEs")
    print("static maps (all UEs):")
    deployment_map(xy, los, indoor, meta, f"{args.out_dir}/deployment_map.png")
    los_map(xy, los, meta, f"{args.out_dir}/los_map.png")

    if args.ckpt and os.path.exists(args.ckpt):
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        net, cfg = load_model(args.ckpt, device)
        use_mag = cfg.get("use_magnitude", True)
        adft = cfg.get("angular_dft", True)
        _, _, te = build_multitask_feeds(args.data_dir, angular_dft=adft,
                                         use_magnitude=use_mag, seed=args.seed)
        n_rows, n_cols = int(meta["n_tx_rows"]), int(meta["n_tx_cols"])
        print(f"result maps (test set, ckpt={args.ckpt}):")
        true_m, pred_m, err, rho = _predict(net, te, device, use_mag, want_rho=True,
                                            angular_dft=adft, n_rows=n_rows, n_cols=n_cols)
        loc_error_map(true_m, err, meta, f"{args.out_dir}/loc_error_map.png")
        error_quiver(true_m, pred_m, meta, f"{args.out_dir}/error_quiver.png")
        rho_map(true_m, rho, meta, f"{args.out_dir}/rho_map.png")
    print(f"done -> {args.out_dir}/")


if __name__ == "__main__":
    main()
