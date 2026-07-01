"""Tier-0 temporal-lever proof: spatial autocorrelation of the localization error field.

Question this answers (cheaply, on STATIC data — no trajectory generation):
does temporal information (tracking / filtering a moving UE's estimates) have ANY
room to help localization? That reduces to one measurable property of the error
field e_i = pred_i - true_i: are nearby UEs' errors spatially UNCORRELATED (white
jitter -> a motion filter averages them ~1/sqrt(N), temporal helps) or CORRELATED
(a smooth bias field -> filtering passes it straight through, temporal can't help)?

We measure the empirical VARIOGRAM of the (vector) error field:
    gamma(d) = 0.5 * E[ ||e_i - e_j||^2  |  ||p_i - p_j|| ~ d ]
  * nugget = gamma(d->0)   = spatially-UNCORRELATED error variance  (REMOVABLE by averaging)
  * sill   = gamma(d->inf) = total error variance about its mean     (= Var)
  * range  = separation where gamma rises from nugget to ~sill       (bias correlation length)
The nugget/sill ratio is the CEILING on what any temporal smoother can buy:
    best-case RMSE  =  sqrt( ||mean_offset||^2 + (sill - nugget) )   (kept = mean + correlated)
vs raw RMSE = sqrt(||mean_offset||^2 + sill). A short range + high nugget/sill => temporal
is worth building (Tier 1 Kalman/RTS over the #5 sigma-head); a long range + low nugget/sill
=> the ~20 m geo floor is a bias field temporal won't move, and Phase-3 tracking is moot.

Replays the EXACT geographic-split held-out test set (the honest-floor regime), so the
error structure is genuine generalization error, not interpolation.

Run in the venv from src/:
  mamba run -n venv python exp/diag_error_autocorr.py \
      --ckpt results/geo_split/100k/geo_geographic.pt \
      --data_dir data/rt_munich_64ant_100000ue_los15
"""
import os
import sys
import json
import argparse

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # src/ on path
from data_feed import build_multitask_feeds, denorm_xy
from multitask_ae import MultiTaskAE
from multitask_train import add_awgn


def collect_errors(ckpt, data_dir, seed, snr_val, batch_size, block_m, margin_m, device):
    """Replay the geographic-split test set, return true xy (m), error vectors (m), LOS flag."""
    ck = torch.load(ckpt, map_location=device)
    cfg = ck["cfg"]
    _, _, te = build_multitask_feeds(
        data_dir, angular_dft=cfg["angular_dft"], use_magnitude=cfg["use_magnitude"],
        seed=seed, return_flags=True, split_mode="geographic",
        split_block_m=block_m, split_margin_m=margin_m)

    net = MultiTaskAE(cfg["encoded_dim"], cfg["Nc"], cfg["Nt"], backbone=cfg["backbone"],
                      use_magnitude=cfg["use_magnitude"], loc_source=cfg["loc_source"],
                      code_bits=cfg.get("code_bits"),
                      loc_fourier_features=cfg.get("loc_fourier_features", 0),
                      loc_fourier_scale=cfg.get("loc_fourier_scale", 10.0)).to(device)
    net.load_state_dict(ck["model"])
    net.eval()

    P, E, LOS = [], [], []
    loader = DataLoader(te, batch_size=batch_size)
    with torch.no_grad():
        for batch in loader:
            ch, xy = batch[0].to(device), batch[1].to(device)
            mag = batch[2].to(device) if cfg["use_magnitude"] else None
            flags = batch[3].numpy().astype(bool)
            out = net(add_awgn(ch, snr_val), mag)
            p = denorm_xy(out["xy"].cpu().numpy(), te.xy_min, te.xy_max, te.pos_norm)
            t = denorm_xy(xy.cpu().numpy(), te.xy_min, te.xy_max, te.pos_norm)
            P.append(t); E.append(p - t); LOS.append(flags[:, 0])
    return np.concatenate(P), np.concatenate(E), np.concatenate(LOS)


def variogram(pos, err, edges, n_pairs, rng):
    """Empirical vector-field variogram gamma(d)=0.5*E||e_i-e_j||^2 over random pairs."""
    n = len(pos)
    i = rng.integers(0, n, size=n_pairs)
    j = rng.integers(0, n, size=n_pairs)
    ok = i != j
    i, j = i[ok], j[ok]
    d = np.linalg.norm(pos[i] - pos[j], axis=1)
    half_sq = 0.5 * np.sum((err[i] - err[j]) ** 2, axis=1)  # 0.5||e_i-e_j||^2
    idx = np.digitize(d, edges) - 1
    g = np.full(len(edges) - 1, np.nan)
    cnt = np.zeros(len(edges) - 1, dtype=int)
    for b in range(len(edges) - 1):
        m = idx == b
        cnt[b] = int(m.sum())
        if cnt[b] > 0:
            g[b] = half_sq[m].mean()
    centers = 0.5 * (edges[:-1] + edges[1:])
    return centers, g, cnt


def summarize(pos, err, rng, n_pairs, max_d, label):
    mean_off = err.mean(axis=0)                       # systematic offset (unremovable)
    var_total = float(((err - mean_off) ** 2).sum(axis=1).mean())   # sill estimate (about mean)
    rms_raw = float(np.sqrt((err ** 2).sum(axis=1).mean()))
    mae = float(np.linalg.norm(err, axis=1).mean())
    p50 = float(np.median(np.linalg.norm(err, axis=1)))

    # log-spaced separation bins from ~1 m to max_d
    edges = np.concatenate([[0.0], np.geomspace(1.0, max_d, 24)])
    centers, g, cnt = variogram(pos, err, edges, n_pairs, rng)

    valid = ~np.isnan(g)
    # nugget = mean gamma in the closest populated bins (separation < 4 m)
    near = valid & (centers < 4.0)
    nugget = float(np.nanmean(g[near])) if near.any() else float(g[valid][0])
    # sill = mean gamma over the far half (>= max_d/2); cross-check with var_total
    far = valid & (centers >= 0.5 * max_d)
    sill = float(np.nanmean(g[far])) if far.any() else var_total
    sill = max(sill, var_total)  # robust: sill should be ~ total variance

    uncorr_frac = float(np.clip(nugget / sill, 0.0, 1.0))         # removable by averaging
    corr_var = max(sill - nugget, 0.0)                            # bias field (unremovable)
    rms_floor = float(np.sqrt(float(mean_off @ mean_off) + corr_var))  # temporal ceiling
    rms_reduction_pct = 100.0 * (1.0 - rms_floor / rms_raw)

    # correlation range: smallest separation where gamma reaches 95% of sill
    thresh = nugget + 0.95 * (sill - nugget)
    rng_idx = np.where(valid & (g >= thresh))[0]
    corr_range = float(centers[rng_idx[0]]) if len(rng_idx) else float(max_d)

    print(f"\n{'='*78}\n[{label}]  n={len(pos)}")
    print(f"  raw error:  MAE {mae:5.1f} m  p50 {p50:5.1f} m  RMS {rms_raw:5.1f} m"
          f"  | systematic offset ||mean(e)|| = {np.linalg.norm(mean_off):.2f} m")
    print(f"  variogram:  nugget {nugget:7.1f}  sill {sill:7.1f} (m^2)   "
          f"correlation range ~{corr_range:.0f} m")
    print(f"  uncorrelated (REMOVABLE) fraction nugget/sill = {uncorr_frac:5.2f}"
          f"   -> correlated bias fraction = {1-uncorr_frac:5.2f}")
    print(f"  TEMPORAL CEILING: best-case RMS {rms_raw:.1f} -> {rms_floor:.1f} m"
          f"  ({rms_reduction_pct:+.0f}% , averaging infinite independent samples)")
    print("  gamma(d):  " + "  ".join(
        f"{c:.0f}m:{(g[k] if not np.isnan(g[k]) else float('nan')):.0f}"
        for k, c in enumerate(centers) if cnt[k] > 0 and (k < 8 or k % 3 == 0)))

    return dict(label=label, n=len(pos), mae_m=mae, p50_m=p50, rms_raw_m=rms_raw,
                mean_offset_m=float(np.linalg.norm(mean_off)),
                nugget_m2=nugget, sill_m2=sill, var_total_m2=var_total,
                uncorrelated_frac=uncorr_frac, corr_range_m=corr_range,
                rms_floor_m=rms_floor, rms_reduction_pct=rms_reduction_pct,
                variogram=dict(centers_m=[float(c) for c in centers],
                               gamma_m2=[None if np.isnan(v) else float(v) for v in g],
                               count=[int(c) for c in cnt]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="results/geo_split/100k/geo_geographic.pt")
    ap.add_argument("--data_dir", default="data/rt_munich_64ant_100000ue_los15")
    ap.add_argument("--seed", type=int, default=42, help="must match training split seed")
    ap.add_argument("--snr_val", type=float, default=10.0)
    ap.add_argument("--batch_size", type=int, default=128)
    ap.add_argument("--block_m", type=float, default=25.0)
    ap.add_argument("--margin_m", type=float, default=5.0)
    ap.add_argument("--n_pairs", type=int, default=4_000_000)
    ap.add_argument("--max_d", type=float, default=150.0)
    ap.add_argument("--out", default="results/temporal/error_autocorr_100k.json")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pos, err, los = collect_errors(args.ckpt, args.data_dir, args.seed, args.snr_val,
                                   args.batch_size, args.block_m, args.margin_m, device)
    rng = np.random.default_rng(0)

    print("=" * 78)
    print(f"ERROR-FIELD AUTOCORRELATION (Tier-0 temporal proof)  ckpt={os.path.basename(args.ckpt)}")
    print(f"  data={args.data_dir}  geo split (block {args.block_m} m, margin {args.margin_m} m)"
          f"  test SNR={args.snr_val} dB")

    out = dict(ckpt=args.ckpt, data_dir=args.data_dir, snr_val=args.snr_val,
               block_m=args.block_m, margin_m=args.margin_m, groups={})
    for lab, mask in [("ALL", np.ones_like(los)), ("LOS", los), ("NLOS", ~los)]:
        if mask.sum() < 50:
            continue
        out["groups"][lab] = summarize(pos[mask], err[mask], rng, args.n_pairs,
                                       args.max_d, lab)

    a = out["groups"]["ALL"]
    print(f"\n{'='*78}\nVERDICT  (ALL): {a['uncorrelated_frac']*100:.0f}% of error variance is "
          f"spatially uncorrelated\n  -> temporal averaging ceiling: RMS {a['rms_raw_m']:.1f} "
          f"-> {a['rms_floor_m']:.1f} m; correlated bias floor persists over ~{a['corr_range_m']:.0f} m.")
    print("=" * 78)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(out, f, indent=2)
    print(f"json -> {args.out}")


if __name__ == "__main__":
    main()
