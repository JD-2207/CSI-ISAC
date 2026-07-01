"""Quantify the spatial-LOS confound: how much localization is explainable by the
LOS flag ALONE ("LOS marks a sub-region") vs genuine channel information.

Because the LOS-richer set (az=170) is pointed at the lobe shoulder, its LOS UEs
cluster spatially -> LOS correlates with a region of [X,Y]. A model that merely
detects LOS-ness from the channel could then "localize" by guessing that region.
This puts a hard number on that ceiling, with NO GPU / model needed.

Loads xy + los from all shards and reports, per dataset:
  - per-class centroid, spatial spread (RMS dist to centroid, m), count
  - distance between LOS and NLOS centroids
  - mae_global : predict the global centroid for every UE (no info)         [m]
  - mae_label  : predict each UE's CLASS centroid via its LOS flag           [m]
  - the gap (global - label) = positional info carried by the LOS flag alone.
Compare mae_label to the trained model's loc MAE: if the model is much better,
the channel carries real positional info beyond the LOS-region prior.

Run from src/:  python exp/diag_los_confound.py --data_dir data/rt_munich_64ant_10000ue_los15
"""
import os
import sys
import glob
import argparse

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def load_xy_los(data_dir):
    xs, ls = [], []
    for s in sorted(glob.glob(os.path.join(data_dir, "shard_*.npz"))):
        d = np.load(s)
        xs.append(d["xy"]); ls.append(d["los"])
    return np.concatenate(xs).astype(np.float64), np.concatenate(ls).astype(bool)


def _mae(xy, pred):
    return float(np.mean(np.linalg.norm(xy - pred, axis=1)))


def _spread(xy, c):
    """RMS distance to centroid c (isotropic spatial spread, m)."""
    return float(np.sqrt(np.mean(np.sum((xy - c) ** 2, axis=1))))


def analyze(data_dir):
    xy, los = load_xy_los(data_dir)
    nlos = ~los
    n, n_los = len(xy), int(los.sum())
    g = xy.mean(0)
    c_los = xy[los].mean(0) if los.any() else g
    c_nlos = xy[nlos].mean(0) if nlos.any() else g

    pred_label = np.where(los[:, None], c_los, c_nlos)
    mae_global = _mae(xy, g)
    mae_label = _mae(xy, pred_label)

    print("=" * 74)
    print(f"SPATIAL-LOS CONFOUND  -  {data_dir}")
    print("=" * 74)
    print(f"UEs={n}   LOS={n_los} ({100*n_los/n:.1f}%)   NLOS={n-n_los}")
    print(f"LOS  centroid=({c_los[0]:7.1f},{c_los[1]:7.1f}) m   spread={_spread(xy[los], c_los):6.1f} m"
          if los.any() else "LOS  centroid: n/a")
    print(f"NLOS centroid=({c_nlos[0]:7.1f},{c_nlos[1]:7.1f}) m   spread={_spread(xy[nlos], c_nlos):6.1f} m")
    print(f"distance between LOS and NLOS centroids = {np.linalg.norm(c_los-c_nlos):.1f} m")
    print("-" * 74)
    print(f"mae_global (guess global centroid, no info) = {mae_global:6.1f} m")
    print(f"mae_label  (guess class centroid via LOS flag) = {mae_label:6.1f} m")
    print(f"  -> LOS flag alone reduces loc error by {mae_global - mae_label:5.1f} m "
          f"({100*(mae_global-mae_label)/mae_global:4.1f}%)")
    if los.any():
        print(f"  among LOS UEs:  best label-only MAE = {_mae(xy[los], c_los):5.1f} m "
              f"(= LOS spread)")
        print(f"  among NLOS UEs: best label-only MAE = {_mae(xy[nlos], c_nlos):5.1f} m")
    print("=" * 74 + "\n")
    return dict(mae_global=mae_global, mae_label=mae_label,
                los_centroid=c_los.tolist(), nlos_centroid=c_nlos.tolist(),
                centroid_gap=float(np.linalg.norm(c_los - c_nlos)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", nargs="+",
                    default=["data/rt_munich_64ant_10000ue",
                             "data/rt_munich_64ant_10000ue_los15"])
    args = ap.parse_args()
    for d in args.data_dir:
        if os.path.isdir(d):
            analyze(d)
        else:
            print(f"!! missing {d}")
    print("Read mae_label next to the model's loc MAE: if model << mae_label, the "
          "channel carries real positional info beyond the LOS-region prior.")


if __name__ == "__main__":
    main()
