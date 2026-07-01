"""Diagnose what limits localization accuracy before optimizing.

Trains a loc-only model, then reports:
  - train vs test MAE   -> overfitting (data-limited) vs underfitting (model-limited)
  - test MAE across SNR  -> how much error is noise vs model/data
  - centroid-guess floor -> the "do nothing" baseline
"""
import numpy as np
import torch
from torch.utils.data import DataLoader

from multitask_train import train_multitask, evaluate
from data_feed import denorm_xy

SEED = 42
out = train_multitask(task="loc", data_dir="data/rt_munich_64ant_2000ue",
                      encoded_dim=256, epochs=150, batch_size=64, lr=1e-3,
                      snr_train=(0.0, 20.0), snr_val=10.0, angular_dft=True,
                      use_magnitude=True, weighting="uncertainty", seed=SEED,
                      verbose=False)
net = out["net"]
tr, va, te = out["feeds"]
dev = next(net.parameters()).device

tr_loader = DataLoader(tr, batch_size=128)
te_loader = DataLoader(te, batch_size=128)

# centroid-guess floor (predict train mean position, in meters) on the test set
xy_tr_m = denorm_xy(tr.xy[tr.indices], tr.xy_min, tr.xy_max, tr.pos_norm)
xy_te_m = denorm_xy(te.xy[te.indices], te.xy_min, te.xy_max, te.pos_norm)
centroid = xy_tr_m.mean(0)
floor_mae = np.linalg.norm(xy_te_m - centroid, axis=1).mean()
print(f"centroid-guess floor (test): MAE {floor_mae:.1f} m")
print(f"scene extent: x {tr.xy_max[0]-tr.xy_min[0]:.0f} m, y {tr.xy_max[1]-tr.xy_min[1]:.0f} m\n")

print(f"{'eval':<14}{'SNR':>6}{'MAE m':>9}{'p50 m':>8}{'p90 m':>8}")
for name, loader, feed in (("TRAIN", tr_loader, tr), ("TEST", te_loader, te)):
    for snr in (None, 20.0, 10.0, 0.0):
        r = evaluate(net, loader, feed, dev, snr_db=snr, use_magnitude=True)
        s = "clean" if snr is None else f"{snr:.0f}"
        print(f"{name:<14}{s:>6}{r['loc_mae_m']:>9.1f}{r['loc_p50_m']:>8.1f}{r['loc_p90_m']:>8.1f}")

# overfitting gap at the training SNR regime (eval clean)
tr_clean = evaluate(net, tr_loader, tr, dev, snr_db=None, use_magnitude=True)["loc_mae_m"]
te_clean = evaluate(net, te_loader, te, dev, snr_db=None, use_magnitude=True)["loc_mae_m"]
print(f"\nclean train/test gap: {tr_clean:.1f} / {te_clean:.1f} m  (ratio {te_clean/tr_clean:.2f})")
print("-> large gap = overfitting (data-limited); small gap = underfitting (model-limited)")
