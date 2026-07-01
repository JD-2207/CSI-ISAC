"""Is the localization error from a jagged/overfit network, or from a
representation where position-nearby UEs are NOT feature-nearby (NLOS ambiguity)?

KNN regression directly on the (normalized) angle-delay CSI gives the
interpolation floor of the input representation, independent of any network:
  - KNN MAE << network MAE  -> network overfits; a smoother regressor wins.
  - KNN MAE ~ network MAE   -> representation/data limited (need more data or
                                better features), not the regressor.
"""
import numpy as np
from scipy.spatial import cKDTree

from data_feed import build_multitask_feeds, denorm_xy

tr, va, te = build_multitask_feeds("data/rt_munich_64ant_2000ue",
                                   angular_dft=True, use_magnitude=True, seed=42)


def feats(feed, idx):
    ch = feed.channel[idx]                       # complex (n, Na, Nt)
    x = np.concatenate([ch.real.reshape(len(idx), -1),
                        ch.imag.reshape(len(idx), -1),
                        feed.mag[idx][:, None]], axis=1)
    y = denorm_xy(feed.xy[idx], feed.xy_min, feed.xy_max, feed.pos_norm)
    return x.astype(np.float32), y


Xtr, Ytr = feats(tr, tr.indices)
Xte, Yte = feats(te, te.indices)
# standardize features on train
mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-8
Xtr = (Xtr - mu) / sd
Xte = (Xte - mu) / sd
print(f"train {Xtr.shape[0]} / test {Xte.shape[0]} | feature dim {Xtr.shape[1]}")

# how dense is the training grid in SPACE (best case if CSI dist == space dist)
dsp, nn_sp = cKDTree(Ytr).query(Yte, k=1)
print(f"spatial nearest-train-neighbor for test UEs: median {np.median(dsp):.1f} m, "
      f"mean {dsp.mean():.1f} m\n")


def knn_predict(Xtr, Ytr, Xte, k):
    tree = cKDTree(Xtr)
    dist, idx = tree.query(Xte, k=k)
    if k == 1:
        return Ytr[idx]
    w = 1.0 / (dist + 1e-8)                       # distance-weighted
    w = w / w.sum(1, keepdims=True)
    return (w[:, :, None] * Ytr[idx]).sum(1)


print(f"{'method':<24}{'MAE m':>9}{'p50 m':>8}{'p90 m':>8}")
for k in (1, 5, 10):
    pred = knn_predict(Xtr, Ytr, Xte, k)
    err = np.linalg.norm(pred - Yte, axis=1)
    print(f"{'KNN(CSI) k='+str(k):<24}{err.mean():>9.1f}{np.median(err):>8.1f}{np.percentile(err,90):>8.1f}")

oracle_err = np.linalg.norm(Ytr[nn_sp] - Yte, axis=1)
print(f"{'oracle nearest-in-space':<24}{oracle_err.mean():>9.1f}{np.median(oracle_err):>8.1f}{np.percentile(oracle_err,90):>8.1f}")
print("\noracle = label of the spatially closest train UE: the floor a perfect")
print("CSI-fingerprint method (CSI distance == spatial distance) could reach.")
