"""Smoke test for a generated DeepMIMO dataset (mirrors rt_smoke_test.py's intent).

Validates that deepmimo_localization_data_gen.py emitted shards that satisfy the
EXACT contract the training/eval pipeline expects, BEFORE spending GPU time:

  1. Shard schema: H (M,64,64) complex64 / xy (M,2) float32 / los,indoor (M,) bool.
  2. meta.json has the keys data_feed + training read.
  3. build_multitask_feeds loads it and drops < 10% as degenerate near-zero-norm UEs.
  4. normalize_csi -> unit Frobenius + finite log_mag; angular_dft_upa keeps the shape.
  5. Reports LOS fraction, leading-tap energy (delay anchoring), xy extent vs gNB.

CPU-only (no Sionna). Run in `venv`:
    python exp/dm_smoke_test.py [data/dm_asu_campus_3p5_64ant_10000ue]
"""
import os
import sys
import glob
import json

import numpy as np

# allow `import data_feed` when run from src/ or src/exp/
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from data_feed import (load_rt_shards, normalize_csi, angular_dft_upa,
                       build_multitask_feeds)

DATA_DIR = sys.argv[1] if len(sys.argv) > 1 else "data/dm_asu_campus_3p5_64ant_10000ue"
print(f"=== DeepMIMO smoke test: {DATA_DIR} ===\n")

# --- 1. raw shard schema ---------------------------------------------------- #
shards = sorted(glob.glob(os.path.join(DATA_DIR, "shard_*.npz")))
assert shards, f"no shard_*.npz in {DATA_DIR}"
z = np.load(shards[0])
H0, xy0, los0, indoor0 = z["H"], z["xy"], z["los"], z["indoor"]
print(f"shard[0]: H {H0.shape} {H0.dtype} | xy {xy0.shape} {xy0.dtype} | "
      f"los {los0.shape} {los0.dtype} | indoor {indoor0.shape} {indoor0.dtype}")
assert H0.ndim == 3 and H0.shape[1:] == (64, 64), f"bad H shape {H0.shape}"
assert H0.dtype == np.complex64, f"H dtype {H0.dtype} != complex64"
assert xy0.shape[1] == 2 and xy0.dtype == np.float32, f"bad xy {xy0.shape} {xy0.dtype}"
assert los0.dtype == bool and indoor0.dtype == bool, "los/indoor must be bool"
print("  [ok] shard schema matches contract")

# --- 2. meta.json ----------------------------------------------------------- #
with open(os.path.join(DATA_DIR, "meta.json")) as f:
    meta = json.load(f)
for k in ("n_tx_rows", "n_tx_cols", "n_tx", "n_rx", "bandwidth", "fc",
          "xy_min", "xy_max", "normalize_cfr"):
    assert k in meta, f"meta.json missing '{k}'"
assert meta["n_tx_rows"] * meta["n_tx_cols"] == 64, "UPA != 64 ports"
assert meta["normalize_cfr"] is False, "path loss must be kept (normalize_cfr=False)"
print(f"  [ok] meta.json: scenario={meta.get('scenario')} "
      f"gnb_pos={meta.get('gnb_pos')} fc={meta['fc']/1e9:.2f} GHz "
      f"n_kept={meta.get('n_kept')} n_los={meta.get('n_los')}")

# --- 3. full load + degenerate-drop fraction -------------------------------- #
H, xy, los, indoor, _ = load_rt_shards(DATA_DIR)
M = len(H)
fro = np.linalg.norm(H.reshape(M, -1), axis=1)
drop_frac = float((fro < 1e-3 * np.median(fro)).mean())
print(f"\nloaded M={M} UEs | LOS={100*los.mean():.1f}% | "
      f"degenerate-drop @1e-3 = {100*drop_frac:.2f}%")
assert drop_frac < 0.10, f"too many degenerate UEs ({100*drop_frac:.1f}% >= 10%)"
print("  [ok] drop fraction < 10%")

# --- 4. normalization + angular DFT sanity ---------------------------------- #
Hdft = angular_dft_upa(H[:256], meta["n_tx_rows"], meta["n_tx_cols"])
assert Hdft.shape == H[:256].shape and Hdft.dtype == np.complex64
Hn, log_mag = normalize_csi(Hdft)
fro_n = np.linalg.norm(Hn.reshape(len(Hn), -1), axis=1)
assert np.allclose(fro_n, 1.0, atol=1e-3), f"not unit Frobenius (mean {fro_n.mean():.4f})"
assert np.isfinite(log_mag).all(), "non-finite log_mag"
print(f"  [ok] normalize_csi unit-Frobenius (mean {fro_n.mean():.4f}); "
      f"log_mag in [{log_mag.min():.2f}, {log_mag.max():.2f}]")

# leading-tap energy: did delay anchoring concentrate energy in the first taps?
lead = (np.sum(np.abs(H[:, :, :8]) ** 2, axis=(1, 2))
        / (np.sum(np.abs(H) ** 2, axis=(1, 2)) + 1e-12))
print(f"  energy in delay taps 0-7: mean {100*lead.mean():.1f}% "
      f"(high => first-path anchoring works)")

# --- 5. pipeline end-to-end build ------------------------------------------- #
tr, va, te = build_multitask_feeds(DATA_DIR)
print(f"\nbuild_multitask_feeds -> train/val/test = "
      f"{len(tr.indices)}/{len(va.indices)}/{len(te.indices)}")
print(f"xy extent: X[{xy[:,0].min():.1f},{xy[:,0].max():.1f}] "
      f"Y[{xy[:,1].min():.1f},{xy[:,1].max():.1f}] m  "
      f"(span {np.ptp(xy[:,0]):.0f}x{np.ptp(xy[:,1]):.0f} m)")

print("\nSMOKE TEST PASSED")
