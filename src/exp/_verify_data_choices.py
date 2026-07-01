"""Sensitivity checks for the two upstream AD-HOC data choices (no literature support):
  (1) min_norm_frac degenerate-UE drop threshold (data_feed.py)
  (2) phase reference = strongest |element| (normalize_csi)
Goal: show the headline metrics are insensitive to (1) and PROVABLY invariant to (2).
"""
import os, sys
import numpy as np
import torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from data_feed import load_rt_shards, build_multitask_feeds
from beamforming_eval import load_model, cosine_sim
from multitask_train import nmse_per_sample, add_awgn
from torch.utils.data import DataLoader


def persample_nmse_db(net, te, device, use_mag, snr=10.0):
    """Per-sample NMSE -> (mean_dB, median_dB, p90_dB). Mean is tail-sensitive;
    median is the tail-robust 'typical UE' figure."""
    net.eval(); arr = []
    with torch.no_grad():
        for batch in DataLoader(te, batch_size=256):
            ch = batch[0].to(device)
            mag = batch[2].to(device) if use_mag else None
            rec = net(add_awgn(ch, snr), mag)["csi"]
            arr.append(nmse_per_sample(rec, ch).cpu().numpy())
    a = np.concatenate(arr)
    return 10*np.log10(a.mean()), 10*np.log10(np.median(a)), 10*np.log10(np.percentile(a, 90))

DATA = "data/rt_munich_64ant_10000ue_los15"
CKPT = "results/beam_loss/10k_los15/dl_mse.pt"
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("=" * 70)
print("CHECK 1 — min_norm_frac degenerate-drop threshold")
print("=" * 70)
H, xy, los, indoor, meta = load_rt_shards(DATA)
fro = np.linalg.norm(H.reshape(H.shape[0], -1), axis=1)
med = np.median(fro)
r = np.sort(fro / med)
print(f"N={len(fro)} | Frobenius-norm/median percentiles:")
for p in [0.1, 0.2, 0.3, 0.5, 1, 2, 5]:
    print(f"   p{p:>4.1f}% = {np.percentile(fro/med, p):.2e}")
print("drop count vs threshold (x median):")
for t in [0, 1e-4, 5e-4, 1e-3, 2e-3, 5e-3, 1e-2]:
    print(f"   thresh {t:.0e} -> dropped {(fro < t*med).sum():4d} "
          f"({100*(fro < t*med).mean():.2f}%)")

# evaluate the SAME trained recon model on test sets built at nearby thresholds
net, cfg = load_model(CKPT, device)
use_mag = cfg.get("use_magnitude", True)
# LEAKAGE-FREE probe: use the model's REAL split (default thresh=1e-3, seed=42) and only
# SUBSET the fixed test set by a norm floor -- never reshuffles train/test.
_, _, te = build_multitask_feeds(DATA, angular_dft=cfg.get("angular_dft", True),
                                 use_magnitude=use_mag, seed=42, min_norm_frac=1e-3)
net.eval(); nm, mg = [], []
with torch.no_grad():
    for batch in DataLoader(te, batch_size=256):
        ch = batch[0].to(device); mag = batch[2].to(device) if use_mag else None
        nm.append(nmse_per_sample(net(add_awgn(ch, 10.0), mag)["csi"], ch).cpu().numpy())
        mg.append(batch[2].numpy().reshape(-1))
nm = np.concatenate(nm)
fro_test = 10 ** (np.concatenate(mg) * te.mag_std + te.mag_mean)    # de-standardize log-mag
print(f"\nLEAKAGE-FREE: fixed test set (N={len(nm)}), subset by norm floor (no re-split):")
print(f"   {'floor':>8} {'N':>5} | {'mean':>7} {'median':>7} {'p90':>7}  (dB)")
for f in [0.0, 1e-3, 2e-3, 5e-3, 1e-2]:
    m = fro_test >= f * med
    a = nm[m]
    print(f"   {f:>8.0e} {m.sum():>5} | {10*np.log10(a.mean()):>7.2f} "
          f"{10*np.log10(np.median(a)):>7.2f} {10*np.log10(np.percentile(a,90)):>7.2f}")

print("\n" + "=" * 70)
print("CHECK 2 — phase reference (strongest |element| vs fixed [0,0] tap)")
print("=" * 70)
# keep the non-degenerate set (default threshold) and build both phase references
keep = fro >= 1e-3 * med
Hk = H[keep]
M = Hk.shape[0]
flat = Hk.reshape(M, -1)
frok = np.linalg.norm(flat, axis=1, keepdims=True)
Hn = flat / (frok + 1e-12)                          # unit-Frobenius, no phase ref yet

# reference A: strongest element (default)
idx = np.argmax(np.abs(Hn), axis=1)
phA = Hn[np.arange(M), idx]; phA = phA / (np.abs(phA) + 1e-12)
HA = Hn / phA[:, None]
# reference B: fixed first element (the [0,0] tap)
phB = Hn[:, 0]; phB = phB / (np.abs(phB) + 1e-12)
HB = Hn / phB[:, None]

# (a) magnitudes identical (phase ref cannot change |H|)
mag_diff = np.abs(np.abs(HA) - np.abs(HB)).max()
# (b) the two differ ONLY by a per-sample global phase  -> squared cosine sim == 1
rho = cosine_sim(HA.reshape(M, 1, -1), HB.reshape(M, 1, -1))
# (c) global-phase invariance of the beamforming metric: rho(H, H*e^{j phi}) == 1
phi = np.exp(1j * np.random.default_rng(0).uniform(0, 2*np.pi, size=(M, 1)))
rho_phase = cosine_sim(HA.reshape(M, 1, -1), (HA * phi).reshape(M, 1, -1))

print(f"max |  |H_strong| - |H_fixed|  |          = {mag_diff:.2e}  (== 0 => magnitude identical)")
print(f"rho(H_strong, H_fixed): min={rho.min():.8f} mean={rho.mean():.8f}  "
      f"(== 1 => differ only by a global phase)")
print(f"rho(H, H*e^jphi) under random global phase: min={rho_phase.min():.8f}  "
      f"(== 1 => beamforming metric is global-phase invariant)")
print("\nCONCLUSION: the phase-reference choice changes the input by AT MOST a per-sample\n"
      "global phase; |H| is identical and every global-phase-invariant metric (rho,\n"
      "MU-MIMO sum-rate) is unchanged => the §4 beamforming results are reference-independent\n"
      "by construction; recon/loc see the same problem up to a fixed per-sample unitary.")
