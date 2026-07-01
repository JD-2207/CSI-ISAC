"""Localization optimization sweep: data scale x backbone (loc-only).

Isolates the two levers identified by the diagnosis (more data, stronger model)
on the target metric. Reports train vs test MAE so the 15x generalization gap
(CsiNet+ @2k) can be tracked as it closes.
"""
import numpy as np
from torch.utils.data import DataLoader

from multitask_train import train_multitask, evaluate

DATASETS = {"2k": "data/rt_munich_64ant_2000ue",
            "10k": "data/rt_munich_64ant_10000ue"}
BACKBONES = ("csinet", "transformer")
SEED = 42

rows = []
for dtag, ddir in DATASETS.items():
    for bb in BACKBONES:
        print(f"\n===== {bb} @ {dtag} (loc-only) =====", flush=True)
        out = train_multitask(task="loc", data_dir=ddir, backbone=bb,
                              encoded_dim=256, epochs=120, batch_size=64, lr=1e-3,
                              snr_train=(0.0, 20.0), snr_val=10.0, angular_dft=True,
                              use_magnitude=True, seed=SEED, verbose=False)
        net = out["net"]; tr, va, te = out["feeds"]
        dev = next(net.parameters()).device
        tr_l = DataLoader(tr, batch_size=128); te_l = DataLoader(te, batch_size=128)
        rtr = evaluate(net, tr_l, tr, dev, snr_db=None, use_magnitude=True)
        rte = evaluate(net, te_l, te, dev, snr_db=10.0, use_magnitude=True)
        rows.append((dtag, bb, len(tr), rtr["loc_mae_m"], rte["loc_mae_m"],
                     rte["loc_p50_m"], rte["loc_p90_m"]))
        print(f"  train MAE {rtr['loc_mae_m']:.1f} | TEST MAE {rte['loc_mae_m']:.1f} "
              f"(p50 {rte['loc_p50_m']:.1f}, p90 {rte['loc_p90_m']:.1f})", flush=True)

print("\n" + "=" * 74)
print("LOCALIZATION SWEEP (loc-only, eta=1/32, test @ SNR 10 dB)")
print("=" * 74)
print(f"{'data':<6}{'backbone':<13}{'n_train':>8}{'train MAE':>11}"
      f"{'TEST MAE':>10}{'p50':>8}{'p90':>8}{'gap':>7}")
for r in rows:
    gap = r[4] / max(r[3], 1e-6)
    print(f"{r[0]:<6}{r[1]:<13}{r[2]:>8}{r[3]:>11.1f}{r[4]:>10.1f}{r[5]:>8.1f}{r[6]:>8.1f}{gap:>7.1f}x")
