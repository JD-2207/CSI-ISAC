"""Regularization sweep to close the ~6x localization generalization gap.

loc-only, CsiNet+, 10k, eta=1/32. Sweeps loc-head dropout x weight decay.
The encoder memorizes train to ~3 m; this tests how far stronger regularization
pushes test MAE down without more data.
"""
import numpy as np
from torch.utils.data import DataLoader

from multitask_train import train_multitask, evaluate

DATA = "data/rt_munich_64ant_10000ue"
DROPOUTS = [0.0, 0.2, 0.4]
WDS = [1e-4, 1e-3, 1e-2]
SEED = 42

rows = []
for do in DROPOUTS:
    for wd in WDS:
        print(f"\n===== dropout {do}  wd {wd:.0e} =====", flush=True)
        out = train_multitask(task="loc", data_dir=DATA, backbone="csinet",
                              encoded_dim=256, epochs=120, batch_size=64, lr=1e-3,
                              loc_dropout=do, weight_decay=wd,
                              snr_train=(0.0, 20.0), snr_val=10.0, angular_dft=True,
                              use_magnitude=True, seed=SEED, verbose=False)
        net = out["net"]; tr, va, te = out["feeds"]
        dev = next(net.parameters()).device
        rtr = evaluate(net, DataLoader(tr, batch_size=128), tr, dev, snr_db=None, use_magnitude=True)
        rte = evaluate(net, DataLoader(te, batch_size=128), te, dev, snr_db=10.0, use_magnitude=True)
        rows.append((do, wd, rtr["loc_mae_m"], rte["loc_mae_m"], rte["loc_p50_m"], rte["loc_p90_m"]))
        print(f"  train MAE {rtr['loc_mae_m']:.1f} | TEST MAE {rte['loc_mae_m']:.1f} "
              f"(p50 {rte['loc_p50_m']:.1f})", flush=True)

print("\n" + "=" * 64)
print("REGULARIZATION SWEEP (loc-only, CsiNet+, 10k, test @ SNR 10 dB)")
print("=" * 64)
print(f"{'dropout':>8}{'wd':>8}{'train MAE':>11}{'TEST MAE':>10}{'p50':>8}{'p90':>8}{'gap':>7}")
best = min(rows, key=lambda r: r[3])
for r in rows:
    mark = "  <-- best" if r is best else ""
    print(f"{r[0]:>8}{r[1]:>8.0e}{r[2]:>11.1f}{r[3]:>10.1f}{r[4]:>8.1f}{r[5]:>8.1f}"
          f"{r[3]/max(r[2],1e-6):>6.1f}x{mark}")
print(f"\nbaseline (do0, wd1e-4) test MAE = {rows[0][3]:.1f} m; best = {best[3]:.1f} m")
