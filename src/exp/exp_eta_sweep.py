"""Localization vs compression ratio (eta) sweep, loc-only, CsiNet+ @ 10k.

A larger codeword carries more position information; this finds the
accuracy/overhead trade-off and doubles as the thesis 'error vs feedback
overhead' figure. Full CSI = 2*64*64 = 8192 reals, so eta = encoded_dim/8192.
"""
import numpy as np
from torch.utils.data import DataLoader

from multitask_train import train_multitask, evaluate

DATA = "data/rt_munich_64ant_10000ue"
DIMS = [128, 256, 512, 1024, 2048]   # eta = 1/64, 1/32, 1/16, 1/8, 1/4
SEED = 42

rows = []
for dim in DIMS:
    eta = 8192 // dim
    print(f"\n===== encoded_dim {dim} (eta 1/{eta}) loc-only =====", flush=True)
    out = train_multitask(task="loc", data_dir=DATA, backbone="csinet",
                          encoded_dim=dim, epochs=120, batch_size=64, lr=1e-3,
                          snr_train=(0.0, 20.0), snr_val=10.0, angular_dft=True,
                          use_magnitude=True, seed=SEED, verbose=False)
    net = out["net"]; tr, va, te = out["feeds"]
    dev = next(net.parameters()).device
    rtr = evaluate(net, DataLoader(tr, batch_size=128), tr, dev, snr_db=None, use_magnitude=True)
    rte = evaluate(net, DataLoader(te, batch_size=128), te, dev, snr_db=10.0, use_magnitude=True)
    rows.append((dim, eta, rtr["loc_mae_m"], rte["loc_mae_m"], rte["loc_p50_m"], rte["loc_p90_m"]))
    print(f"  train MAE {rtr['loc_mae_m']:.1f} | TEST MAE {rte['loc_mae_m']:.1f} "
          f"(p50 {rte['loc_p50_m']:.1f}, p90 {rte['loc_p90_m']:.1f})", flush=True)

print("\n" + "=" * 66)
print("ETA SWEEP (loc-only, CsiNet+, 10k, test @ SNR 10 dB)")
print("=" * 66)
print(f"{'enc_dim':>8}{'eta':>8}{'train MAE':>11}{'TEST MAE':>10}{'p50':>8}{'p90':>8}{'gap':>7}")
for r in rows:
    print(f"{r[0]:>8}{'1/'+str(r[1]):>8}{r[2]:>11.1f}{r[3]:>10.1f}{r[4]:>8.1f}{r[5]:>8.1f}"
          f"{r[3]/max(r[2],1e-6):>6.1f}x")
