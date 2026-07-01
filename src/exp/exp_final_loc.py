"""Final localization push: data scaling at longer training (loc-only, CsiNet+).

Trains 20k and 40k for 250 epochs (the 20k/120ep run was still descending) and
saves the best checkpoint. Prints the full data-scaling curve (earlier 2k/10k
points were 120ep; shown for trend).
"""
import numpy as np
from torch.utils.data import DataLoader

from multitask_train import train_multitask, evaluate

RUNS = [("20k", "data/rt_munich_64ant_20000ue"),
        ("40k", "data/rt_munich_64ant_40000ue")]
SEED = 42

print("prior (120ep): 2k=45.2/28.1  10k=18.8/10.6  20k=10.2/6.2  (MAE/p50 m)\n")
rows = []
for tag, ddir in RUNS:
    print(f"\n===== {tag} loc-only, 250 epochs =====", flush=True)
    out = train_multitask(task="loc", data_dir=ddir, backbone="csinet",
                          encoded_dim=256, epochs=250, batch_size=128, lr=1e-3,
                          snr_train=(0.0, 20.0), snr_val=10.0, angular_dft=True,
                          use_magnitude=True, seed=SEED,
                          save_path=f"checkpoint/loc_best_{tag}.pt", verbose=False)
    net = out["net"]; tr, va, te = out["feeds"]
    dev = next(net.parameters()).device
    rtr = evaluate(net, DataLoader(tr, batch_size=256), tr, dev, snr_db=None, use_magnitude=True)
    rte = evaluate(net, DataLoader(te, batch_size=256), te, dev, snr_db=10.0, use_magnitude=True)
    rows.append((tag, len(tr), rtr["loc_mae_m"], rte["loc_mae_m"], rte["loc_p50_m"], rte["loc_p90_m"]))
    print(f"  train MAE {rtr['loc_mae_m']:.1f} | TEST MAE {rte['loc_mae_m']:.1f} "
          f"(p50 {rte['loc_p50_m']:.1f}, p90 {rte['loc_p90_m']:.1f})  [best ckpt saved]", flush=True)

print("\n" + "=" * 60)
print("FINAL LOC SCALING (loc-only, CsiNet+, 250ep, test @ SNR 10 dB)")
print("=" * 60)
print(f"{'data':<6}{'n_train':>9}{'train MAE':>11}{'TEST MAE':>10}{'p50':>8}{'p90':>8}")
for r in rows:
    print(f"{r[0]:<6}{r[1]:>9}{r[2]:>11.1f}{r[3]:>10.1f}{r[4]:>8.1f}{r[5]:>8.1f}")
