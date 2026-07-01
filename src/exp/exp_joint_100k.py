"""Joint ISAC consolidation: train the unified recon + loc model on 100k.

The actual thesis ISAC model — one CsiNet+ encoder feeding Head A (CSI recon /
denoising) and Head B (codeword-direct localization), balanced by homoscedastic
uncertainty weighting with a reconstruction warm-up. Re-checks negative transfer
at 100k scale against the single-task baselines:
    loc-only   100k: MAE 4.6 m / p50 3.1 m
    recon-only 100k: NMSE -8.45 dB ; rho(MU-MIMO) 0.86 / 88% of perfect
"""
from torch.utils.data import DataLoader

from multitask_train import train_multitask, evaluate

DATA = "data/rt_munich_64ant_100000ue"
SEED = 42
SINGLE = {"loc_mae": 4.6, "loc_p50": 3.1, "recon_nmse_db": -8.45}

print("single-task 100k baselines: loc 4.6m/p50 3.1m | recon -8.45 dB\n")
out = train_multitask(task="joint", data_dir=DATA, backbone="csinet",
                      encoded_dim=256, epochs=150, batch_size=256, lr=1e-3,
                      warmup_epochs=15, weighting="uncertainty",
                      snr_train=(0.0, 20.0), snr_val=10.0, angular_dft=True,
                      use_magnitude=True, seed=SEED,
                      save_path="checkpoint/joint_best_100k.pt", verbose=True)

net = out["net"]; tr, va, te = out["feeds"]
dev = next(net.parameters()).device
rte = evaluate(net, DataLoader(te, batch_size=512), te, dev, snr_db=10.0, use_magnitude=True)

print("\n" + "=" * 60)
print("JOINT ISAC vs SINGLE-TASK (100k, CsiNet+, eta=1/32, test@10dB)")
print("=" * 60)
print(f"{'metric':<16}{'single-task':>13}{'joint':>10}{'delta':>10}")
print(f"{'loc MAE (m)':<16}{SINGLE['loc_mae']:>13.2f}{rte['loc_mae_m']:>10.2f}"
      f"{rte['loc_mae_m']-SINGLE['loc_mae']:>+10.2f}")
print(f"{'loc p50 (m)':<16}{SINGLE['loc_p50']:>13.2f}{rte['loc_p50_m']:>10.2f}"
      f"{rte['loc_p50_m']-SINGLE['loc_p50']:>+10.2f}")
print(f"{'recon NMSE(dB)':<16}{SINGLE['recon_nmse_db']:>13.2f}{rte['nmse_db']:>10.2f}"
      f"{rte['nmse_db']-SINGLE['recon_nmse_db']:>+10.2f}")
print(f"\n(loc delta >0 = negative transfer cost; recon delta <0 = recon improved)")
print(f"joint checkpoint -> checkpoint/joint_best_100k.pt  (feeds beamforming_eval / "
      f"mu_mimo_eval for a unified-model deliverable)")
