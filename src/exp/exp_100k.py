"""100k training: loc-only scaling point + recon-only model for beamforming.

Two clean single-task CsiNet+ runs on the 100k set (eta=1/32):
  * loc-only   -> checkpoint/loc_best_100k.pt   (data-scaling curve point)
  * recon-only -> checkpoint/recon_best_100k.pt (feeds beamforming_eval.py)
Single-task avoids the ~6 m negative transfer joint training showed; the joint
ISAC model is a separate later run.
"""
from torch.utils.data import DataLoader

from multitask_train import train_multitask, evaluate

DATA = "data/rt_munich_64ant_100000ue"
SEED = 42

print("loc scaling so far (test@10dB): 2k=45.2/28.1 10k=18.8/10.6 "
      "20k=10.7/6.3 40k=6.3/4.1 (MAE/p50 m)\n")

# ---- 1) loc-only: the 100k scaling point -------------------------------------
print("===== loc-only CsiNet+ @100k =====", flush=True)
out = train_multitask(task="loc", data_dir=DATA, backbone="csinet",
                      encoded_dim=256, epochs=150, batch_size=256, lr=1e-3,
                      snr_train=(0.0, 20.0), snr_val=10.0, angular_dft=True,
                      use_magnitude=True, seed=SEED,
                      save_path="checkpoint/loc_best_100k.pt", verbose=True)
net = out["net"]; tr, va, te = out["feeds"]
dev = next(net.parameters()).device
rtr = evaluate(net, DataLoader(tr, batch_size=512), tr, dev, snr_db=None, use_magnitude=True)
rte = evaluate(net, DataLoader(te, batch_size=512), te, dev, snr_db=10.0, use_magnitude=True)
print(f"  LOC 100k: train MAE {rtr['loc_mae_m']:.1f} | TEST MAE {rte['loc_mae_m']:.1f} "
      f"(p50 {rte['loc_p50_m']:.1f}, p90 {rte['loc_p90_m']:.1f})\n", flush=True)

# ---- 2) recon-only: beamforming-ready model ----------------------------------
print("===== recon-only CsiNet+ @100k =====", flush=True)
outr = train_multitask(task="recon", data_dir=DATA, backbone="csinet",
                       encoded_dim=256, epochs=150, batch_size=256, lr=1e-3,
                       snr_train=(0.0, 20.0), snr_val=10.0, angular_dft=True,
                       use_magnitude=True, seed=SEED,
                       save_path="checkpoint/recon_best_100k.pt", verbose=True)
netr = outr["net"]; _, _, ter = outr["feeds"]
rrec = evaluate(netr, DataLoader(ter, batch_size=512), ter,
                next(netr.parameters()).device, snr_db=10.0, use_magnitude=True)
print(f"  RECON 100k: TEST NMSE {rrec['nmse_db']:.2f} dB @10dB feedback", flush=True)

print("\nDONE. checkpoints: checkpoint/loc_best_100k.pt, checkpoint/recon_best_100k.pt")
