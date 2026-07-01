"""Sub-meter localization experiment: bandwidth sweep at fixed 40k data.

Trains loc-only CsiNet+ at 200 MHz and 400 MHz (n78 carrier aggregation) and
compares to the existing 40k @ 100 MHz = 6.3 m / p50 4.1 m. Everything fixed
except bandwidth (delay resolution c/B: 100->3.0m, 200->1.5m, 400->0.75m), so
this isolates the bandwidth-limited nature of NLOS localization.
"""
from torch.utils.data import DataLoader

from multitask_train import train_multitask, evaluate

RUNS = [("200MHz", "data/rt_munich_64ant_40000ue_200mhz", 1.5),
        ("400MHz", "data/rt_munich_64ant_40000ue_400mhz", 0.75)]
SEED = 42

print("baseline 40k @ 100 MHz (delay res 3.0 m): TEST MAE 6.3 m / p50 4.1 m\n")
rows = [("100MHz", 3.0, None, 6.3, 4.1, 11.8)]
for tag, ddir, dres in RUNS:
    print(f"\n===== loc-only CsiNet+ @ 40k {tag} (delay res {dres} m) =====", flush=True)
    out = train_multitask(task="loc", data_dir=ddir, backbone="csinet",
                          encoded_dim=256, epochs=150, batch_size=256, lr=1e-3,
                          snr_train=(0.0, 20.0), snr_val=10.0, angular_dft=True,
                          use_magnitude=True, seed=SEED,
                          save_path=f"checkpoint/loc_best_40k_{tag}.pt", verbose=True)
    net = out["net"]; tr, va, te = out["feeds"]
    dev = next(net.parameters()).device
    rte = evaluate(net, DataLoader(te, batch_size=512), te, dev, snr_db=10.0, use_magnitude=True)
    rows.append((tag, dres, len(tr), rte["loc_mae_m"], rte["loc_p50_m"], rte["loc_p90_m"]))
    print(f"  {tag}: TEST MAE {rte['loc_mae_m']:.2f} m (p50 {rte['loc_p50_m']:.2f}, "
          f"p90 {rte['loc_p90_m']:.2f})  [ckpt saved]", flush=True)

print("\n" + "=" * 64)
print("BANDWIDTH -> LOCALIZATION (loc-only CsiNet+, 40k, eta=1/32, test@10dB)")
print("=" * 64)
print(f"{'band':<8}{'delay res':>11}{'TEST MAE':>10}{'p50':>8}{'p90':>8}")
for r in rows:
    print(f"{r[0]:<8}{str(r[1])+' m':>11}{r[3]:>9.2f}{'m':>1}{r[4]:>7.2f}{r[5]:>8.2f}")
print("\nsub-meter median achieved at:",
      ", ".join(r[0] for r in rows if r[4] is not None and r[4] < 1.0) or "none (see trend)")
