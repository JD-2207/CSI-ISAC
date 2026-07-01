"""Single-task vs multi-task ablation, multi-seed (the mutual-benefit claim).

For each seed, trains three models with an identical encoder/config differing
only in active losses: recon (CSI feedback), loc (localization), joint (both).
Within a seed all three share the same data split, so the paired deltas
  d_nmse = recon_NMSE - joint_NMSE   (>0 => localization helps feedback)
  d_mae  = loc_MAE   - joint_MAE     (>0 => feedback helps localization)
are clean; we aggregate them (mean +/- std) across seeds to judge significance.
"""

import argparse

import numpy as np

from multitask_train import train_multitask

DATA = "data/rt_munich_64ant_2000ue"


def run(seeds):
    common = dict(data_dir=DATA, encoded_dim=256, epochs=150, warmup_epochs=15,
                  batch_size=64, lr=1e-3, snr_train=(0.0, 20.0), snr_val=10.0,
                  angular_dft=True, use_magnitude=True, weighting="uncertainty",
                  verbose=False)
    rows = []  # per seed: (seed, recon_nmse, loc_mae, joint_nmse, joint_mae, loc_p50, joint_p50)
    for seed in seeds:
        print(f"\n===== seed {seed} =====", flush=True)
        rec = train_multitask(task="recon", seed=seed, **common)["test"]
        loc = train_multitask(task="loc", seed=seed, **common)["test"]
        joi = train_multitask(task="joint", seed=seed, **common)["test"]
        rows.append((seed, rec["nmse_db"], loc["loc_mae_m"], joi["nmse_db"],
                     joi["loc_mae_m"], loc["loc_p50_m"], joi["loc_p50_m"]))
        print(f"  recon NMSE {rec['nmse_db']:.2f} | loc MAE {loc['loc_mae_m']:.1f} "
              f"(p50 {loc['loc_p50_m']:.1f}) | joint NMSE {joi['nmse_db']:.2f} "
              f"MAE {joi['loc_mae_m']:.1f} (p50 {joi['loc_p50_m']:.1f})", flush=True)

    a = np.array([r[1:] for r in rows])  # (S, 6)
    rec_nmse, loc_mae, joi_nmse, joi_mae, loc_p50, joi_p50 = a.T
    d_nmse = rec_nmse - joi_nmse
    d_mae = loc_mae - joi_mae

    def ms(x): return f"{x.mean():.2f} +/- {x.std():.2f}"

    print("\n" + "=" * 72)
    print(f"MULTI-SEED ABLATION  (n={len(seeds)} seeds, test @ SNR 10 dB)")
    print("=" * 72)
    print(f"{'seed':<6}{'recon NMSE':>12}{'loc MAE':>10}{'loc p50':>9}"
          f"{'joint NMSE':>12}{'joint MAE':>11}{'joint p50':>11}")
    for r in rows:
        print(f"{r[0]:<6}{r[1]:>12.2f}{r[2]:>10.1f}{r[5]:>9.1f}{r[3]:>12.2f}{r[4]:>11.1f}{r[6]:>11.1f}")
    print("-" * 72)
    print(f"recon-only NMSE : {ms(rec_nmse)} dB     joint NMSE : {ms(joi_nmse)} dB")
    print(f"loc-only   MAE  : {ms(loc_mae)} m      joint MAE  : {ms(joi_mae)} m")
    print(f"loc-only   p50  : {ms(loc_p50)} m      joint p50  : {ms(joi_p50)} m")
    print("-" * 72)
    print(f"loc -> feedback  delta NMSE = {ms(d_nmse)} dB  (>0 = benefit)")
    print(f"feedback -> loc  delta MAE  = {ms(d_mae)} m   (>0 = benefit)")
    # crude significance: |mean| vs std/sqrt(n)
    for name, d in (("dNMSE", d_nmse), ("dMAE", d_mae)):
        se = d.std() / np.sqrt(len(d)) if len(d) > 1 else float("nan")
        sig = abs(d.mean()) > 2 * se if se == se else False
        print(f"  {name}: mean {d.mean():+.3f}, SE {se:.3f} -> "
              f"{'significant' if sig else 'NOT significant'} at ~2*SE")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 1, 7, 13, 123])
    args = ap.parse_args()
    run(args.seeds)
