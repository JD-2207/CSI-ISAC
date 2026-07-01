"""Diagnostics for #1 self-aided ISAC + #5 probabilistic localization.

Loads a checkpoint, replays the exact held-out test split, runs inference, and
produces the two figures that sell #1 and #5 (one PNG, four panels) + a JSON:

  A. REFINEMENT (#1) -- round-1 vs round-2 loc-error CDF; the gap = the self-aided
     closed-loop gain. (Only for --self_aided checkpoints; skipped otherwise.)
  B. CALIBRATION (#5) -- predicted radial sigma (m) vs actual radial error (m),
     binned by sigma quantile, against the y=x ideal. Does the head know when it
     is wrong?  Reports Pearson + Spearman(sigma, error).
  C. SIGMA BY CONDITION (#5) -- mean predicted sigma for LOS/NLOS, indoor/outdoor.
  D. SIGMA vs PATH GAIN (#5) -- sigma vs the link-budget SNR proxy 10log10||H||^2.

Needs a probabilistic checkpoint (--loc_loss nll or --self_aided); a plain MSE
checkpoint has no sigma and only panel A/none apply. Uses the SAME seed as
training so the test split matches what the model never saw.

Run in the venv from src/:
  python exp/diag_self_aided.py --ckpt checkpoint/self_aided_100k_los15.pt \
      --data_dir data/rt_munich_64ant_100000ue_los15
"""
import os
import sys
import json
import argparse

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # src/ on path
from data_feed import build_multitask_feeds, denorm_xy
from multitask_train import add_awgn, nmse_per_sample
from beamforming_eval import load_model


def _spearman(a, b):
    """Rank correlation without scipy = Pearson on the ranks."""
    ra = np.argsort(np.argsort(a)); rb = np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--seed", type=int, default=42, help="must match training seed for split")
    ap.add_argument("--snr_val", type=float, default=10.0)
    ap.add_argument("--batch_size", type=int, default=128)
    ap.add_argument("--out_dir", default="results/self_aided")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu":
        torch.set_num_threads(1)   # Windows: avoid CPU thread-pool segfault
    net, cfg = load_model(args.ckpt, device)
    if not cfg.get("loc_prob", False):
        raise SystemExit("checkpoint is not probabilistic (no sigma); train with "
                         "--loc_loss nll or --self_aided to use this diagnostic.")
    self_aided = cfg.get("self_aided", False)

    _, _, te = build_multitask_feeds(
        args.data_dir, angular_dft=cfg.get("angular_dft", True),
        use_magnitude=cfg.get("use_magnitude", True), seed=args.seed, return_flags=True)
    lo, hi = te.pos_norm
    span_m = (np.asarray(te.xy_max) - np.asarray(te.xy_min)) / (hi - lo)   # norm->m per coord

    err2, err1, sig_m, los, indoor, gain = [], [], [], [], [], []
    nmse2, nmse1 = [], []                          # round-2 / round-1 recon (sensing->comms)
    loader = DataLoader(te, batch_size=args.batch_size)
    with torch.no_grad():
        for batch in loader:
            ch, xy = batch[0].to(device), batch[1].to(device)
            mag = batch[2].to(device) if cfg.get("use_magnitude", True) else None
            flags = batch[3].numpy().astype(bool)               # (B,2)=[los, indoor]
            out = net(add_awgn(ch, args.snr_val), mag)
            t = denorm_xy(xy.cpu().numpy(), te.xy_min, te.xy_max, te.pos_norm)
            p2 = denorm_xy(out["xy"].cpu().numpy(), te.xy_min, te.xy_max, te.pos_norm)
            err2.append(np.linalg.norm(p2 - t, axis=1))
            nmse2.append(nmse_per_sample(out["csi"], ch).cpu().numpy())
            # predicted radial sigma (m): L2-combine the per-coord sigmas
            s_norm = torch.exp(0.5 * out["xy_logvar"]).cpu().numpy()        # (B,2) norm units
            sig_m.append(np.sqrt(((s_norm * span_m) ** 2).sum(axis=1)))
            if self_aided:
                p1 = denorm_xy(out["xy_r1"].cpu().numpy(), te.xy_min, te.xy_max, te.pos_norm)
                err1.append(np.linalg.norm(p1 - t, axis=1))
                nmse1.append(nmse_per_sample(out["csi_r1"], ch).cpu().numpy())
            los.append(flags[:, 0]); indoor.append(flags[:, 1])
            raw = batch[2].numpy().reshape(-1) * te.mag_std + te.mag_mean   # log10(fro)
            gain.append(20.0 * raw)                                         # 10log10||H||^2 (dB)
    err2 = np.concatenate(err2); sig_m = np.concatenate(sig_m)
    nmse2 = np.concatenate(nmse2)
    nmse1 = np.concatenate(nmse1) if self_aided else None
    los = np.concatenate(los); indoor = np.concatenate(indoor); gain = np.concatenate(gain)
    err1 = np.concatenate(err1) if self_aided else None

    # ---- text summary -----------------------------------------------------
    print("=" * 78)
    print(f"SELF-AIDED / PROB DIAG  ckpt={os.path.basename(args.ckpt)}  "
          f"self_aided={self_aided}  n={len(err2)}  test SNR={args.snr_val} dB")
    nmse2_db = 10 * np.log10(nmse2.mean())
    nmse1_db = 10 * np.log10(nmse1.mean()) if self_aided else None
    if self_aided:
        gain_m = err1.mean() - err2.mean()
        print(f"  LOC  refinement: round-1 MAE {err1.mean():.2f} m -> round-2 {err2.mean():.2f} m "
              f"(gain {gain_m:+.2f} m, {100*gain_m/max(err1.mean(),1e-9):+.1f}%)")
        # sensing->comms: does the fed-back position prior improve reconstruction?
        print(f"  RECON refinement: round-1 NMSE {nmse1_db:+.2f} dB -> round-2 {nmse2_db:+.2f} dB "
              f"(gain {nmse1_db - nmse2_db:+.2f} dB)")
    else:
        print(f"  RECON NMSE {nmse2_db:+.2f} dB")
    pear = float(np.corrcoef(sig_m, err2)[0, 1])
    spear = _spearman(sig_m, err2)
    print(f"  sigma vs error: Pearson {pear:+.3f}  Spearman {spear:+.3f}  "
          f"(mean sigma {sig_m.mean():.1f} m, mean err {err2.mean():.1f} m)")
    print(f"  sigma  LOS {sig_m[los].mean():6.1f}  NLOS {sig_m[~los].mean():6.1f}  |  "
          f"indoor {sig_m[indoor].mean():6.1f}  outdoor {sig_m[~indoor].mean():6.1f}")
    print("=" * 78)

    # ---- figure (one PNG, four panels) -----------------------------------
    os.makedirs(args.out_dir, exist_ok=True)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as e:
        print(f"(matplotlib unavailable, skipping figure: {e})")
    else:
        fig, ax = plt.subplots(2, 2, figsize=(11, 8))
        # A. refinement CDF
        if self_aided:
            for e, lab in [(err1, "round 1 (no prior)"), (err2, "round 2 (self-aided)")]:
                xs = np.sort(e); ys = np.linspace(0, 1, len(xs))
                ax[0, 0].plot(xs, ys, label=f"{lab}  MAE {e.mean():.1f} m")
            ax[0, 0].set_xlabel("loc error (m)"); ax[0, 0].set_ylabel("CDF")
            ax[0, 0].set_title("A. Self-aided refinement (#1)"); ax[0, 0].legend(fontsize=8)
        else:
            ax[0, 0].text(0.5, 0.5, "not self_aided\n(no round-1)", ha="center", va="center")
            ax[0, 0].set_title("A. Refinement (n/a)")
        ax[0, 0].grid(True, alpha=0.3)
        # B. calibration: sigma quantile bins vs mean error
        q = 8
        edges = np.quantile(sig_m, np.linspace(0, 1, q + 1))
        bx, by = [], []
        for i in range(q):
            m = (sig_m >= edges[i]) & (sig_m <= edges[i + 1] if i == q - 1 else sig_m < edges[i + 1])
            if m.any():
                bx.append(sig_m[m].mean()); by.append(err2[m].mean())
        lim = max(max(bx), max(by)) * 1.05
        ax[0, 1].plot([0, lim], [0, lim], "k--", alpha=0.6, label="ideal (sigma=error)")
        ax[0, 1].plot(bx, by, "o-", color="C2")
        ax[0, 1].set_xlabel("predicted sigma (m)"); ax[0, 1].set_ylabel("actual error (m)")
        ax[0, 1].set_title(f"B. Calibration (#5)  rho={spear:+.2f}")
        ax[0, 1].legend(fontsize=8); ax[0, 1].grid(True, alpha=0.3)
        # C. sigma by condition
        groups = [("LOS", sig_m[los]), ("NLOS", sig_m[~los]),
                  ("indoor", sig_m[indoor]), ("outdoor", sig_m[~indoor])]
        groups = [(n, v) for n, v in groups if len(v)]
        ax[1, 0].bar([n for n, _ in groups], [v.mean() for _, v in groups],
                     yerr=[v.std() for _, v in groups], color="C0", alpha=0.8, capsize=4)
        ax[1, 0].set_ylabel("mean predicted sigma (m)")
        ax[1, 0].set_title("C. Sigma by condition (#5)"); ax[1, 0].grid(True, alpha=0.3, axis="y")
        # D. sigma vs path gain (binned)
        qg = 8
        ge = np.quantile(gain, np.linspace(0, 1, qg + 1))
        gx, gy = [], []
        for i in range(qg):
            m = (gain >= ge[i]) & (gain <= ge[i + 1] if i == qg - 1 else gain < ge[i + 1])
            if m.any():
                gx.append(gain[m].mean()); gy.append(sig_m[m].mean())
        ax[1, 1].plot(gx, gy, "o-", color="C3")
        ax[1, 1].set_xlabel("path gain 10log10||H||^2 (dB)")
        ax[1, 1].set_ylabel("mean predicted sigma (m)")
        ax[1, 1].set_title("D. Sigma vs link-budget SNR (#5)"); ax[1, 1].grid(True, alpha=0.3)
        fig.suptitle(f"Self-aided ISAC + probabilistic loc diagnostics "
                     f"({os.path.basename(args.ckpt)})")
        fig.tight_layout()
        path = os.path.join(args.out_dir, "diag_self_aided.png")
        fig.savefig(path, dpi=150); plt.close(fig)
        print(f"figure -> {path}")

    out = dict(ckpt=args.ckpt, data_dir=args.data_dir, n=len(err2), self_aided=self_aided,
               snr_val=args.snr_val, loc_mae_m=float(err2.mean()),
               loc_mae_r1_m=float(err1.mean()) if self_aided else None,
               recon_nmse_db=float(nmse2_db),
               recon_nmse_r1_db=float(nmse1_db) if self_aided else None,
               sigma_err_pearson=pear, sigma_err_spearman=spear,
               sigma_mean_m=float(sig_m.mean()),
               sigma_los_m=float(sig_m[los].mean()) if los.any() else None,
               sigma_nlos_m=float(sig_m[~los].mean()) if (~los).any() else None,
               sigma_indoor_m=float(sig_m[indoor].mean()) if indoor.any() else None,
               sigma_outdoor_m=float(sig_m[~indoor].mean()) if (~indoor).any() else None)
    with open(os.path.join(args.out_dir, "diag_self_aided.json"), "w") as f:
        json.dump(out, f, indent=2)
    print(f"json -> {args.out_dir}/diag_self_aided.json")


if __name__ == "__main__":
    main()
