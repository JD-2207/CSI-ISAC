"""Decoupled-sigma head CALIBRATION diagnostic (roadmap #5, the KEEPER).

Replaces the sigma-calibration panels (B/C/D) of the removed `diag_self_aided.py`,
with the self-aided round-1/round-2 refinement panel (A) dropped along with that
feature. Works on ANY probabilistic checkpoint (`--loc_loss nll` / `nll_decoupled`);
a plain-MSE checkpoint has no sigma and is rejected.

The decoupled-sigma head predicts, per UE, a mean position AND a per-UE aleatoric
uncertainty sigma. Its whole selling point (roadmap #5) is that sigma is CALIBRATED:
when the head reports a large sigma it really is wrong by about that much. A single
number cannot show that; these three panels do:

  B  Calibration    predicted radial sigma (m) vs actual radial error (m), binned by
                    sigma quantile, against the y=x ideal (+ Pearson / Spearman rho).
  C  sigma by cond.  mean sigma & error split by LOS/NLOS and indoor/outdoor.
  D  sigma vs gain   sigma & error against per-UE path gain 10*log10(||H||^2) = 20*log_mag.

Maps onto the TR 38.857 sec 9 Protection Level (positioning integrity): a trustworthy
per-fix sigma is what lets a served position carry an error bound.

  mamba run -n venv python exp/diag_sigma_calibration.py \
      --ckpt checkpoint/joint_best_100k.pt \
      --data_dir data/rt_munich_64ant_100000ue_los15 --snr_val 10
"""
import os
import sys
import json
import argparse

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data_feed import build_multitask_feeds, denorm_xy
from multitask_ae import MultiTaskAE
from multitask_train import add_awgn

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def _pearson(a, b):
    a = np.asarray(a, float); b = np.asarray(b, float)
    if a.std() < 1e-12 or b.std() < 1e-12:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def _spearman(a, b):
    """Spearman rho = Pearson on the ranks (no scipy dependency)."""
    ra = np.argsort(np.argsort(a))
    rb = np.argsort(np.argsort(b))
    return _pearson(ra, rb)


def load_net(ckpt, device):
    ck = torch.load(ckpt, map_location=device, weights_only=False)
    cfg = ck["cfg"]
    if not cfg.get("loc_prob", False):
        raise SystemExit(
            "checkpoint has no probabilistic head (loc_prob=False) -> no sigma to "
            "calibrate. Retrain with --loc_loss nll or nll_decoupled.")
    net = MultiTaskAE(cfg["encoded_dim"], cfg["Nc"], cfg["Nt"], backbone=cfg["backbone"],
                      loc_source=cfg.get("loc_source", "bottleneck"),
                      use_magnitude=cfg.get("use_magnitude", True),
                      code_bits=cfg.get("code_bits"),
                      loc_fourier_features=cfg.get("loc_fourier_features", 0),
                      loc_fourier_scale=cfg.get("loc_fourier_scale", 10.0),
                      loc_prob=cfg.get("loc_prob", False),
                      loc_sigma_detached=cfg.get("loc_sigma_detached", False),
                      external_prior=cfg.get("external_prior", False),
                      prior_residual=cfg.get("prior_residual", False)).to(device)
    net.load_state_dict(ck["model"]); net.eval()
    return net, cfg


@torch.no_grad()
def collect(net, feed, cfg, snr_val, device):
    """Run the test feed at a fixed eval SNR; return per-UE arrays.

    Returns dict of: err_m (radial error, m), sigma_m (predicted radial sigma, m),
    per-coord sigma_x/_y (m), los, indoor, gain_db (path gain).
    """
    use_mag = cfg.get("use_magnitude", True)
    # normalized -> meters scale per coord (denorm_xy is linear; span = d(m)/d(norm))
    lo, hi = feed.pos_norm
    span_m = (np.asarray(feed.xy_max) - np.asarray(feed.xy_min)) / (hi - lo)   # (2,)

    err_m, sig_x_m, sig_y_m, los, indoor = [], [], [], [], []
    from torch.utils.data import DataLoader
    loader = DataLoader(feed, batch_size=256)
    for batch in loader:
        ch, xy = batch[0].to(device), batch[1]
        k = 2
        mag = None
        if use_mag:
            mag = batch[k].to(device); k += 1
        flags = batch[k] if len(batch) > k else None
        x_in = add_awgn(ch, float(snr_val))
        out = net(x_in, mag)
        p = denorm_xy(out["xy"].cpu().numpy(), feed.xy_min, feed.xy_max, feed.pos_norm)
        t = denorm_xy(xy.numpy(), feed.xy_min, feed.xy_max, feed.pos_norm)
        err_m.append(np.linalg.norm(p - t, axis=1))
        # per-coord sigma: normalized logvar -> sigma_norm -> meters via span
        sig_norm = np.exp(0.5 * out["xy_logvar"].cpu().numpy())     # (B, 2)
        sig_x_m.append(sig_norm[:, 0] * span_m[0])
        sig_y_m.append(sig_norm[:, 1] * span_m[1])
        if flags is not None:
            f = flags.numpy().astype(bool)
            los.append(f[:, 0]); indoor.append(f[:, 1])
    err_m = np.concatenate(err_m)
    sig_x_m = np.concatenate(sig_x_m); sig_y_m = np.concatenate(sig_y_m)
    sigma_m = np.sqrt(sig_x_m ** 2 + sig_y_m ** 2)                  # radial predicted sigma

    # per-UE path gain (dB) = 20*log_mag, de-standardized from the feed side-info
    raw = feed.mag[feed.indices] * feed.mag_std + feed.mag_mean
    gain_db = 20.0 * raw

    d = dict(err_m=err_m, sigma_m=sigma_m, sigma_x_m=sig_x_m, sigma_y_m=sig_y_m,
             gain_db=gain_db)
    if los:
        d["los"] = np.concatenate(los); d["indoor"] = np.concatenate(indoor)
    return d


def calibration_bins(sigma_m, err_m, n_bins=10):
    """Bin UEs by predicted-sigma quantile; per bin return mean predicted sigma and
    the RMS actual error (the calibrated ideal is mean_sigma == rms_err = the y=x line)."""
    q = np.quantile(sigma_m, np.linspace(0, 1, n_bins + 1))
    q[-1] += 1e-9
    mean_sig, rms_err, centers = [], [], []
    for b in range(n_bins):
        m = (sigma_m >= q[b]) & (sigma_m < q[b + 1])
        if m.sum() < 2:
            continue
        mean_sig.append(float(sigma_m[m].mean()))
        rms_err.append(float(np.sqrt((err_m[m] ** 2).mean())))
        centers.append(0.5 * (q[b] + q[b + 1]))
    return np.array(mean_sig), np.array(rms_err), np.array(centers)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--snr_val", type=float, default=10.0, help="fixed eval SNR (dB)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--split_mode", default="random", choices=["random", "geographic"],
                    help="MUST match how the ckpt was trained")
    ap.add_argument("--out_dir", default="results/sigma_calibration")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net, cfg = load_net(args.ckpt, device)

    _, _, te = build_multitask_feeds(
        args.data_dir, angular_dft=cfg.get("angular_dft", True),
        use_magnitude=cfg.get("use_magnitude", True), seed=args.seed,
        split_mode=args.split_mode, return_flags=True)

    d = collect(net, te, cfg, args.snr_val, device)
    err, sig, gain = d["err_m"], d["sigma_m"], d["gain_db"]
    have_flags = "los" in d

    pear = _pearson(sig, err)
    spear = _spearman(sig, err)
    mean_sig, rms_err, _ = calibration_bins(sig, err)
    # calibration error: mean |mean_sigma - rms_err| across bins (meters)
    cal_err_m = float(np.mean(np.abs(mean_sig - rms_err))) if len(mean_sig) else float("nan")

    print(f"[sigma-cal] ckpt={os.path.basename(args.ckpt)}  n={len(err)}  "
          f"eval SNR={args.snr_val} dB  detached={cfg.get('loc_sigma_detached', False)}")
    print(f"[sigma-cal] loc p50={np.median(err):.2f} m  mean sigma={sig.mean():.2f} m")
    print(f"[sigma-cal] Pearson(sigma,err)={pear:.3f}  Spearman={spear:.3f}  "
          f"binned |sigma-rms_err|={cal_err_m:.2f} m")

    # ---- figure: 3 panels (B calibration, C by-condition, D vs path gain) ----------
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.6))

    # B — calibration curve
    lim = max(mean_sig.max(), rms_err.max()) * 1.1 if len(mean_sig) else 1.0
    ax[0].plot([0, lim], [0, lim], "k--", lw=1, label="ideal (y=x)")
    ax[0].plot(mean_sig, rms_err, "o-", color="#3b6", label="binned")
    ax[0].set_xlabel("predicted sigma (m)"); ax[0].set_ylabel("actual RMS error (m)")
    ax[0].set_title(f"B. Calibration\nPearson={pear:.2f} Spearman={spear:.2f}")
    ax[0].legend(); ax[0].grid(alpha=0.3)

    # C — by condition
    if have_flags:
        los, indoor = d["los"], d["indoor"]
        groups = [("LOS", los), ("NLOS", ~los), ("indoor", indoor), ("outdoor", ~indoor)]
        labels = [g[0] for g in groups]
        m_sig = [float(sig[g[1]].mean()) if g[1].sum() else 0.0 for g in groups]
        m_err = [float(np.median(err[g[1]])) if g[1].sum() else 0.0 for g in groups]
        xpos = np.arange(len(groups)); w = 0.38
        ax[1].bar(xpos - w / 2, m_sig, w, label="mean sigma", color="#3b6")
        ax[1].bar(xpos + w / 2, m_err, w, label="median error", color="#c63")
        ax[1].set_xticks(xpos); ax[1].set_xticklabels(labels)
        ax[1].set_ylabel("meters"); ax[1].set_title("C. sigma & error by condition")
        ax[1].legend(); ax[1].grid(alpha=0.3, axis="y")
    else:
        ax[1].text(0.5, 0.5, "no LOS/indoor flags\nin dataset", ha="center", va="center")
        ax[1].set_title("C. (flags unavailable)")

    # D — sigma & error vs path gain (binned by gain)
    gq = np.quantile(gain, np.linspace(0, 1, 11)); gq[-1] += 1e-9
    gc, gsig, gerr = [], [], []
    for b in range(10):
        m = (gain >= gq[b]) & (gain < gq[b + 1])
        if m.sum() < 2:
            continue
        gc.append(0.5 * (gq[b] + gq[b + 1]))
        gsig.append(float(sig[m].mean())); gerr.append(float(np.median(err[m])))
    ax[2].plot(gc, gsig, "o-", color="#3b6", label="mean sigma")
    ax[2].plot(gc, gerr, "s-", color="#c63", label="median error")
    ax[2].set_xlabel("path gain 10log10(||H||^2) (dB)"); ax[2].set_ylabel("meters")
    ax[2].set_title("D. sigma & error vs path gain"); ax[2].legend(); ax[2].grid(alpha=0.3)

    fig.tight_layout()
    png = os.path.join(args.out_dir, "diag_sigma_calibration.png")
    fig.savefig(png, dpi=130)
    print(f"figure -> {png}")

    out = dict(ckpt=args.ckpt, data_dir=args.data_dir, n=int(len(err)),
               snr_val=args.snr_val, split_mode=args.split_mode,
               loc_sigma_detached=bool(cfg.get("loc_sigma_detached", False)),
               loc_p50_m=float(np.median(err)), mean_sigma_m=float(sig.mean()),
               pearson_sigma_err=pear, spearman_sigma_err=spear,
               calibration_err_m=cal_err_m)
    if have_flags:
        for name, mask in [("los", d["los"]), ("nlos", ~d["los"]),
                           ("indoor", d["indoor"]), ("outdoor", ~d["indoor"])]:
            if mask.sum():
                out[f"{name}_median_err_m"] = float(np.median(err[mask]))
                out[f"{name}_mean_sigma_m"] = float(sig[mask].mean())
    with open(os.path.join(args.out_dir, "diag_sigma_calibration.json"), "w") as f:
        json.dump(out, f, indent=2)
    print(f"json -> {args.out_dir}/diag_sigma_calibration.json")


if __name__ == "__main__":
    main()
