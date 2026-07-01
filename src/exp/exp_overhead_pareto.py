"""#4 Feedback-overhead Pareto sweep (build-only; launch once the GPU frees).

Sweeps the CSI-feedback bit budget = `encoded_dim * code_bits` and, for each
operating point, trains one MultiTaskAE and collects the three deliverable
metrics on the held-out test set:

  - reconstruction NMSE (dB)            -- Head A fidelity
  - localization MAE (m)                -- Head B (ISAC) accuracy
  - MU-MIMO RZF sum-rate (bits/s/Hz)    -- the downstream beamforming payoff,
                                           via the same path as mu_mimo_eval.py

It then draws ONE figure (three panels sharing the overhead x-axis) so the
overhead-vs-{recon, rate, loc} trade-off is readable at a glance.

Why this sweep is mostly bits-vs-{recon, rate}: eta (= encoded_dim) and the
post-quantization bit budget set the codeword size, which the *reconstruction*
and hence the beamforming sum-rate ride on directly. Localization reads the same
codeword but is decoupled (see localization-analysis / thesis-roadmap): loc MAE
is dominated by the NLOS CSI->position ambiguity, not the bit budget, so it is
plotted as a near-flat reference rather than the headline Pareto curve.

Each point trains a model, so this is a GPU job -- it is intentionally NOT run
here. A ready-to-launch command is at the bottom of this file.

  python exp/exp_overhead_pareto.py \
      --data_dir data/rt_munich_64ant_100000ue_los15 \
      --encoded_dims 256 --code_bits 2,3,4,6 --epochs 80
"""

import argparse
import json
import os
import sys
import time

import numpy as np
import torch

# run from src/ so the flat-module imports resolve (mirrors the other exp/ scripts)
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from multitask_train import train_multitask
from beamforming_eval import to_antenna_freq, _read_meta_dims
from mu_mimo_eval import collect_inputs, make_noisy, sumrate_vs_snr, _to_c


@torch.no_grad()
def _net_af(net, noisy, mag, device, angular_dft, n_rows, n_cols, bs=256):
    """Antenna-freq reconstruction through the TRAINED forward path, so the
    model's own (sigmoid+STE) codeword quantizer is applied exactly as trained."""
    net.eval()
    recon = []
    for i in range(0, len(noisy), bs):
        x = noisy[i:i + bs].to(device)
        m = mag[i:i + bs].to(device) if net.use_magnitude else None
        recon.append(_to_c(net(x, m)["csi"]))
    return to_antenna_freq(np.concatenate(recon), angular_dft, n_rows, n_cols)


def sumrate_at(net, feed, device, cfg, data_dir, K, feedback_snr, rate_snr,
               n_eval, seed):
    """Mean MU-MIMO RZF sum-rate (bits/s/Hz) at `rate_snr`, DL recon vs perfect."""
    angular_dft = cfg.get("angular_dft", True)
    use_mag = cfg.get("use_magnitude", True)
    n_rows, n_cols = _read_meta_dims(data_dir)
    n_eval = min(n_eval, len(feed))
    X, mag, noise, sig_p = collect_inputs(feed, n_eval, device, use_mag, seed=seed)
    noisy = make_noisy(X, noise, sig_p, feedback_snr)
    af_true = to_antenna_freq(_to_c(X), angular_dft, n_rows, n_cols)
    af_hat = _net_af(net, noisy, mag, device, angular_dft, n_rows, n_cols)
    r_dl = sumrate_vs_snr(af_true, af_hat, K, [rate_snr])[0]
    r_perf = sumrate_vs_snr(af_true, af_true, K, [rate_snr])[0]
    return float(r_dl), float(r_perf)


def run_sweep(data_dir, encoded_dims, code_bits_list, epochs, K, feedback_snr,
              rate_snr, n_eval, seed, out_dir, train_kw):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(out_dir, exist_ok=True)
    points = []
    t0 = time.time()
    for ed in encoded_dims:
        for cb in code_bits_list:
            bits = None if cb is None else int(cb)
            overhead = ed * (bits if bits is not None else 32)  # continuous -> float32 ref
            tag = f"ed{ed}_cb{cb if cb is not None else 'cont'}"
            ckpt = os.path.join(out_dir, f"pareto_{tag}.pt")
            print(f"\n=== [{tag}] encoded_dim={ed} code_bits={cb} "
                  f"overhead={overhead} bits ===", flush=True)
            res = train_multitask(data_dir, encoded_dim=ed, epochs=epochs,
                                  code_bits=bits, save_path=ckpt, seed=seed,
                                  **train_kw)
            net, test, (tr, va, te) = res["net"], res["test"], res["feeds"]
            r_dl, r_perf = sumrate_at(net, te, device, res.get("cfg", {}) or
                                      dict(angular_dft=train_kw.get("angular_dft", True),
                                           use_magnitude=train_kw.get("use_magnitude", True)),
                                      data_dir, K, feedback_snr, rate_snr, n_eval, seed)
            pt = dict(tag=tag, encoded_dim=ed, code_bits=cb, overhead_bits=overhead,
                      nmse_db=test["nmse_db"], loc_mae_m=test["loc_mae_m"],
                      sumrate=r_dl, sumrate_perfect=r_perf,
                      sumrate_frac=r_dl / r_perf if r_perf else float("nan"))
            points.append(pt)
            print(f"[{tag}] NMSE {pt['nmse_db']:.2f} dB | loc {pt['loc_mae_m']:.1f} m | "
                  f"sum-rate {r_dl:.2f}/{r_perf:.2f} ({100*pt['sumrate_frac']:.0f}%) "
                  f"@ {rate_snr:.0f} dB", flush=True)

    out = dict(data_dir=data_dir, K=K, feedback_snr=feedback_snr, rate_snr=rate_snr,
               n_eval=n_eval, elapsed_s=time.time() - t0, points=points)
    with open(os.path.join(out_dir, "overhead_pareto.json"), "w") as f:
        json.dump(out, f, indent=2)
    _plot(points, rate_snr, K, out_dir)
    print(f"\nsaved -> {out_dir}/overhead_pareto.json")
    return out


def _plot(points, rate_snr, K, out_dir):
    """ONE figure, three panels sharing the overhead (bits) x-axis."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as e:
        print(f"(matplotlib unavailable, skipping figure: {e})")
        return
    pts = sorted(points, key=lambda p: p["overhead_bits"])
    x = [p["overhead_bits"] for p in pts]
    fig, ax = plt.subplots(1, 3, figsize=(13, 4.0))
    ax[0].plot(x, [p["nmse_db"] for p in pts], "-o", color="C0")
    ax[0].set_ylabel("recon NMSE (dB)"); ax[0].set_title("Reconstruction")
    ax[1].plot(x, [p["sumrate"] for p in pts], "-o", color="C2", label="DL recon")
    ax[1].plot(x, [p["sumrate_perfect"] for p in pts], "k--", label="perfect CSI")
    ax[1].set_ylabel(f"sum-rate K={K} (bits/s/Hz)")
    ax[1].set_title(f"MU-MIMO RZF @ {rate_snr:.0f} dB"); ax[1].legend(fontsize=8)
    ax[2].plot(x, [p["loc_mae_m"] for p in pts], "-o", color="C3")
    ax[2].set_ylabel("loc MAE (m)"); ax[2].set_title("Localization (decoupled)")
    for a in ax:
        a.set_xlabel("feedback overhead (bits/UE)")
        a.grid(True, alpha=0.3)
    fig.suptitle("Feedback-overhead Pareto: bits vs {recon, rate, loc}")
    fig.tight_layout()
    path = os.path.join(out_dir, "overhead_pareto.png")
    fig.savefig(path, dpi=150); plt.close(fig)
    print(f"figure -> {path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="data/rt_munich_64ant_100000ue_los15")
    ap.add_argument("--encoded_dims", default="256",
                    help="comma list of bottleneck dims (eta=1/(2NcNt/dim)), e.g. 128,256,512")
    ap.add_argument("--code_bits", default="2,3,4,6",
                    help="comma list of bits/element; 'none'=continuous (float32 ref)")
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--batch_size", type=int, default=200)
    ap.add_argument("--backbone", default="csinet", choices=["csinet", "transformer", "swin"])
    ap.add_argument("--task", default="joint", choices=["joint", "recon", "loc"])
    ap.add_argument("--training_schedule", default="joint", choices=["joint", "staged"])
    ap.add_argument("--K", type=int, default=4, help="co-scheduled MU-MIMO users")
    ap.add_argument("--feedback_snr", type=float, default=10.0)
    ap.add_argument("--rate_snr", type=float, default=20.0,
                    help="transmit SNR (dB) at which sum-rate is reported")
    ap.add_argument("--n_eval", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out_dir", default="results/overhead_pareto")
    args = ap.parse_args()

    encoded_dims = [int(x) for x in args.encoded_dims.split(",") if x]
    code_bits_list = [None if x in ("none", "") else int(x)
                      for x in args.code_bits.split(",")]
    train_kw = dict(batch_size=args.batch_size, backbone=args.backbone, task=args.task,
                    training_schedule=args.training_schedule, verbose=True)
    run_sweep(args.data_dir, encoded_dims, code_bits_list, args.epochs, args.K,
              args.feedback_snr, args.rate_snr, args.n_eval, args.seed,
              args.out_dir, train_kw)


if __name__ == "__main__":
    main()
