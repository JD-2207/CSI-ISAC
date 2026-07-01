"""Multi-sample re-evaluation of a TRAINED flow decoder — does the single-sample
verdict understate the generative posterior?

The main eval (exp_flow_decoder.py) scores the direct decoder with ONE seeded
posterior draw per UE. But direct mode SAMPLES p(h|z); a single random draw has
variance, so one (possibly unlucky) sample is weak evidence for a NEGATIVE. This
re-runs a SAVED checkpoint and reports, at matched overhead vs DL-MSE:
  * single-sample (seed 0)               = what the main eval reported
  * random-draw mean ± std over S draws  = the DEPLOYABLE expectation (BS picks one
                                           sample, no oracle) — the honest test
  * max over S draws                     = NON-deployable upper bound: "is the gain
                                           even IN the posterior?" (oracle headroom)
  * sample-MEAN reconstruction           = average S draws then precode; should ~ DL-MSE
                                           (the mean collapses geometry — sanity check)
If mean-of-draws > DL-MSE -> deployable generative gain the single sample missed.
If max-of-draws > DL-MSE > mean -> gain is in the posterior but needs SELECTION.
If even max <= DL-MSE -> the posterior really has no gain at this operating point
(then the negative stands, and it's noise/overhead-limited as argued).

Reads {out_dir}/flow_decoder.json (config) + {out_dir}/flow_{mode}.pt (weights).
Run from src/ in venv (GPU). GPU-light but reconstructs S times — run it AFTER any
training job frees VRAM (don't contend).
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data_feed import build_multitask_feeds
from multitask_train import nmse_per_sample
from beamforming_eval import to_antenna_freq, load_model, _read_meta_dims
from mu_mimo_eval import collect_inputs, make_noisy, sumrate_vs_snr, _to_c
from flow_decoder import FlowRefiner
from exp.exp_flow_decoder import front_end, code_range_over, unit_frob, R16_CFGS
from beamforming_baselines import etype2_r16_reconstruct


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", required=True, help="run dir with flow_decoder.json + flow_*.pt")
    ap.add_argument("--front_end", required=True)
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--n_samples", type=int, default=16, help="independent posterior draws")
    ap.add_argument("--n_eval", type=int, default=1000)
    ap.add_argument("--feedback_snr", type=float, default=10.0)
    ap.add_argument("--rate_snr", type=float, default=30.0)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    with open(os.path.join(args.out_dir, "flow_decoder.json")) as f:
        cfg = json.load(f)
    mode = cfg.get("mode", "direct")
    K = cfg["K"]
    cb = cfg.get("code_bits")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    n_rows, n_cols = _read_meta_dims(args.data_dir)

    net, fcfg = load_model(args.front_end, device)
    net.eval()
    for p in net.parameters():
        p.requires_grad_(False)
    enc_dim = fcfg.get("encoded_dim", 256)

    from torch.utils.data import DataLoader
    tr, va, te = build_multitask_feeds(args.data_dir, angular_dft=fcfg.get("angular_dft", True),
                                       use_magnitude=fcfg.get("use_magnitude", True), seed=args.seed)
    train_loader = DataLoader(tr, batch_size=64, shuffle=True, drop_last=True)
    lo, hi = (code_range_over(net, train_loader, device, args.feedback_snr)
              if cb else (None, None))

    refiner = FlowRefiner(encoded_dim=enc_dim, base=cfg["base"], ch_mult=tuple(cfg["ch_mult"]),
                          sigma0=cfg.get("sigma0", 0.005), mode=mode,
                          prior_std=cfg["prior_std"], cond_on_hbar=cfg["cond_on_hbar"]).to(device)
    sd = torch.load(os.path.join(args.out_dir, f"flow_{mode}.pt"), map_location=device)["model"]
    refiner.load_state_dict(sd)
    refiner.eval()
    n_steps = cfg.get("n_steps", 10)
    print(f"loaded {args.out_dir}/flow_{mode}.pt | base={cfg['base']} ch_mult={tuple(cfg['ch_mult'])} "
          f"| code_bits={cb} | K={K} | n_steps={n_steps} | S={args.n_samples} draws", flush=True)

    # ---- inputs (same protocol as the main eval)
    X, mag, noise, sig_p = collect_inputs(te, args.n_eval, device, True, seed=args.seed)
    noisy = make_noisy(X, noise, sig_p, args.feedback_snr).to(device)
    X_dev = X.to(device)
    af_true = to_antenna_freq(_to_c(X), True, n_rows, n_cols)
    r_perf = float(sumrate_vs_snr(af_true, af_true, K, [args.rate_snr])[0])

    def frac(h_img):                                          # h_img: (N,2,Nc,Nt) torch
        af = to_antenna_freq(_to_c(unit_frob(h_img)), True, n_rows, n_cols)
        return float(sumrate_vs_snr(af_true, af, K, [args.rate_snr])[0]) / r_perf * 100

    def nmse_db(h_img):
        return 10 * np.log10(nmse_per_sample(unit_frob(h_img), X_dev).mean().item())

    z, h_bar = front_end(net, noisy, lo, hi, cb)
    mse_pct = frac(h_bar); mse_nmse = nmse_db(h_bar)

    # ---- S independent posterior draws
    draws, draw_pcts, draw_nmse = [], [], []
    for s in range(args.n_samples):
        h = refiner.refine(h_bar, z, n_steps=n_steps, bs=64, seed=s)
        draws.append(h)
        draw_pcts.append(frac(h)); draw_nmse.append(nmse_db(h))
        print(f"  draw {s:2d}: sum-rate {draw_pcts[-1]:5.1f}%  recon NMSE {draw_nmse[-1]:+.2f} dB", flush=True)
    draw_pcts = np.array(draw_pcts)
    mean_recon = torch.stack(draws).mean(0)                   # posterior-mean reconstruction

    # ---- faithful eType-II at matched-ish overhead (context)
    af_noisy = to_antenna_freq(_to_c(noisy), True, n_rows, n_cols)
    e_best = 0.0
    for (pc, n3) in R16_CFGS:
        g, bits = etype2_r16_reconstruct(af_noisy, n_rows, n_cols, param_comb=pc, n_sb=n3)
        e_best = max(e_best, float(sumrate_vs_snr(af_true, g, K, [args.rate_snr])[0]) / r_perf * 100)

    fe_bits = "cont" if not cb else f"{enc_dim*cb}b"
    print(f"\n{'='*70}\nMULTI-SAMPLE flow eval | K={K} | front end={fe_bits} | "
          f"feedback {args.feedback_snr:.0f} dB, rate @ {args.rate_snr:.0f} dB\n{'='*70}")
    print(f"{'method':<34}{'sum-rate %':>12}{'recon NMSE':>13}")
    print(f"{'DL-MSE (front end)':<34}{mse_pct:>11.1f}%{mse_nmse:>10.2f} dB")
    print(f"{'flow single (seed 0)':<34}{draw_pcts[0]:>11.1f}%{draw_nmse[0]:>10.2f} dB")
    print(f"{'flow random-draw mean':<34}{draw_pcts.mean():>11.1f}%"
          f"{'  +/-':>6}{draw_pcts.std():.1f}")
    print(f"{'flow max over draws (oracle UB)':<34}{draw_pcts.max():>11.1f}%")
    print(f"{'flow sample-MEAN recon':<34}{frac(mean_recon):>11.1f}%{nmse_db(mean_recon):>10.2f} dB")
    print(f"{'best eType-II (context)':<34}{e_best:>11.1f}%")

    n_beat = int((draw_pcts > mse_pct).sum())
    print(f"\n{n_beat}/{args.n_samples} random draws beat DL-MSE ({mse_pct:.1f}%).")
    if draw_pcts.mean() > mse_pct + 0.3:
        print("=> DEPLOYABLE gain the single sample missed: E[random draw] > DL-MSE.")
    elif draw_pcts.max() > mse_pct + 0.3:
        print("=> gain is IN the posterior (max draw > DL-MSE) but needs SELECTION; "
              "random/mean draw does not beat MSE -> negative stands for the deployable metric.")
    else:
        print("=> even the best of S draws does not beat DL-MSE -> the posterior has no "
              "sum-rate gain at this operating point; the negative STANDS (overhead/noise-limited).")

    out = dict(out_dir=args.out_dir, code_bits=cb, K=K, n_samples=args.n_samples,
               dl_mse_pct=mse_pct, dl_mse_nmse=mse_nmse,
               draw_pcts=draw_pcts.tolist(), draw_nmse=draw_nmse,
               mean_recon_pct=frac(mean_recon), etype2_best_pct=e_best)
    with open(os.path.join(args.out_dir, "multisample_eval.json"), "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nsaved -> {args.out_dir}/multisample_eval.json")


if __name__ == "__main__":
    main()
