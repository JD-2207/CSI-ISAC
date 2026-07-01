"""THE FIX experiment — precoding-aware (MU-MIMO sum-rate) training vs MSE-only,
both against a faithful Rel-16 eType-II, on the 10k proxy.

Motivation (Park et al., arXiv 2605.08628; see references-and-prior-art): the §4c
discovery that a faithful eType-II matches/beats MSE-DL on matched-overhead MU-MIMO
sum-rate is the predicted consequence of an MSE objective — it yields centroid-like
reconstructions that collapse the inter-user geometry RZF nulling needs. This script
tests whether training the SAME CsiNet+ backbone with the geometry-preserving
`mu_mimo_rate_loss` (multitask_train.py) closes/reverses that gap, WITHOUT changing
data scale (10k) or architecture — i.e. isolating the training-objective lever.

Two recon models are trained identically except the loss:
  * DL-MSE  : beam_loss_weight=0          (NMSE only — the §4c baseline objective)
  * DL-beam : beam_loss_weight=W          (NMSE + precoding-aware sum-rate gap)
Both are evaluated FINAL-EPOCH on the SAME test split + SAME noisy feedback
realization, at full codeword and post-hoc-quantized (matched-bit) budgets, against
Perfect / Raw / faithful eType-II, by MU-MIMO RZF sum-rate (% of perfect CSI).

Run from src/ in venv (GPU):
  mamba run -n venv python exp/exp_beam_loss.py --epochs 100 --beam_weight 1.0
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from multitask_train import train_multitask
from beamforming_eval import to_antenna_freq, _read_meta_dims
from beamforming_baselines import etype2_r16_reconstruct
from mu_mimo_eval import collect_inputs, make_noisy, sumrate_vs_snr, _to_c, dl_af, code_range

# faithful Rel-16 eType-II (param_comb, N3): a low-bit and the strong high-bit point
R16_CFGS = [(6, 19), (8, 64)]


def train_one(data_dir, save_path, beam_w, epochs, seed, beam_snr_db, beam_K, beam_sc_stride):
    print(f"\n{'='*70}\nTRAIN {'DL-beam (w=%.2g)' % beam_w if beam_w else 'DL-MSE (baseline)'} "
          f"-> {save_path}\n{'='*70}", flush=True)
    return train_multitask(
        data_dir=data_dir, task="recon", encoded_dim=256, epochs=epochs,
        batch_size=32, warmup_epochs=0, lr=1e-3, backbone="csinet",
        snr_model="uniform", snr_train=(0.0, 20.0), snr_val=10.0,
        use_magnitude=True, angular_dft=True, seed=seed, save_path=save_path,
        weighting="fixed", beam_loss_weight=beam_w, beam_snr_db=beam_snr_db,
        beam_K=beam_K, beam_sc_stride=beam_sc_stride)


def eval_mu_mimo(nets, te, device, feedback_snr, rate_snr, K, n_eval, seed, n_rows, n_cols,
                 code_bits_list):
    """Return (perfect_rate, rows{label: (rate, frac)}) on one shared noisy realization."""
    X, mag, noise, sig_p = collect_inputs(te, n_eval, device, True, seed=seed)
    noisy = make_noisy(X, noise, sig_p, feedback_snr)
    af_true = to_antenna_freq(_to_c(X), True, n_rows, n_cols)
    af_noisy = to_antenna_freq(_to_c(noisy), True, n_rows, n_cols)
    r_perf = float(sumrate_vs_snr(af_true, af_true, K, [rate_snr])[0])

    def frac(af):
        r = float(sumrate_vs_snr(af_true, af, K, [rate_snr])[0])
        return r, r / r_perf

    rows = {"Perfect CSI": (r_perf, 1.0), "Raw noisy (uncompr.)": frac(af_noisy)}
    for name, net in nets.items():
        zr = code_range(net, noisy, device)
        for cb in code_bits_list:
            bits = 256 * (cb if cb else 32)
            af = dl_af(net, noisy, mag, device, cb, zr, True, n_rows, n_cols)
            tag = f"{name} cont" if cb is None else f"{name} {cb}b ({bits}b)"
            rows[tag] = frac(af)
    for (pc, n3) in R16_CFGS:
        g, bits = etype2_r16_reconstruct(af_noisy, n_rows, n_cols, param_comb=pc, n_sb=n3)
        rows[f"eType-II pc{pc}/N3{n3} ({int(bits)}b)"] = frac(g)
    return r_perf, rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="data/rt_munich_64ant_10000ue_los15")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--beam_weight", type=float, default=1.0)
    ap.add_argument("--beam_snr_db", type=float, default=20.0)
    ap.add_argument("--beam_K", type=int, default=4)
    ap.add_argument("--beam_sc_stride", type=int, default=8)
    ap.add_argument("--feedback_snr", type=float, default=10.0)
    ap.add_argument("--rate_snr", type=float, default=30.0)
    ap.add_argument("--K", type=int, default=4)
    ap.add_argument("--n_eval", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out_dir", default="results/beam_loss/10k_los15")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    n_rows, n_cols = _read_meta_dims(args.data_dir)

    res_mse = train_one(args.data_dir, os.path.join(args.out_dir, "dl_mse.pt"), 0.0,
                        args.epochs, args.seed, args.beam_snr_db, args.beam_K, args.beam_sc_stride)
    res_beam = train_one(args.data_dir, os.path.join(args.out_dir, "dl_beam.pt"), args.beam_weight,
                         args.epochs, args.seed, args.beam_snr_db, args.beam_K, args.beam_sc_stride)
    # both share the same seed -> identical test split; evaluate final-epoch nets head-to-head
    te = res_mse["feeds"][2]
    nets = {"DL-MSE": res_mse["net"].eval(), "DL-beam": res_beam["net"].eval()}

    r_perf, rows = eval_mu_mimo(nets, te, device, args.feedback_snr, args.rate_snr, args.K,
                                args.n_eval, args.seed, n_rows, n_cols, code_bits_list=[None, 4, 2])

    print(f"\n{'='*70}\nMU-MIMO RZF sum-rate, K={args.K}, feedback {args.feedback_snr:.0f} dB, "
          f"rate @ {args.rate_snr:.0f} dB  (perfect = {r_perf:.3f} b/s/Hz)\n{'='*70}")
    print(f"{'method':<30}{'sum-rate':>10}{'% perfect':>11}")
    for k, (r, fr) in rows.items():
        print(f"{k:<30}{r:>10.3f}{100*fr:>10.1f}%")

    # the headline contrast: DL-beam vs DL-MSE vs the strong eType-II, full codeword
    dl_mse = rows["DL-MSE cont"][1] * 100
    dl_beam = rows["DL-beam cont"][1] * 100
    e_strong = max(v[1] for k, v in rows.items() if k.startswith("eType-II")) * 100
    print(f"\nFULL-CODEWORD: DL-MSE {dl_mse:.1f}%  ->  DL-beam {dl_beam:.1f}%  "
          f"(Δ {dl_beam-dl_mse:+.1f} pp);  best eType-II {e_strong:.1f}%")
    verdict = ("DL-beam now BEATS eType-II" if dl_beam > e_strong else
               "DL-beam closes the gap but eType-II still ahead" if dl_beam > dl_mse else
               "beam loss did NOT help")
    print(f"VERDICT: {verdict}")

    out = dict(data_dir=args.data_dir, epochs=args.epochs, beam_weight=args.beam_weight,
               beam_snr_db=args.beam_snr_db, feedback_snr=args.feedback_snr,
               rate_snr=args.rate_snr, K=args.K, n_eval=args.n_eval, perfect=r_perf,
               test_nmse_db={"DL-MSE": res_mse["test"]["nmse_db"],
                             "DL-beam": res_beam["test"]["nmse_db"]},
               rows={k: {"sumrate": r, "frac": fr} for k, (r, fr) in rows.items()})
    with open(os.path.join(args.out_dir, "beam_loss.json"), "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nsaved -> {args.out_dir}/beam_loss.json")


if __name__ == "__main__":
    main()
