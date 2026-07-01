"""Sum-rate vs number of co-scheduled users K (spatial multiplexing sweep).

Answers two questions for the Munich scene:
  (1) CAPACITY: how many simultaneous single-antenna users does this 64-port gNB
      usefully serve? -> perfect-CSI sum-rate vs K + per-user rate vs K (saturation).
  (2) DOES THE eType-II >= DL ORDERING HOLD / GROW WITH K? -> each feedback method's
      sum-rate as % of perfect CSI, swept over K. If the interference-limited story is
      right, eType-II's lead over MSE-DL WIDENS with K; if DL's compression edge wins
      at scale, it NARROWS.

Reconstructions are feedback-method outputs (K-independent), built ONCE; the sweep
only regroups the same UEs into K-user co-scheduling groups. Pure numpy RZF on top of
a single DL forward pass. Reuses mu_mimo_eval / beamforming_baselines verbatim.

  mamba run -n venv python exp/sumrate_vs_k.py \
      --ckpt checkpoint/recon_mse_100k_los15.pt \
      --data_dir data/rt_munich_64ant_100000ue_los15
"""
import os
import json
import argparse

import sys
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data_feed import build_multitask_feeds
from beamforming_eval import to_antenna_freq, load_model, _read_meta_dims
from beamforming_baselines import etype2_r16_reconstruct, cs_reconstruct
from mu_mimo_eval import (collect_inputs, make_noisy, dl_af, code_range, _to_c,
                          sumrate_vs_snr)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="checkpoint/recon_mse_100k_los15.pt")
    ap.add_argument("--data_dir", default="data/rt_munich_64ant_100000ue_los15")
    ap.add_argument("--backbone", default="csinet")
    ap.add_argument("--feedback_snr", type=float, default=10.0)
    ap.add_argument("--rate_snr", type=float, default=30.0, help="transmit SNR for % of perfect")
    ap.add_argument("--lowsnr", type=float, default=10.0, help="2nd transmit SNR for context")
    ap.add_argument("--n_eval", type=int, default=4096)
    ap.add_argument("--cs_samples", type=int, default=2000)
    ap.add_argument("--cs_M", type=int, default=256); ap.add_argument("--cs_K", type=int, default=40)
    ap.add_argument("--r16_param_comb", type=int, default=8, help="8/N3=64 -> ~684b (§4c headline)")
    ap.add_argument("--r16_n3", type=int, default=64)
    ap.add_argument("--code_bits", default="4,2", help="DL post-hoc bit budgets to include")
    ap.add_argument("--k_list", default="1,2,4,8,12,16,24,32,48,64")
    ap.add_argument("--skip_cs", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out_dir", default="results/sumrate_vs_k")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    n_rows, n_cols = _read_meta_dims(args.data_dir)
    net, cfg = load_model(args.ckpt, device, backbone=args.backbone)
    angular_dft = cfg.get("angular_dft", True)
    use_mag = cfg.get("use_magnitude", True)
    enc_dim = cfg.get("encoded_dim", 256)
    cont_bits = enc_dim * 32

    _, _, te = build_multitask_feeds(args.data_dir, angular_dft=angular_dft,
                                     use_magnitude=use_mag, seed=args.seed)
    n_eval = min(args.n_eval, len(te))
    X, mag, noise, sig_p = collect_inputs(te, n_eval, device, use_mag, seed=args.seed)
    noisy = make_noisy(X, noise, sig_p, args.feedback_snr)
    print(f"device={device} | n_eval={n_eval} | feedback SNR {args.feedback_snr:.0f} dB "
          f"| gNB ports={n_rows*n_cols} | enc_dim={enc_dim} (cont={cont_bits} b)", flush=True)

    af_true = to_antenna_freq(_to_c(X), angular_dft, n_rows, n_cols)
    af_noisy = to_antenna_freq(_to_c(noisy), angular_dft, n_rows, n_cols)
    zr = code_range(net, noisy, device)

    methods = {"Perfect CSI": (af_true, None),
               "Raw noisy": (af_noisy, None)}
    methods[f"DL continuous ({cont_bits}b)"] = (
        dl_af(net, noisy, mag, device, None, zr, angular_dft, n_rows, n_cols), cont_bits)
    for b in [x for x in args.code_bits.split(",") if x not in ("", "none")]:
        methods[f"DL {b}-bit ({enc_dim*int(b)}b)"] = (
            dl_af(net, noisy, mag, device, int(b), zr, angular_dft, n_rows, n_cols),
            enc_dim * int(b))
    print("building Rel-16 eType-II ...", flush=True)
    g_r16, bits_r16 = etype2_r16_reconstruct(af_noisy, n_rows, n_cols,
                                             param_comb=args.r16_param_comb, n_sb=args.r16_n3)
    methods[f"eType-II ({bits_r16}b)"] = (g_r16, bits_r16)
    if not args.skip_cs:
        ncs = min(args.cs_samples, n_eval)
        print(f"building CS-OMP on {ncs} ...", flush=True)
        xhat, _ = cs_reconstruct(_to_c(noisy[:ncs]).reshape(ncs, -1), args.cs_M, args.cs_K,
                                 seed=args.seed)
        cs_af = to_antenna_freq(xhat.reshape(ncs, n_rows * n_cols, -1),
                                angular_dft, n_rows, n_cols)
        methods[f"CS-OMP ({2*args.cs_M*4}b)"] = (cs_af, 2 * args.cs_M * 4)

    k_list = [int(k) for k in args.k_list.split(",")]
    rate_snr, low = args.rate_snr, args.lowsnr

    # sweep: for each K, sum-rate at rate_snr (and low) per method, on matched UE subset
    curves = {m: {"sumrate_hi": [], "sumrate_lo": [], "pct_hi": []} for m in methods}
    perfect_capacity = []   # perfect-CSI sum-rate vs K (the spatial-multiplexing curve)
    perfect_peruser = []    # perfect-CSI per-user rate vs K (saturation indicator)
    print(f"\n{'K':>3} {'groups':>7} | perfect sum-rate / per-user @ {rate_snr:.0f} dB", flush=True)
    af_p = methods["Perfect CSI"][0]
    for K in k_list:
        # capacity on the FULL eval set; each method scored vs perfect on its OWN length
        # (so CS's smaller subset doesn't shrink the DL/eType-II group count at high K).
        r_perf_hi = sumrate_vs_snr(af_p, af_p, K, [rate_snr])[0]
        perfect_capacity.append(r_perf_hi)
        perfect_peruser.append(r_perf_hi / K)
        for m, (af, _b) in methods.items():
            n_m = af.shape[0]
            r_perf_m = sumrate_vs_snr(af_p[:n_m], af_p[:n_m], K, [rate_snr])[0]  # matched-subset ref
            r_hi = sumrate_vs_snr(af_p[:n_m], af, K, [rate_snr])[0]
            r_lo = sumrate_vs_snr(af_p[:n_m], af, K, [low])[0]
            curves[m]["sumrate_hi"].append(float(r_hi))
            curves[m]["sumrate_lo"].append(float(r_lo))
            curves[m]["pct_hi"].append(float(100 * r_hi / r_perf_m))
        print(f"{K:>3} {len(af_p)//K:>7} | {r_perf_hi:8.2f} / {r_perf_hi/K:6.3f} bits/s/Hz", flush=True)

    # report: % of perfect vs K
    feedbk = [m for m in methods if m not in ("Perfect CSI",)]
    print(f"\n=== sum-rate as % of perfect CSI @ {rate_snr:.0f} dB, vs K ===")
    print("K".rjust(4) + "".join(f"{m[:15]:>17}" for m in feedbk))
    for i, K in enumerate(k_list):
        print(f"{K:>4}" + "".join(f"{curves[m]['pct_hi'][i]:>16.1f}%" for m in feedbk))

    out = dict(ckpt=args.ckpt, data_dir=args.data_dir, feedback_snr=args.feedback_snr,
               rate_snr=rate_snr, lowsnr=low, n_eval=n_eval, k_list=k_list,
               bits={m: methods[m][1] for m in methods},
               perfect_capacity=[float(x) for x in perfect_capacity],
               perfect_peruser=[float(x) for x in perfect_peruser],
               curves=curves)
    with open(os.path.join(args.out_dir, "sumrate_vs_k.json"), "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nsaved -> {args.out_dir}/sumrate_vs_k.json")

    try:
        import matplotlib; matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
        ax[0].plot(k_list, perfect_capacity, "k-o", ms=4, label="sum-rate (perfect CSI)")
        ax0b = ax[0].twinx()
        ax0b.plot(k_list, perfect_peruser, "r--s", ms=3, label="per-user rate")
        ax[0].set_xlabel("co-scheduled users K"); ax[0].set_ylabel("sum-rate (bits/s/Hz)")
        ax0b.set_ylabel("per-user rate (bits/s/Hz)", color="r")
        ax[0].set_title(f"Spatial-multiplexing capacity @ {rate_snr:.0f} dB ({n_rows*n_cols} ports)")
        ax[0].grid(True, alpha=0.3)
        for m in feedbk:
            ax[1].plot(k_list, curves[m]["pct_hi"], "-o", ms=3, label=m)
        ax[1].set_xlabel("co-scheduled users K")
        ax[1].set_ylabel(f"% of perfect-CSI sum-rate @ {rate_snr:.0f} dB")
        ax[1].set_title("Feedback method vs K (does eType-II lead widen?)")
        ax[1].legend(fontsize=6); ax[1].grid(True, alpha=0.3)
        plt.tight_layout()
        p = os.path.join(args.out_dir, "sumrate_vs_k.png")
        plt.savefig(p, dpi=150); plt.close()
        print(f"figure -> {p}")
    except Exception as e:
        print(f"(matplotlib unavailable: {e})")


if __name__ == "__main__":
    main()
