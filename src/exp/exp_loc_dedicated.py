"""Bit 6c — dedicated-TRP vs codeword DIRECT POSITIONING ("price of free positioning").

Three loc-only arms, same data/split/loc-head, differing ONLY in the loc INPUT:
  A (codeword)          loc_source="bottleneck", code_bits=N -> position from the
                        N*encoded_dim-bit compressed CSI codeword the UE already feeds back for
                        comms = ZERO incremental positioning RS (the thesis core).
  B (full_channel)      loc_source="channel" -> raw MLP on the FULL ~8192-dim channel. KEPT as a
                        documented CONTRAST: it has NO conv prior, so if it loses to A that is the
                        MLP's weakness on high-dim CSI, NOT less information. This is NOT a valid
                        upper bound -- arm C is.
  C (full_channel_conv) loc_source="channel_conv" -> the FULL channel through a conv front-end
                        MIRRORING the encoder's conv stack but SKIPPING the lossy bottleneck +
                        quantization = the SPEC-FAITHFUL dedicated full-CIR direct-AI-positioning
                        UPPER BOUND (TR 38.843 sec 6.4.1 model input = CIR "TRP0..N-1 -> model ->
                        location"; sec 6.4.2.4 model-input-size = hold the model, vary the input).
                        Gives the loc head the SAME conv inductive bias as the codeword arm,
                        isolating INFORMATION as the only variable. In deployment needs dedicated
                        UL-SRS or prohibitive full-channel feedback.

All task="loc" (recon does not confound). Gap A->C = the loc-accuracy cost of compression =
the price of zero-RS positioning. Reports horizontal-error CDF p50/67/80/90 (TR 38.843 sec 6.4.1).
Pass --loc_fourier_features >0 to add a random Fourier lift on all arms; split_mode defaults to
GEOGRAPHIC = the honest loc-generalization test.

  mamba run -n venv python exp/exp_loc_dedicated.py \
      --data_dir data/rt_munich_64ant_10000ue_los15 --epochs 120
"""
import os
import sys
import json
import argparse

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from multitask_train import train_multitask


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="data/rt_munich_64ant_10000ue_los15")
    ap.add_argument("--epochs", type=int, default=120)
    ap.add_argument("--encoded_dim", type=int, default=256)
    ap.add_argument("--code_bits", type=int, default=4,
                    help="codeword arm feedback bits/element (B arm ignores it)")
    ap.add_argument("--loc_fourier_features", type=int, default=0,
                    help="random Fourier features for the loc head (both arms); helps the MLP "
                         "fit the non-smooth CSI->position map. 0 = plain MLP")
    ap.add_argument("--split_mode", default="geographic", choices=["random", "geographic"],
                    help="geographic = honest loc generalization (recommended); random = optimistic")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out_dir", default="results/loc_dedicated")
    ap.add_argument("--ckpt_dir", default="checkpoint/loc_dedicated")
    ap.add_argument("--smoke", action="store_true", help="2 epochs (CPU/GPU pipeline check)")
    args = ap.parse_args()
    if args.smoke:
        args.epochs = 2
    os.makedirs(args.out_dir, exist_ok=True)
    os.makedirs(args.ckpt_dir, exist_ok=True)

    arms = [
        ("codeword",          dict(loc_source="bottleneck",   code_bits=args.code_bits)),
        ("full_channel",      dict(loc_source="channel",      code_bits=None)),
        ("full_channel_conv", dict(loc_source="channel_conv", code_bits=None)),
    ]
    rs = {"codeword": f"zero incremental ({args.encoded_dim*args.code_bits}b codeword, reuses CSI feedback)",
          "full_channel": "dedicated UL-SRS / full-channel feedback (raw MLP, NOT a valid upper bound)",
          "full_channel_conv": "dedicated UL-SRS / full-CIR, conv model (spec-faithful upper bound)"}

    rows = {}
    for name, kw in arms:
        sp = os.path.join(args.ckpt_dir, f"{name}.pt")
        print(f"\n==== training arm {name} ({kw}) -> {sp} ====", flush=True)
        res = train_multitask(args.data_dir, task="loc", encoded_dim=args.encoded_dim,
                              epochs=args.epochs, split_mode=args.split_mode, seed=args.seed,
                              loc_fourier_features=args.loc_fourier_features, save_path=sp, **kw)
        t = res["test"]
        rows[name] = dict(loc_mae_m=t["loc_mae_m"], p50=t["loc_p50_m"], p67=t["loc_p67_m"],
                          p80=t["loc_p80_m"], p90=t["loc_p90_m"], rs=rs[name])

    # --- report (TR 38.843 sec 6.4.1 horizontal-error CDF) ------------------------------
    print(f"\n=== Dedicated-TRP vs codeword positioning (TR 38.843 sec 6.4.1 CDF) "
          f"| split={args.split_mode} | n_eval per ckpt ===")
    print(f"{'arm':<14}{'MAE':>7}{'p50':>7}{'p67':>7}{'p80':>7}{'p90':>7}  positioning RS")
    for k, r in rows.items():
        print(f"{k:<14}{r['loc_mae_m']:>7.1f}{r['p50']:>7.1f}{r['p67']:>7.1f}"
              f"{r['p80']:>7.1f}{r['p90']:>7.1f}  {r['rs']}")
    if "codeword" in rows and "full_channel_conv" in rows:
        a, b = rows["codeword"], rows["full_channel_conv"]
        print(f"\nprice of free positioning (codeword - full_channel_conv): "
              f"p50 {a['p50']-b['p50']:+.1f} m | p90 {a['p90']-b['p90']:+.1f} m")
        print("  full_channel_conv = SPEC-FAITHFUL upper bound (full CIR + conv prior, needs "
              "dedicated RS); codeword = zero-RS. Small gap => compression costs little for "
              "positioning (free ISAC ~ free lunch). (full_channel raw-MLP shown as contrast only.)")

    out = dict(data_dir=args.data_dir, split_mode=args.split_mode, epochs=args.epochs,
               code_bits=args.code_bits, loc_fourier_features=args.loc_fourier_features, rows=rows)
    p = os.path.join(args.out_dir, "loc_dedicated_results.json")
    with open(p, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nsaved -> {p}")


if __name__ == "__main__":
    main()
