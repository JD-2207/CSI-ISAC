"""Bit 5 — Option-1b (precoding-matrix) vs Option-2b (explicit-channel) CSI feedback.

Recon-only A/B that isolates the REPRESENTATION effect (TR 38.843 sec 7.1.2 / sec 6.2.2.19
"precoding matrix > explicit channel"), scored with the sec 6.2.1 KPI stack. Each arm is a
(csi_repr, recon_loss) pair trained at the SAME bit budget; all are scored against the SAME
TRUE EXPLICIT channel, so the question is purely "which feedback hands the gNB the better
precoder?".

Default arms:
  explicit:nmse   = the current model (Option 2b, explicit channel, NMSE)         [baseline]
  precoding:sgcs  = the faithful Option-1b autoencoder (precoding target + SGCS)   [the move]
  precoding:nmse  = precoding target with NMSE loss (isolates target vs loss)      [control]

Metrics per arm @ rate_snr (scored vs true explicit channel, matched feedback bits):
  * SGCS  -- per-subcarrier precoder-direction accuracy (sec 6.2.1 intermediate KPI)
  * NMSE  -- scale-invariant, reported for context (sec4c: NMSE !-> sum-rate)
  * MU-MIMO RZF per-user SE: mean + cell-edge(5%) + CDF (sec 6.2.1 eventual-PROXY; NOT UPT)
A faithful Rel-16 eType-II is the named benchmark; Perfect CSI is the ceiling.

HONEST EXPECTATION (rank-1): at n_rx=1 the precoding rep differs from explicit by only ~4-15%
(comms direction identical, SGCS=1) so the A/B effect is expected to be SMALL here -- the real
payoff is a rank>1 follow-up (Tier 4). Start on the 10k proxy (fast), CONFIRM on 100k.

  mamba run -n venv python exp/exp_csi_repr.py \
      --data_dir data/rt_munich_64ant_10000ue --epochs 80 --code_bits 4
"""
import os
import sys
import json
import argparse

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data_feed import build_multitask_feeds
from multitask_train import train_multitask
from multitask_ae import count_params, count_macs
from beamforming_eval import to_antenna_freq, _read_meta_dims
from beamforming_baselines import etype2_r16_reconstruct
from mu_mimo_eval import sgcs_nmse, peruser_se_stats, _to_c
from phy_upt import upt_stats          # TR 38.843 sec 6.2.1 EVENTUAL KPI (UPT) — link-to-system

# TR 38.843 sec 6.2.1 generalization-case label for the split (cheap reporting axis)
_CASE = {"random": "Case 1 (train/test same scenario)",
         "geographic": "Case 2 (held-out region, train/test mismatch)"}


@torch.no_grad()
def collect_af(net, feed, n_eval, feedback_snr, use_mag, device, seed,
               n_rows, n_cols, angular_dft, clean=False):
    """Antenna-frequency reconstruction (or clean channel if clean=True) for the first
    n_eval UEs. Feedback noise is added in the feed's own (normalized) rep space, matching
    how each arm was trained (denoising AE); the fixed seed makes arms directly comparable."""
    sub = Subset(feed, range(min(n_eval, len(feed))))
    loader = DataLoader(sub, batch_size=256)
    g = torch.Generator().manual_seed(seed)
    out = []
    for batch in loader:
        ch = batch[0]
        if clean:
            out.append(_to_c(ch)); continue
        mag = batch[2].to(device) if use_mag else None
        noise = torch.randn(ch.shape, generator=g)
        sig_p = (ch ** 2).sum(dim=(1, 2, 3), keepdim=True) / (ch.shape[2] * ch.shape[3])
        x = (ch + noise * torch.sqrt(sig_p / (10 ** (feedback_snr / 10.0)) / 2.0)).to(device)
        out.append(_to_c(net(x, mag)["csi"]))
    Hc = np.concatenate(out)
    return to_antenna_freq(Hc, angular_dft, n_rows, n_cols)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="data/rt_munich_64ant_10000ue")
    ap.add_argument("--arms", default="explicit:nmse,precoding:sgcs,precoding:nmse",
                    help="comma list of csi_repr:recon_loss arms to train + compare")
    ap.add_argument("--encoded_dim", type=int, default=256)
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--code_bits", type=int, default=None,
                    help="matched feedback budget (bits/element, trained STE). None=continuous")
    ap.add_argument("--feedback_snr", type=float, default=10.0)
    ap.add_argument("--rate_snr", type=float, default=30.0)
    ap.add_argument("--K", type=int, default=8, help="co-scheduled users (Munich useful ~8-16)")
    ap.add_argument("--n_eval", type=int, default=4096)
    ap.add_argument("--r16_param_comb", type=int, default=6)
    ap.add_argument("--r16_n3", type=int, default=19)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--split_mode", default="random", choices=["random", "geographic"])
    ap.add_argument("--upt_load", type=float, default=0.5,
                    help="FTP-1 offered cell load for the UPT eventual-KPI (TR 38.843 sec 6.2.1); "
                         "<1 keeps UPT meaningful (full buffer collapses UPT to served rate).")
    ap.add_argument("--upt_bw_hz", type=float, default=100e6, help="served bandwidth for UPT [Hz]")
    ap.add_argument("--no_upt", action="store_true",
                    help="skip the FTP-1 UPT eventual KPI (keep only the full-buffer SE proxy)")
    ap.add_argument("--out_dir", default="results/csi_repr")
    ap.add_argument("--ckpt_dir", default="checkpoint/csi_repr")
    ap.add_argument("--smoke", action="store_true", help="2 epochs + tiny eval (CPU pipeline check)")
    args = ap.parse_args()
    if args.smoke:
        args.epochs, args.n_eval = 2, 256

    os.makedirs(args.out_dir, exist_ok=True)
    os.makedirs(args.ckpt_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    n_rows, n_cols = _read_meta_dims(args.data_dir)
    arms = [tuple(a.split(":")) for a in args.arms.split(",")]
    dl_bits = args.encoded_dim * (args.code_bits if args.code_bits else 32)
    print(f"device={device} | arms={arms} | bits/arm={dl_bits} | K={args.K} | "
          f"feedback {args.feedback_snr:.0f} dB | rate@{args.rate_snr:.0f} dB | split={args.split_mode}",
          flush=True)

    # --- train each arm (recon-only; identical encoder/bit-budget => controlled A/B) ----
    nets = {}
    for rep, loss in arms:
        name = f"{rep}:{loss}"
        save_path = os.path.join(args.ckpt_dir, f"{rep}_{loss}.pt")
        print(f"\n==== training arm {name} -> {save_path} ====", flush=True)
        res = train_multitask(
            args.data_dir, encoded_dim=args.encoded_dim, epochs=args.epochs,
            batch_size=args.batch_size, lr=args.lr, task="recon",
            csi_repr=rep, recon_loss=loss, code_bits=args.code_bits,
            split_mode=args.split_mode, seed=args.seed, save_path=save_path,
            snr_val=args.feedback_snr)
        nets[name] = res["net"].eval()
    use_mag = True   # train_multitask default; loc head present but unused in recon task

    # --- TRUE explicit channel (the common scoring reference) ---------------------------
    _, _, te_true = build_multitask_feeds(args.data_dir, seed=args.seed,
                                          split_mode=args.split_mode, csi_repr="explicit")
    n_eval = min(args.n_eval, len(te_true))
    true_af = collect_af(None, te_true, n_eval, 0, use_mag, device, args.seed,
                         n_rows, n_cols, True, clean=True)
    perf_mean, perf_edge, perf_cdf, _ = peruser_se_stats(true_af, true_af, args.K, args.rate_snr)

    # EVENTUAL KPI: FTP-1 User-Perceived Throughput (link-to-system, NOT the full-buffer SE proxy).
    # `ref` = the Perfect-CSI UPT row -> relative avg/5%-edge UPT so recon quality propagates through
    # interference-coupled RZF + traffic dynamics (TR 38.843 sec 6.2.1 average/5%-ile/CDF of UPT).
    do_upt = not args.no_upt
    def _upt_block(rec_af, ref=None):
        if not do_upt:
            return {}
        # share the Perfect-CSI mean goodput as the offered-load reference so all methods see the
        # SAME FTP-1 arrival process -> worse recon -> lower UPT via queue buildup (not via lambda).
        ref_gp = ref.get("upt_mean_gp") if ref else None
        u = upt_stats(true_af, rec_af, args.K, args.rate_snr, bandwidth_hz=args.upt_bw_hz,
                      offered_load=args.upt_load, seed=args.seed, ref_goodput_bps_hz=ref_gp)
        blk = dict(upt_avg_mbps=u["avg_mbps"], upt_p5_mbps=u["p5_mbps"], upt_p50_mbps=u["p50_mbps"],
                   upt_mean_gp=u["mean_goodput_bps_hz"])
        if ref and ref.get("upt_avg_mbps"):
            blk["upt_avg_pct"] = 100.0 * u["avg_mbps"] / ref["upt_avg_mbps"]
            blk["upt_edge_pct"] = (100.0 * u["p5_mbps"] / ref["upt_p5_mbps"]
                                   if ref.get("upt_p5_mbps") else None)
        else:
            blk["upt_avg_pct"], blk["upt_edge_pct"] = 100.0, 100.0
        return blk

    rows = {"Perfect CSI": dict(bits=None, sgcs=1.0, nmse_db=None,
                                se_mean=perf_mean, se_mean_pct=100.0,
                                se_edge=perf_edge, se_edge_pct=100.0,
                                se_cdf=perf_cdf, overhead_red_pct=None,
                                **_upt_block(true_af))}

    # --- each arm: reconstruct from its own rep, score vs the true explicit channel -----
    for rep, loss in arms:
        name = f"{rep}:{loss}"
        _, _, te_arm = build_multitask_feeds(args.data_dir, seed=args.seed,
                                             split_mode=args.split_mode, csi_repr=rep)
        rec_af = collect_af(nets[name], te_arm, n_eval, args.feedback_snr, use_mag, device,
                            args.seed, n_rows, n_cols, True)
        sg, nm = sgcs_nmse(true_af, rec_af)
        m, e, cdf, _ = peruser_se_stats(true_af, rec_af, args.K, args.rate_snr)
        rows[name] = dict(bits=dl_bits, sgcs=sg, nmse_db=nm, se_mean=m,
                          se_mean_pct=100 * m / perf_mean, se_edge=e,
                          se_edge_pct=100 * e / perf_edge, se_cdf=cdf,
                          **_upt_block(rec_af, rows["Perfect CSI"]))

    # --- faithful Rel-16 eType-II benchmark (on the noisy true channel) -----------------
    g = np.random.default_rng(args.seed)
    sig = (np.abs(true_af) ** 2).mean(axis=(1, 2), keepdims=True)
    # build noisy raw in antenna-freq directly (eType-II consumes antenna-freq)
    noise = (g.standard_normal(true_af.shape) + 1j * g.standard_normal(true_af.shape)) * np.sqrt(
        sig / (10 ** (args.feedback_snr / 10.0)) / 2.0)
    af_noisy = true_af + noise
    g_r16, bits_r16 = etype2_r16_reconstruct(af_noisy, n_rows, n_cols,
                                             param_comb=args.r16_param_comb, n_sb=args.r16_n3)
    sg, nm = sgcs_nmse(true_af, g_r16)
    m, e, cdf, _ = peruser_se_stats(true_af, g_r16, args.K, args.rate_snr)
    rows["Rel-16 eType-II"] = dict(bits=int(bits_r16), sgcs=sg, nmse_db=nm, se_mean=m,
                                   se_mean_pct=100 * m / perf_mean, se_edge=e,
                                   se_edge_pct=100 * e / perf_edge, se_cdf=cdf,
                                   **_upt_block(g_r16, rows["Perfect CSI"]))

    # overhead-reduction % vs the eType-II benchmark (sec 6.2.2.19); + complexity (sec 6.1
    # real-value params, separated CSI-generation(encoder) vs reconstruction(decoder)).
    b_ref = rows["Rel-16 eType-II"]["bits"]
    for k, r in rows.items():
        r["overhead_red_pct"] = (100 * (1 - r["bits"] / b_ref)
                                 if (r.get("bits") and b_ref) else None)
    _net0 = nets[f"{arms[0][0]}:{arms[0][1]}"]   # identical architecture across arms
    Nc, Nt = te_true.channel.shape[1], te_true.channel.shape[2]
    _x = torch.zeros(1, 2, Nc, Nt, device=device)
    _z = torch.zeros(1, args.encoded_dim, device=device)
    enc_macs, dec_macs = count_macs(_net0.encoder, _x), count_macs(_net0.decoder, _z)
    complexity = dict(encoder_params=count_params(_net0.encoder),
                      decoder_params=count_params(_net0.decoder),
                      encoder_macs=enc_macs, decoder_macs=dec_macs,
                      encoder_flops=2 * enc_macs, decoder_flops=2 * dec_macs,
                      note="real-value params + operations (FLOPs=2*MACs, Conv2d+Linear), "
                           "TR 38.843 sec 6.1; identical across arms (same backbone/encoded_dim).")

    # --- report -------------------------------------------------------------------------
    case = _CASE.get(args.split_mode, args.split_mode)
    print(f"\n=== Option-1b vs 2b CSI feedback (TR 38.843 sec 6.2.1 KPIs) "
          f"@ {args.rate_snr:.0f} dB, K={args.K}, n_eval={n_eval} | generalization {case} ===")
    upt_hdr = f"{'UPTavg%':>8}{'UPTedge%':>9}" if do_upt else ""
    print(f"{'arm':<20}{'bits':>7}{'ovh%vsR16':>10}{'SGCS':>8}{'NMSE dB':>9}"
          f"{'SE mean%':>10}{'edge%':>7}{'SE p50':>8}{upt_hdr}")
    for k, r in rows.items():
        nmd = "-" if r["nmse_db"] is None else f"{r['nmse_db']:.2f}"
        bs = "-" if r["bits"] is None else str(r["bits"])
        ovh = "-" if r["overhead_red_pct"] is None else f"{r['overhead_red_pct']:+.0f}"
        p50 = "-" if r.get("se_cdf") is None else f"{r['se_cdf'][50]:.2f}"
        upt = ""
        if do_upt:
            ua = "-" if r.get("upt_avg_pct") is None else f"{r['upt_avg_pct']:.1f}"
            ue = "-" if r.get("upt_edge_pct") is None else f"{r['upt_edge_pct']:.0f}"
            upt = f"{ua:>8}{ue:>9}"
        print(f"{k:<20}{bs:>7}{ovh:>10}{r['sgcs']:>8.3f}{nmd:>9}"
              f"{r['se_mean_pct']:>10.1f}{r['se_edge_pct']:>7.0f}{p50:>8}{upt}")
    print(f"  complexity (sec 6.1): encoder {complexity['encoder_params']:,} params / "
          f"{complexity['encoder_flops']/1e6:.1f} MFLOP | decoder {complexity['decoder_params']:,} params / "
          f"{complexity['decoder_flops']/1e6:.1f} MFLOP (real-value ops = 2*MACs)")
    if do_upt:
        print(f"  UPT (TR 38.843 sec 6.2.1 EVENTUAL KPI): FTP-1 0.5MB files, load={args.upt_load:g}, "
              f"BW={args.upt_bw_hz/1e6:.0f}MHz, link-to-system (EESM/CQI/BLER) + PF sched + queue. "
              f"Perfect-CSI UPT avg={rows['Perfect CSI'].get('upt_avg_mbps', float('nan')):.1f} / "
              f"5%={rows['Perfect CSI'].get('upt_p5_mbps', float('nan')):.1f} Mbps (=100%).")
    print("  NOTE: SE = full-buffer spectral-efficiency PROXY; UPT% = the eventual KPI (avg & 5%-edge "
          "vs Perfect); SGCS = precoder-direction accuracy vs true channel. Rank-1 => small A/B expected.")

    out = dict(data_dir=args.data_dir, arms=args.arms, bits=dl_bits, K=args.K,
               feedback_snr=args.feedback_snr, rate_snr=args.rate_snr, n_eval=n_eval,
               split_mode=args.split_mode, generalization_case=case,
               perfect_se_mean=perf_mean, perfect_se_edge=perf_edge,
               upt_load=(args.upt_load if do_upt else None),
               upt_bw_hz=(args.upt_bw_hz if do_upt else None),
               perfect_upt_avg_mbps=rows["Perfect CSI"].get("upt_avg_mbps"),
               perfect_upt_p5_mbps=rows["Perfect CSI"].get("upt_p5_mbps"),
               complexity=complexity, rows=rows)
    p = os.path.join(args.out_dir, "csi_repr_results.json")
    with open(p, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nsaved -> {p}")


if __name__ == "__main__":
    main()
