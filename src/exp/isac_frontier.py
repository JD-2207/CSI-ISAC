"""Experiment #1 — the standards-faithful joint-ISAC frontier.

Plots every feedback method on the two KPI families 3GPP says to maximise:
  (1) THROUGHPUT  -- MU-MIMO RZF sum-rate, reported as mean + cell-edge (5%-ile)
      per-user spectral efficiency, + CSI accuracy as SGCS (TR 38.843 §6.2.1:
      "SGCS and/or NMSE" intermediate, "average UPT + 5%-ile UPT" eventual).
  (2) POSITIONING -- horizontal error CDF at p50/67/80/90 (TR 38.843 §6.4.1 main
      KPI = CDF percentiles, 90% baseline; TR 38.857 §5.2 percentile set), vs the
      38.857 outdoor target (<10 m @80% Rel-16) and TS 22.261 service Level 1 (10 m).
  (3) POSITIONING RESOURCE COST -- DL-ISAC localises from the comms feedback
      codeword => ZERO dedicated PRS/SRS; classical positioning needs DL-PRS +
      UL-SRS + >=3 anchors (TS 38.305 §4.3/§7.6/§7.14; 38.857 net-efficiency KPI).

The point: DL-ISAC ("direct AI/ML positioning = fingerprinting from channel
observation", 38.843 §5.3) is the ONLY method near-top on throughput AND providing
positioning AND spending zero positioning resources. eType-II/CS do recon only;
classical positioning does loc only and needs dedicated reference signals.

  mamba run -n venv python exp/isac_frontier.py \
      --ckpt checkpoint/joint_best_100k.pt \
      --data_dir data/rt_munich_64ant_100000ue_los15
"""
import os
import sys
import json
import argparse

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data_feed import build_multitask_feeds, denorm_xy
from multitask_ae import MultiTaskAE, count_params, quantize_ste
from multitask_train import add_awgn
from beamforming_eval import to_antenna_freq, _read_meta_dims
from beamforming_baselines import etype2_r16_reconstruct, cs_reconstruct
from mu_mimo_eval import rzf_sumrate, _to_c
from latency_pareto import assemble as latency_assemble   # exp/ sibling (TR 38.857 §5.2.3/§8.1.3)


# --------------------------------------------------------------- MU-MIMO metrics
def peruser_se(af_true, af_hat, K, snr_db, sc_stride=4, seed=0):
    """Pooled per-user spectral efficiency log2(1+SINR) over user groups + subcarriers.
    Returns (mean, 5%-ile cell-edge, all_rates). Users grouped as consecutive K-tuples."""
    n, Nt, Nf = af_hat.shape
    ng = n // K
    snr_lin = 10 ** (snr_db / 10.0)
    gt = af_true[:ng * K].reshape(ng, K, Nt, Nf)
    gh = af_hat[:ng * K].reshape(ng, K, Nt, Nf)
    rates = []
    for f in range(0, Nf, sc_stride):
        Htrue = np.transpose(gt[:, :, :, f], (0, 2, 1))           # (ng, Nt, K)
        Hhat = np.transpose(gh[:, :, :, f], (0, 2, 1))
        _, sinr = rzf_sumrate(Htrue, Hhat, snr_lin)               # sinr (ng, K)
        rates.append(np.log2(1.0 + sinr).ravel())
    rates = np.concatenate(rates)
    return float(rates.mean()), float(np.percentile(rates, 5)), rates


def sgcs(af_true, af_hat, sc_stride=4):
    """Squared generalized cosine similarity (TR 38.843 intermediate KPI), pooled
    over UEs + subcarriers on the per-subcarrier spatial precoding vectors."""
    n, Nt, Nf = af_hat.shape
    vals = []
    for f in range(0, Nf, sc_stride):
        a = af_true[:, :, f]; b = af_hat[:, :, f]                 # (n, Nt)
        num = np.abs(np.sum(np.conj(a) * b, axis=1)) ** 2
        den = (np.sum(np.abs(a) ** 2, axis=1) * np.sum(np.abs(b) ** 2, axis=1)) + 1e-12
        vals.append(num / den)
    return float(np.concatenate(vals).mean())


# --------------------------------------------------------------- DL joint pass
@torch.no_grad()
def run_joint(net, feed, device, n_eval, feedback_snr, use_mag, seed=0, code_bits=None):
    """One noisy forward pass: returns clean X, DL recon (angle-delay), loc errs (m).
    code_bits set => post-hoc quantize the codeword (sigmoid+STE) BEFORE decoder+loc, to
    score DL-ISAC at a matched feedback budget (encoded_dim*code_bits bits). Bottleneck/point
    loc head only (the frontier model); continuous path uses the full forward()."""
    from torch.utils.data import DataLoader, Subset
    sub = Subset(feed, range(min(n_eval, len(feed))))
    loader = DataLoader(sub, batch_size=256)
    g = torch.Generator().manual_seed(seed)
    Xc, recon, errs = [], [], []
    for batch in loader:
        ch, xy = batch[0], batch[1]
        mag = batch[2].to(device) if use_mag else None
        noise = torch.randn(ch.shape, generator=g)
        sig_p = (ch ** 2).sum(dim=(1, 2, 3), keepdim=True) / (ch.shape[2] * ch.shape[3])
        x_in = (ch + noise * torch.sqrt(sig_p / (10 ** (feedback_snr / 10.0)) / 2.0)).to(device)
        if code_bits:                                  # matched-overhead: quantize the code
            z = quantize_ste(torch.sigmoid(net.encoder(x_in)), code_bits)
            csi = net.decoder(z); xy_pred = net.loc_head(z, mag)
        else:
            out = net(x_in, mag); csi, xy_pred = out["csi"], out["xy"]
        Xc.append(_to_c(ch)); recon.append(_to_c(csi))
        p = denorm_xy(xy_pred.cpu().numpy(), feed.xy_min, feed.xy_max, feed.pos_norm)
        t = denorm_xy(xy.numpy(), feed.xy_min, feed.xy_max, feed.pos_norm)
        errs.append(np.linalg.norm(p - t, axis=1))
    return np.concatenate(Xc), np.concatenate(recon), np.concatenate(errs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="checkpoint/loc_weight_sweep/lrec_0.01.pt",
                    help="los15 joint recon+loc model (lrec_0.01 = balanced; lrec_0.001 = loc-priority)")
    ap.add_argument("--data_dir", default="data/rt_munich_64ant_100000ue_los15")
    ap.add_argument("--feedback_snr", type=float, default=10.0)
    ap.add_argument("--rate_snr", type=float, default=30.0)
    ap.add_argument("--K", type=int, default=8, help="co-scheduled users (Munich useful range ~8-16)")
    ap.add_argument("--n_eval", type=int, default=4096)
    ap.add_argument("--cs_M", type=int, default=256); ap.add_argument("--cs_K", type=int, default=40)
    ap.add_argument("--r16_param_comb", type=int, default=8); ap.add_argument("--r16_n3", type=int, default=64)
    ap.add_argument("--classical_json", default="results/multignb/10k/classical_baseline.json")
    ap.add_argument("--classical_arm", default="1gNB.aoa_toa_all",
                    help="dotted path into classical_json (single-anchor AoA+ToA = the matched classical)")
    ap.add_argument("--dl_match_ckpt", default=None,
                    help="separate QAT joint ckpt (code_bits set at TRAIN time) for the matched-overhead "
                         "DL-ISAC point; post-hoc quant of a continuous model is invalid, so this must be QAT")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--split_mode", default="random", choices=["random", "geographic"],
                    help="MUST match how the ckpt was trained (geo ckpt -> geographic = honest generalization)")
    ap.add_argument("--out_dir", default="results/isac_frontier")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    n_rows, n_cols = _read_meta_dims(args.data_dir)

    ck = torch.load(args.ckpt, map_location=device, weights_only=False)
    cfg = ck["cfg"]
    net = MultiTaskAE(cfg["encoded_dim"], cfg["Nc"], cfg["Nt"], backbone=cfg["backbone"],
                      loc_source=cfg.get("loc_source", "bottleneck"),
                      use_magnitude=cfg.get("use_magnitude", True),
                      code_bits=cfg.get("code_bits"),
                      loc_fourier_features=cfg.get("loc_fourier_features", 0),
                      loc_fourier_scale=cfg.get("loc_fourier_scale", 10.0),
                      loc_prob=cfg.get("loc_prob", False),
                      loc_sigma_detached=cfg.get("loc_sigma_detached", False),
                      self_aided=cfg.get("self_aided", False),
                      external_prior=cfg.get("external_prior", False),
                      prior_residual=cfg.get("prior_residual", False)).to(device)
    net.load_state_dict(ck["model"]); net.eval()
    use_mag = cfg.get("use_magnitude", True)
    enc_dim = cfg["encoded_dim"]
    dl_bits = enc_dim * (cfg["code_bits"] if cfg.get("code_bits") else 32)

    _, _, te = build_multitask_feeds(args.data_dir, angular_dft=cfg.get("angular_dft", True),
                                     use_magnitude=use_mag, seed=args.seed, split_mode=args.split_mode)
    n_eval = min(args.n_eval, len(te))
    print(f"device={device} | n_eval={n_eval} | feedback {args.feedback_snr:.0f} dB | rate@{args.rate_snr:.0f} dB"
          f" | K={args.K} | gNB {n_rows*n_cols} ports | DL {dl_bits}b", flush=True)

    Xc, dl_recon, dl_errs = run_joint(net, te, device, n_eval, args.feedback_snr, use_mag, seed=args.seed)
    af_true = to_antenna_freq(Xc, True, n_rows, n_cols)
    af_dl = to_antenna_freq(dl_recon, True, n_rows, n_cols)
    # feedback-noisy raw (for the classical-feedback recon arms eType-II / CS)
    g = np.random.default_rng(args.seed)
    sig = (np.abs(Xc) ** 2).mean(axis=(1, 2), keepdims=True)
    noise = (g.standard_normal(Xc.shape) + 1j * g.standard_normal(Xc.shape)) * np.sqrt(
        sig / (10 ** (args.feedback_snr / 10.0)) / 2.0)
    af_noisy = to_antenna_freq(Xc + noise, True, n_rows, n_cols)

    # ---- throughput axis (sum-rate mean + cell-edge + SGCS) -----------------
    perf_mean, perf_edge, _ = peruser_se(af_true, af_true, args.K, args.rate_snr)
    rows = {}
    # DL-ISAC localises from the COMMS feedback codeword -> NO dedicated positioning RS;
    # it reuses CSI-RS (sent for comms anyway), so the *incremental* positioning RS cost is zero.
    DL_RS = "zero (reuses CSI-RS)"
    def add_recon(name, af, bits, loc_errs=None, prs="n/a"):
        aft = af_true[:af.shape[0]]                    # match subset (CS uses fewer UEs)
        pm, pe, _ = peruser_se(aft, aft, args.K, args.rate_snr)
        m, e, _ = peruser_se(aft, af, args.K, args.rate_snr)
        cdf = ({p: float(np.percentile(loc_errs, p)) for p in (50, 67, 80, 90)}
               if loc_errs is not None else None)
        rows[name] = dict(se_mean=m, se_mean_pct=100 * m / pm, se_edge=e,
                          se_edge_pct=100 * e / pe, sgcs=sgcs(aft, af), bits=bits,
                          has_loc=cdf is not None, loc_cdf_m=cdf,
                          loc_p90_m=(cdf[90] if cdf else None), prs_srs=prs)
    rows["Perfect CSI"] = dict(se_mean=perf_mean, se_mean_pct=100.0, se_edge=perf_edge,
                               se_edge_pct=100.0, sgcs=1.0, bits=None, has_loc=False,
                               loc_cdf_m=None, loc_p90_m=None, prs_srs="n/a")
    add_recon(f"DL-ISAC ({dl_bits}b)", af_dl, dl_bits, dl_errs, prs=DL_RS)
    if args.dl_match_ckpt and os.path.exists(args.dl_match_ckpt):   # matched-overhead DL-ISAC (QAT)
        ckm = torch.load(args.dl_match_ckpt, map_location=device, weights_only=False)
        cm = ckm["cfg"]
        qat = MultiTaskAE(cm["encoded_dim"], cm["Nc"], cm["Nt"], backbone=cm["backbone"],
                          loc_source=cm.get("loc_source", "bottleneck"),
                          use_magnitude=cm.get("use_magnitude", True),
                          code_bits=cm.get("code_bits")).to(device)
        qat.load_state_dict(ckm["model"]); qat.eval()
        _, dlm_recon, dlm_errs = run_joint(qat, te, device, n_eval, args.feedback_snr,
                                           use_mag, seed=args.seed)   # forward quantizes internally
        mb = cm["encoded_dim"] * cm["code_bits"]
        add_recon(f"DL-ISAC ({mb}b QAT)", to_antenna_freq(dlm_recon, True, n_rows, n_cols),
                  mb, dlm_errs, prs=DL_RS)
    g_r16, bits_r16 = etype2_r16_reconstruct(af_noisy, n_rows, n_cols,
                                             param_comb=args.r16_param_comb, n_sb=args.r16_n3)
    add_recon("eType-II", g_r16, int(bits_r16))
    ncs = min(2000, n_eval)
    xhat, _ = cs_reconstruct(Xc[:ncs].reshape(ncs, -1), args.cs_M, args.cs_K, seed=args.seed)
    add_recon("CS-OMP", to_antenna_freq(xhat.reshape(ncs, n_rows * n_cols, -1), True, n_rows, n_cols),
              2 * args.cs_M * 4)

    # ---- classical-positioning arm (loc only, DEDICATED PRS/SRS + anchors) ---
    pct = rows[f"DL-ISAC ({dl_bits}b)"]["loc_cdf_m"]
    classical = None
    if os.path.exists(args.classical_json):
        try:
            cj = json.load(open(args.classical_json))
            node = cj
            for key in args.classical_arm.split("."):
                node = node[key] if key in node else node["arms"][key]
            classical = dict(p50=node.get("p50"), p90=node.get("p90"), mae=node.get("mae"),
                             n=node.get("n"), src=args.classical_json, arm=args.classical_arm)
            # classical positioning provides NO CSI feedback -> no throughput; needs dedicated RS
            rows["Classical pos (AoA+ToA)"] = dict(
                se_mean=0.0, se_mean_pct=0.0, se_edge=0.0, se_edge_pct=0.0, sgcs=None,
                bits=None, has_loc=True, loc_cdf_m={50: classical["p50"], 90: classical["p90"]},
                loc_p90_m=classical["p90"], prs_srs="DL-PRS + UL-SRS + >=3 anchors")
        except Exception as e:
            print(f"(classical json unreadable: {e})")

    # ---- complexity (TR 38.843 §6.1: real-value params) ---------------------
    complexity = dict(encoder_params=count_params(net.encoder),
                      decoder_params=count_params(net.decoder),
                      loc_head_params=count_params(net.loc_head),
                      total_params=count_params(net))

    # ---- latency axis (TR 38.857 §5.2.3/§8.1.3) -----------------------------
    # DL-ISAC positions from the already-sent comms codeword -> no dedicated DL-PRS phase
    # (skips T_DL-Meas 88.5 ms + assistance/meas-gap), so it sits far below the conventional
    # positioning E2E. Map the frontier's positioning-capable methods to their latency budget.
    _lat = latency_assemble()
    latency = {
        "DL-ISAC (codeword)": {
            "e2e_ms": _lat["Codeword DL-ISAC (incremental)"]["e2e_ms"],
            "e2e_cold_ms": _lat["Codeword DL-ISAC (cold E2E)"]["e2e_ms"],
            "l1_ms": _lat["Codeword DL-ISAC (incremental)"]["l1_ms"],
            "rs_overhead": "zero incremental (comms CSI feedback codeword)"},
        "Classical pos (DL-TDOA/AoD)": {
            "e2e_ms": _lat["DL-TDOA/DL-AoD (conventional)"]["e2e_ms"],
            "l1_ms": _lat["DL-TDOA/DL-AoD (conventional)"]["l1_ms"],
            "rs_overhead": "DL-PRS (dedicated)"},
        "Classical pos (Multi-RTT)": {
            "e2e_ms": _lat["Multi-RTT (conventional)"]["e2e_ms"],
            "l1_ms": _lat["Multi-RTT (conventional)"]["l1_ms"],
            "rs_overhead": "DL-PRS + UL-SRS"},
    }

    # ---- report -------------------------------------------------------------
    print(f"\nperfect-CSI per-user SE @ {args.rate_snr:.0f} dB: mean {perf_mean:.3f} | "
          f"cell-edge(5%) {perf_edge:.3f} bits/s/Hz")
    print(f"\n{'method':<22}{'bits':>7}{'SE mean%':>10}{'edge%':>7}{'SGCS':>7}{'loc p90':>9}  positioning RS")
    for k, r in rows.items():
        lp = f"{r['loc_p90_m']:.1f}m" if r["loc_p90_m"] is not None else "-"
        bs = "-" if r["bits"] is None else str(r["bits"])
        sg = f"{r['sgcs']:.3f}" if r["sgcs"] is not None else "-"
        sm = "-" if k == "Classical pos (AoA+ToA)" else f"{r['se_mean_pct']:.1f}"
        ed = "-" if k == "Classical pos (AoA+ToA)" else f"{r['se_edge_pct']:.0f}"
        print(f"{k:<22}{bs:>7}{sm:>10}{ed:>7}{sg:>7}{lp:>9}  {r['prs_srs']}")
    print(f"\nDL-ISAC loc CDF (m): p50 {pct[50]:.1f} | p67 {pct[67]:.1f} | p80 {pct[80]:.1f} | p90 {pct[90]:.1f}")
    print(f"  vs TS 22.261 service Level 1 = 10 m horizontal; TR 38.857 outdoor <10 m @80% (Rel-16)")
    print(f"  -> p80 = {pct[80]:.1f} m {'MEETS' if pct[80] < 10 else 'above'} the <10 m@80% outdoor target")
    print(f"\ncomplexity (real-value params): enc {complexity['encoder_params']:,} | "
          f"dec {complexity['decoder_params']:,} | loc {complexity['loc_head_params']:,} | "
          f"total {complexity['total_params']:,}")
    if classical:
        print(f"\nclassical positioning (dedicated PRS/SRS + anchors): {args.classical_json}")

    # ---- latency axis report (TR 38.857 §5.2.3/§8.1.3; target E2E<100ms) -----
    print(f"\n{'positioning method':<28}{'E2E ms':>14}{'L1 ms':>16}  RS overhead")
    for k, lr in latency.items():
        e = f"{lr['e2e_ms'][0]:g}-{lr['e2e_ms'][1]:g}"
        l1 = f"{lr['l1_ms'][0]:g}-{lr['l1_ms'][1]:g}"
        print(f"{k:<28}{e:>14}{l1:>16}  {lr['rs_overhead']}")
    print("  DL-ISAC reuses the already-sent codeword -> no dedicated DL-PRS phase "
          "(saves T_DL-Meas 88.5 ms + assistance/meas-gap).")

    out = dict(ckpt=args.ckpt, data_dir=args.data_dir, K=args.K, feedback_snr=args.feedback_snr,
               rate_snr=args.rate_snr, n_eval=n_eval, dl_bits=dl_bits,
               perfect_se_mean=perf_mean, perfect_se_edge=perf_edge,
               rows=rows, dl_loc_cdf_m=pct, complexity=complexity, latency=latency,
               classical_json=args.classical_json if classical else None)
    with open(os.path.join(args.out_dir, "isac_frontier.json"), "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nsaved -> {args.out_dir}/isac_frontier.json")

    # ---- frontier plot: throughput vs positioning, the two prioritized KPIs --
    try:
        import matplotlib; matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        plt.figure(figsize=(7.4, 5.2))
        BIG = 300  # off-plot loc for recon-only methods (no positioning)
        for k, r in rows.items():
            if k == "Perfect CSI":
                continue
            is_classical = (r["sgcs"] is None and r["has_loc"])
            x = r["loc_p90_m"] if r["has_loc"] else BIG
            y = r["se_mean_pct"]
            if is_classical:                            # loc-only, dedicated RS, no throughput
                mk, s, c = "X", 140, "tab:red"
            elif r["has_loc"]:                          # DL-ISAC: loc + throughput, zero dedicated RS
                mk, s, c = "*", 230, "tab:green"
            else:                                       # recon-only (no positioning)
                mk, s, c = "o", 90, "tab:blue"
            lbl = f"{k}" + (f" ({r['bits']}b)" if r["bits"] else "")
            plt.scatter(x, y, s=s, marker=mk, color=c, label=lbl, zorder=3, edgecolor="k", linewidth=0.4)
        plt.axvline(10, ls="--", color="gray", lw=1)
        plt.text(10.3, 5, "22.261 L1 / 38.857\noutdoor (10 m)", color="gray", fontsize=7)
        plt.xscale("log")
        plt.xlabel("horizontal positioning error p90 (m)   [right edge = no positioning at all]")
        plt.ylabel(f"MU-MIMO sum-rate, mean % of perfect (K={args.K}, {args.rate_snr:.0f} dB)")
        plt.title("Joint-ISAC frontier (3GPP KPIs): only DL-ISAC is high-rate AND localizing\n"
                  "(green = loc + comms, zero dedicated RS; red = loc only, dedicated PRS/SRS; blue = comms only)")
        plt.legend(fontsize=7, loc="center left"); plt.grid(True, alpha=0.3)
        plt.tight_layout()
        p = os.path.join(args.out_dir, "isac_frontier.png")
        plt.savefig(p, dpi=150); plt.close()
        print(f"figure -> {p}")
    except Exception as e:
        print(f"(matplotlib unavailable: {e})")


if __name__ == "__main__":
    main()
