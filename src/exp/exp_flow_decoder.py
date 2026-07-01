"""THE REAL FIX experiment — BS-side flow-matching generative decoder (Park et al.,
arXiv 2605.08628) vs the MSE front end vs faithful eType-II, on the 10k proxy.

The loss-fix (exp_beam_loss) showed a precoding-aware LOSS on a deterministic decoder
can't beat MSE on matched-overhead MU-MIMO sum-rate (it converges to a sum-rate-weighted
centroid). This trains the paper's fix instead: freeze our MSE front end (encoder+decoder
= D0), then learn a flow-matching vector field that refines its estimate h_bar=D0(z)
toward the feedback-conditioned channel distribution p(h|z) (flow_decoder.FlowRefiner).
The refined reconstruction is posterior-CONSISTENT (not the mean), which preserves the
inter-user geometry RZF needs. Evaluated at the matched-overhead operating point (post-hoc
quantized codeword) where the posterior is broad enough for a generative gain to appear.

Run from src/ in venv (GPU):
  mamba run -n venv python exp/exp_flow_decoder.py --epochs 150 --code_bits 4 \
      --front_end results/beam_loss/10k_los15/dl_mse.pt
"""
import argparse
import json
import os
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data_feed import build_multitask_feeds
from multitask_train import add_awgn, nmse_per_sample
from beamforming_eval import to_antenna_freq, load_model, _read_meta_dims
from beamforming_baselines import etype2_r16_reconstruct
from mu_mimo_eval import collect_inputs, make_noisy, sumrate_vs_snr, _to_c
from flow_decoder import FlowRefiner, EMA

R16_CFGS = [(6, 19), (8, 64)]


def quantize_z(z, lo, hi, n_bits):
    if not n_bits:
        return z
    zc = torch.clamp((z - lo) / (hi - lo + 1e-9), 0, 1)
    levels = float(2 ** n_bits - 1)
    return torch.round(zc * levels) / levels * (hi - lo) + lo


@torch.no_grad()
def front_end(net, x, lo, hi, code_bits):
    """z (post-hoc quantized) and h_bar = D0(z) from the frozen front end."""
    z = net.encoder(x)
    z = quantize_z(z, lo, hi, code_bits)
    return z, net.decoder(z)


@torch.no_grad()
def code_range_over(net, loader, device, feedback_snr, max_batches=40):
    los, his = [], []
    for i, batch in enumerate(loader):
        if i >= max_batches:
            break
        ch = batch[0].to(device)
        z = net.encoder(add_awgn(ch, feedback_snr))
        los.append(z.min(0).values); his.append(z.max(0).values)
    lo = torch.stack(los).min(0).values
    hi = torch.stack(his).max(0).values
    return lo[None], hi[None]


def unit_frob(t):
    n = t.reshape(t.shape[0], -1).norm(dim=1).clamp_min(1e-12).reshape(-1, 1, 1, 1)
    return t / n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="data/rt_munich_64ant_10000ue_los15")
    ap.add_argument("--front_end", default="results/beam_loss/10k_los15/dl_mse.pt")
    ap.add_argument("--code_bits", type=int, default=4, help="0=continuous front end")
    ap.add_argument("--epochs", type=int, default=150)
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--sigma0", type=float, default=0.005,
                    help="refiner perturbation tube around h_bar; ~front-end error scale for "
                         "unit-Frobenius CSI (per-element std ~0.011 over 8192 elems)")
    ap.add_argument("--mode", default="refiner", choices=["refiner", "direct"],
                    help="refiner=ODE from h_bar (Sec III-B); direct=ODE from N(0,prior_std^2 I) = "
                         "posterior SAMPLING (Sec III-C, the true generative variant)")
    ap.add_argument("--prior_std", type=float, default=0.0,
                    help="direct-mode Gaussian-prior per-element std. 0=AUTO (match the data's "
                         "empirical per-element std; ~0.011 for unit-Frob 2x64x64). Matching is "
                         "CRITICAL in wideband: an unscaled N(0,1) prior is ~90x too large and the "
                         "noise->data transport swamps the signal (recon stays uncorrelated, +3 dB)")
    ap.add_argument("--n_steps", type=int, default=10, help="ODE integration steps at inference")
    ap.add_argument("--base", type=int, default=64)
    ap.add_argument("--ch_mult", default="1,2,4",
                    help="U-Net channel multipliers per level, e.g. '1,2,4,8' (deeper/bigger)")
    ap.add_argument("--health_every", type=int, default=25,
                    help="every N epochs, print flow recon NMSE on a held-out subset "
                         "(on-manifold health check: must go NEGATIVE)")
    ap.add_argument("--cond_on_hbar", action="store_true",
                    help="feed h_bar=D0(z) as a SPATIAL conditioning image (concat at input + "
                         "multi-resolution reintroduction, paper Fig 2b). REQUIRED in wideband: "
                         "a global FiLM code vector alone is ignored (verified rho~0)")
    ap.add_argument("--feedback_snr", type=float, default=10.0)
    ap.add_argument("--rate_snr", type=float, default=30.0)
    ap.add_argument("--K", type=int, default=4)
    ap.add_argument("--n_eval", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out_dir", default="results/flow_decoder/10k_los15")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    n_rows, n_cols = _read_meta_dims(args.data_dir)
    cb = args.code_bits if args.code_bits else None

    net, cfg = load_model(args.front_end, device)         # frozen front end
    net.eval()
    for p in net.parameters():
        p.requires_grad_(False)
    enc_dim = cfg.get("encoded_dim", 256)

    tr, va, te = build_multitask_feeds(args.data_dir, angular_dft=cfg.get("angular_dft", True),
                                       use_magnitude=cfg.get("use_magnitude", True), seed=args.seed)
    train_loader = DataLoader(tr, batch_size=args.batch_size, shuffle=True, drop_last=True)
    lo, hi = (code_range_over(net, train_loader, device, args.feedback_snr)
              if cb else (None, None))
    print(f"front end={args.front_end} | code_bits={cb} "
          f"({'cont' if not cb else f'{enc_dim*cb}b'}) | train={len(tr)} | device={device}", flush=True)

    ch_mult = tuple(int(m) for m in args.ch_mult.split(","))
    # direct-mode prior scale: match the data's empirical per-element std (AUTO if 0)
    if args.prior_std > 0:
        prior_std = args.prior_std
    else:
        b0 = next(iter(train_loader))[0]
        prior_std = float(b0.pow(2).mean().sqrt())            # ~per-element RMS of unit-Frob CSI
    refiner = FlowRefiner(encoded_dim=enc_dim, base=args.base, ch_mult=ch_mult,
                          sigma0=args.sigma0, mode=args.mode, prior_std=prior_std,
                          cond_on_hbar=args.cond_on_hbar).to(device)
    print(f"direct-mode prior_std={prior_std:.5f} "
          f"({'auto=per-elem data RMS' if args.prior_std <= 0 else 'manual'}) | "
          f"cond_on_hbar={args.cond_on_hbar}", flush=True)
    ema = EMA(refiner, decay=0.999)
    opt = torch.optim.AdamW(refiner.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    n_par = sum(p.numel() for p in refiner.parameters())
    print(f"FlowRefiner params={n_par:,} | base={args.base} ch_mult={ch_mult} | "
          f"sigma0={args.sigma0} | epochs={args.epochs}", flush=True)

    # fixed held-out subset for the on-manifold health curve (flow recon NMSE).
    # h_bar/NMSE-MSE are frozen-front-end constants; only the flow NMSE changes.
    # Kept small (256) + small ODE batch so the health inference can't spike VRAM.
    Xh, _, noiseh, sigph = collect_inputs(va, 256, device, True, seed=args.seed)
    Xh = Xh.to(device)
    noisyh = make_noisy(Xh.cpu(), noiseh, sigph, args.feedback_snr).to(device)
    zh, h_bar_h = front_end(net, noisyh, lo, hi, cb)
    nmse_mse_h = 10 * np.log10(nmse_per_sample(h_bar_h, Xh).mean().item())

    def flow_recon_nmse():
        ema.shadow.eval()
        h = ema.shadow.refine(h_bar_h, zh, n_steps=args.n_steps, bs=64)
        return 10 * np.log10(nmse_per_sample(unit_frob(h), Xh).mean().item())

    print(f"[health] frozen DL-MSE recon NMSE = {nmse_mse_h:+.2f} dB "
          f"(flow must approach/beat this to be on-manifold)", flush=True)

    # outage-resilient checkpoint: save EMA/model/opt/sched every health interval and
    # AUTO-RESUME if a .ckpt is present (a power cut cost the whole run once already).
    ckpt_path = os.path.join(args.out_dir, f"flow_{args.mode}.ckpt")
    start_ep = 0
    if os.path.exists(ckpt_path):
        ck = torch.load(ckpt_path, map_location=device)
        refiner.load_state_dict(ck["model"]); ema.shadow.load_state_dict(ck["ema"])
        opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
        start_ep = ck["ep"] + 1
        print(f"[resume] {ckpt_path} -> continue from epoch {start_ep+1}/{args.epochs}", flush=True)

    for ep in range(start_ep, args.epochs):
        refiner.train()
        running = 0.0; nb = 0
        for batch in train_loader:
            ch = batch[0].to(device)
            with torch.no_grad():
                z, h_bar = front_end(net, add_awgn(ch, args.feedback_snr), lo, hi, cb)
            loss = refiner.flow_loss(ch, h_bar, z)
            opt.zero_grad(); loss.backward(); opt.step(); ema.update(refiner)
            running += loss.item(); nb += 1
        sched.step()
        if ep % 10 == 0 or ep == args.epochs - 1:
            print(f"[{ep+1:3d}/{args.epochs}] flow-match loss {running/max(nb,1):.4f}", flush=True)
        if args.health_every and (ep % args.health_every == 0 or ep == args.epochs - 1):
            print(f"[{ep+1:3d}/{args.epochs}] flow recon NMSE = {flow_recon_nmse():+.2f} dB "
                  f"(vs DL-MSE {nmse_mse_h:+.2f} dB)", flush=True)
            tmp = ckpt_path + ".tmp"                          # atomic write: outage mid-save can't corrupt
            torch.save({"model": refiner.state_dict(), "ema": ema.shadow.state_dict(),
                        "opt": opt.state_dict(), "sched": sched.state_dict(), "ep": ep}, tmp)
            os.replace(tmp, ckpt_path)

    # save BEFORE eval so a slow/heavy ODE inference can't lose the trained model
    torch.save({"model": ema.shadow.state_dict(), "cfg": vars(args)},
               os.path.join(args.out_dir, f"flow_{args.mode}.pt"))
    if os.path.exists(ckpt_path):                             # training done -> drop resume ckpt
        os.remove(ckpt_path)

    # ---------------------------------------------------------------- evaluate
    X, mag, noise, sig_p = collect_inputs(te, args.n_eval, device, True, seed=args.seed)
    noisy = make_noisy(X, noise, sig_p, args.feedback_snr).to(device)
    af_true = to_antenna_freq(_to_c(X), True, n_rows, n_cols)
    af_noisy = to_antenna_freq(_to_c(noisy), True, n_rows, n_cols)
    r_perf = float(sumrate_vs_snr(af_true, af_true, args.K, [args.rate_snr])[0])

    def frac(af):
        r = float(sumrate_vs_snr(af_true, af, args.K, [args.rate_snr])[0])
        return r, r / r_perf

    z, h_bar = front_end(net, noisy, lo, hi, cb)
    h_flow = ema.shadow.refine(h_bar, z, n_steps=args.n_steps, bs=64)
    # recon NMSE (on-manifold check): flow must be ~ DL-MSE NMSE, not +dB garbage
    X_dev = X.to(device)
    nmse_mse_db = 10 * np.log10(nmse_per_sample(h_bar, X_dev).mean().item())
    nmse_flow_db = 10 * np.log10(nmse_per_sample(unit_frob(h_flow), X_dev).mean().item())
    rows = {"Perfect CSI": (r_perf, 1.0), "Raw noisy": frac(af_noisy)}
    rows["DL-MSE (front end)"] = frac(to_antenna_freq(_to_c(h_bar), True, n_rows, n_cols))
    rows["DL-flow (refined)"] = frac(to_antenna_freq(_to_c(unit_frob(h_flow)), True, n_rows, n_cols))
    for (pc, n3) in R16_CFGS:
        g, bits = etype2_r16_reconstruct(af_noisy, n_rows, n_cols, param_comb=pc, n_sb=n3)
        rows[f"eType-II pc{pc}/N3{n3} ({int(bits)}b)"] = frac(g)

    fe_bits = "cont" if not cb else f"{enc_dim*cb}b"
    print(f"\n{'='*68}\nMU-MIMO RZF sum-rate, K={args.K}, feedback {args.feedback_snr:.0f} dB, "
          f"rate @ {args.rate_snr:.0f} dB | front end={fe_bits}\n{'='*68}")
    print(f"{'method':<30}{'sum-rate':>10}{'% perfect':>11}")
    for k, (r, fr) in rows.items():
        print(f"{k:<30}{r:>10.3f}{100*fr:>10.1f}%")
    mse = rows["DL-MSE (front end)"][1] * 100
    flow = rows["DL-flow (refined)"][1] * 100
    e_best = max(v[1] for k, v in rows.items() if k.startswith("eType-II")) * 100
    print(f"\nrecon NMSE: DL-MSE {nmse_mse_db:+.2f} dB | DL-flow {nmse_flow_db:+.2f} dB  "
          + ("(flow ON-manifold)" if nmse_flow_db < 0 else "(flow OFF-manifold -> undertrained, keep scaling)"))
    print(f"DL-MSE {mse:.1f}%  ->  DL-flow {flow:.1f}%  (Δ {flow-mse:+.1f} pp);  best eType-II {e_best:.1f}%")
    if nmse_flow_db < nmse_mse_db + 1.0 and flow > mse + 0.3:
        print("SIGNATURE: NMSE↛sum-rate -> flow sum-rate > MSE at comparable recon NMSE")
    print("VERDICT: " + ("DL-flow BEATS eType-II" if flow > e_best else
                         "DL-flow improves over MSE, still < eType-II" if flow > mse + 0.3 else
                         "flow refiner did NOT help"))

    with open(os.path.join(args.out_dir, "flow_decoder.json"), "w") as f:
        json.dump(dict(front_end=args.front_end, data_dir=args.data_dir, code_bits=cb,
                       epochs=args.epochs, mode=args.mode, cond_on_hbar=args.cond_on_hbar,
                       base=args.base, ch_mult=ch_mult,
                       K=args.K, sigma0=args.sigma0, prior_std=prior_std,
                       n_steps=args.n_steps, perfect=r_perf,
                       nmse_db={"DL-MSE": nmse_mse_db, "DL-flow": nmse_flow_db},
                       rows={k: {"sumrate": r, "frac": fr} for k, (r, fr) in rows.items()}), f, indent=2)
    print(f"\nsaved -> {args.out_dir}/flow_decoder.json")


if __name__ == "__main__":
    main()
