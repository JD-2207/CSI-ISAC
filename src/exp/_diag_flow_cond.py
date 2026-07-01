"""DIAGNOSTIC: why does the wideband direct-mode flow produce reconstructions that stay
UNCORRELATED with the true channel (recon NMSE pinned at +3 dB = ratio 2.0) even though
the flow-match loss is tiny? Probes the trained EMA checkpoint for the failure mode:

  (1) output norm before unit_frob        -> is the ODE landing on the unit-Frob manifold?
  (2) correlation rho(h_flow, h_true)      -> is there ANY channel info in the sample?
  (3) z-sensitivity: real z vs SHUFFLED z  -> is the field actually conditioning on z?
  (4) n_steps sweep {4,10,50,100}          -> is it under-integration in high dim?

Run from src/ (venv, GPU):
  mamba run -n venv python exp/_diag_flow_cond.py \
      --ckpt results/flow_decoder/10k_val_priorfix/flow_direct.pt --prior_std 0.01105
"""
import argparse, os, sys
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from data_feed import build_multitask_feeds
from multitask_train import add_awgn, nmse_per_sample
from beamforming_eval import load_model, _read_meta_dims
from mu_mimo_eval import collect_inputs, make_noisy
from flow_decoder import FlowRefiner


def quantize_z(z, lo, hi, n_bits):
    zc = torch.clamp((z - lo) / (hi - lo + 1e-9), 0, 1)
    levels = float(2 ** n_bits - 1)
    return torch.round(zc * levels) / levels * (hi - lo) + lo


def unit_frob(t):
    n = t.reshape(t.shape[0], -1).norm(dim=1).clamp_min(1e-12).reshape(-1, 1, 1, 1)
    return t / n


def rho(a, b):
    a = a.reshape(a.shape[0], -1); b = b.reshape(b.shape[0], -1)
    num = (a * b).sum(1)
    den = a.norm(dim=1) * b.norm(dim=1) + 1e-12
    return (num / den).abs().mean().item()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--front_end", default="results/beam_loss/10k_los15/dl_mse.pt")
    ap.add_argument("--data_dir", default="data/rt_munich_64ant_10000ue_los15")
    ap.add_argument("--code_bits", type=int, default=4)
    ap.add_argument("--prior_std", type=float, default=0.01105)
    ap.add_argument("--base", type=int, default=64)
    ap.add_argument("--ch_mult", default="1,2,4")
    ap.add_argument("--feedback_snr", type=float, default=10.0)
    ap.add_argument("--n", type=int, default=256)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    n_rows, n_cols = _read_meta_dims(args.data_dir)

    net, cfg = load_model(args.front_end, device); net.eval()
    enc_dim = cfg.get("encoded_dim", 256)
    tr, va, te = build_multitask_feeds(args.data_dir, angular_dft=True, use_magnitude=True,
                                       seed=args.seed)
    from torch.utils.data import DataLoader
    # code range from train (same recipe as the experiment)
    los, his = [], []
    for i, b in enumerate(DataLoader(tr, batch_size=64, shuffle=True)):
        if i >= 40: break
        z = net.encoder(add_awgn(b[0].to(device), args.feedback_snr))
        los.append(z.min(0).values); his.append(z.max(0).values)
    lo = torch.stack(los).min(0).values[None]; hi = torch.stack(his).max(0).values[None]

    X, _, noise, sig_p = collect_inputs(te, args.n, device, True, seed=args.seed)
    X = X.to(device); noisy = make_noisy(X.cpu(), noise, sig_p, args.feedback_snr).to(device)
    with torch.no_grad():
        z = net.encoder(noisy); z = quantize_z(z, lo, hi, args.code_bits)
        h_bar = net.decoder(z)

    ch_mult = tuple(int(m) for m in args.ch_mult.split(","))
    flow = FlowRefiner(encoded_dim=enc_dim, base=args.base, ch_mult=ch_mult,
                       mode="direct", prior_std=args.prior_std).to(device)
    flow.load_state_dict(torch.load(args.ckpt, map_location=device)["model"])
    flow.eval()

    nmse_mse = 10 * np.log10(nmse_per_sample(h_bar, X).mean().item())
    print(f"\nfront-end DL-MSE recon NMSE = {nmse_mse:+.2f} dB | prior_std={args.prior_std}")
    print(f"{'config':<28}{'out-norm':>10}{'rho(h,true)':>13}{'recon NMSE':>12}")
    print(f"{'(true unit-Frob)':<28}{float(X.reshape(len(X),-1).norm(dim=1).mean()):>10.3f}{'--':>13}{'--':>12}")

    z_shuf = z[torch.randperm(len(z), device=device)]
    for tag, zc, nstep in [("real z, 10 steps", z, 10), ("real z, 50 steps", z, 50),
                           ("real z, 100 steps", z, 100), ("SHUFFLED z, 50 steps", z_shuf, 50)]:
        with torch.no_grad():
            h = flow.refine(h_bar, zc, n_steps=nstep, bs=64)
        out_norm = float(h.reshape(len(h), -1).norm(dim=1).mean())
        r = rho(h, X); nmse = 10 * np.log10(nmse_per_sample(unit_frob(h), X).mean().item())
        print(f"{tag:<28}{out_norm:>10.3f}{r:>13.3f}{nmse:>11.2f}")
    print("\nREAD: rho~0 => sample carries no channel info; SHUFFLED~=real => z IGNORED; "
          "out-norm<<1 => ODE collapses toward 0 (unit_frob then amplifies noise).")


if __name__ == "__main__":
    main()
