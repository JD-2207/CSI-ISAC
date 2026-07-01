"""DIAGNOSTIC: reproduce Park et al. (2605.08628) IN ITS OWN REGIME to decide whether
flow_decoder.py is BUGGY or the wideband/high-rate ISAC task is just harder.

Paper regime (Table I): NARROWBAND single-cell, ~32-ant UPA, tiny latent L=8 at a few
bits (BROAD posterior), MU-MIMO ZF, gains in SUM-RATE not NMSE, N_step=4. Here: one
subcarrier of our RT data -> 64-dim spatial channel h on the 8x8 UPA grid; a small MSE
front-end AE (L=8, 4-bit = 32 bits/UE); the SAME FlowRefiner(mode="direct") flow code on
the 8x8 antenna image. If the flow reconstructs ON-manifold (NMSE ~ a few dB, like the
paper's -4.7) and gains sum-rate over MSE => my code WORKS and wideband was just harder.
If it produces +1.8 dB garbage again => a bug in flow_decoder.py.

Run from src/ (venv, GPU):
  mamba run -n venv python exp/exp_flow_narrowband.py --epochs 200
"""
import argparse, os, sys
import numpy as np, torch, torch.nn as nn
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from data_feed import load_rt_shards, _split_indices
from multitask_ae import quantize_ste
from multitask_train import nmse_per_sample
from mu_mimo_eval import rzf_sumrate
from flow_decoder import FlowRefiner, EMA


def unit_frob(t):
    n = t.reshape(t.shape[0], -1).norm(dim=1).clamp_min(1e-12).reshape(-1, 1, 1, 1)
    return t / n


class NarrowbandAE(nn.Module):
    """Tiny MSE autoencoder on the 64-dim spatial channel (8x8), L-dim quantized latent."""
    def __init__(self, n_ant=64, L=8, code_bits=4):
        super().__init__()
        self.code_bits = code_bits
        self.enc = nn.Sequential(nn.Linear(2 * n_ant, 256), nn.ReLU(),
                                 nn.Linear(256, 128), nn.ReLU(), nn.Linear(128, L))
        self.dec = nn.Sequential(nn.Linear(L, 128), nn.ReLU(),
                                 nn.Linear(128, 256), nn.ReLU(), nn.Linear(256, 2 * n_ant))

    def encode(self, x):
        z = torch.sigmoid(self.enc(x.reshape(x.shape[0], -1)))
        return quantize_ste(z, self.code_bits)

    def decode(self, z, shape):
        return unit_frob(self.dec(z).reshape(shape))

    def forward(self, x):
        return self.decode(self.encode(x), x.shape)


def rzf_pct(h_true, h_hat, K=4, snr_db=30.0):
    """MU-MIMO RZF sum-rate as % of perfect, antenna-domain channels (N, 64) complex."""
    N = (h_true.shape[0] // K) * K
    Ht = h_true[:N].reshape(-1, K, h_true.shape[1]).transpose(0, 2, 1)   # (G,64,K)
    Hh = h_hat[:N].reshape(-1, K, h_hat.shape[1]).transpose(0, 2, 1)
    snr = 10 ** (snr_db / 10)
    r_hat = rzf_sumrate(Ht, Hh, snr)[0].mean()
    r_perf = rzf_sumrate(Ht, Ht, snr)[0].mean()
    return 100 * r_hat / r_perf


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="data/rt_munich_64ant_10000ue_los15")
    ap.add_argument("--sc", type=int, default=0, help="subcarrier bin (narrowband slice)")
    ap.add_argument("--L", type=int, default=8)
    ap.add_argument("--code_bits", type=int, default=4)
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--K", type=int, default=4)
    ap.add_argument("--n_steps", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed); np.random.seed(args.seed)

    # narrowband channel: delay-domain H -> FFT to freq -> one bin -> 64-dim spatial vector
    H, xy, los, indoor, meta = load_rt_shards(args.data_dir)
    fro = np.linalg.norm(H.reshape(H.shape[0], -1), axis=1)
    H = H[fro >= 1e-3 * np.median(fro)]
    Hf = np.fft.fft(H, axis=2)[:, :, args.sc]                 # (M, 64) antenna @ subcarrier
    Hf = Hf / (np.linalg.norm(Hf, axis=1, keepdims=True) + 1e-12)
    grid = Hf.reshape(-1, 8, 8)
    x = np.stack([grid.real, grid.imag], axis=1).astype(np.float32)   # (M,2,8,8)
    tr, va, te = _split_indices(len(x), (0.8, 0.1, 0.1), args.seed)
    Xtr = torch.tensor(x[tr], device=device); Xte = torch.tensor(x[te], device=device)
    print(f"narrowband: M={len(x)} | sc={args.sc} | L={args.L} bits={args.L*args.code_bits} "
          f"| train={len(tr)} test={len(te)} | device={device}")

    # 1) MSE front-end AE
    ae = NarrowbandAE(64, args.L, args.code_bits).to(device)
    opt = torch.optim.AdamW(ae.parameters(), lr=1e-3, weight_decay=1e-5)
    for ep in range(args.epochs):
        ae.train(); perm = torch.randperm(len(Xtr), device=device)
        for i in range(0, len(Xtr), 256):
            xb = Xtr[perm[i:i+256]]
            loss = nmse_per_sample(ae(xb), xb).mean()
            opt.zero_grad(); loss.backward(); opt.step()
    ae.eval()
    with torch.no_grad():
        nmse_mse = 10*np.log10(nmse_per_sample(ae(Xte), Xte).mean().item())

    # 2) flow DIRECT decoder on the 8x8 antenna image, conditioned on the L-dim latent
    flow = FlowRefiner(encoded_dim=args.L, base=64, ch_mult=(1, 2, 4), mode="direct").to(device)
    ema = EMA(flow, 0.999)
    opt = torch.optim.AdamW(flow.parameters(), lr=2e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    for ep in range(args.epochs):
        flow.train(); perm = torch.randperm(len(Xtr), device=device); run = 0; nb = 0
        for i in range(0, len(Xtr), 256):
            xb = Xtr[perm[i:i+256]]
            with torch.no_grad():
                z = ae.encode(xb); h_bar = ae.decode(z, xb.shape)
            loss = flow.flow_loss(xb, h_bar, z)
            opt.zero_grad(); loss.backward(); opt.step(); ema.update(flow)
            run += loss.item(); nb += 1
        sched.step()
        if ep % 20 == 0 or ep == args.epochs-1:
            print(f"[flow {ep+1:3d}/{args.epochs}] loss {run/nb:.4f}", flush=True)

    # 3) evaluate: reconstructions + MU-MIMO sum-rate
    with torch.no_grad():
        z = ae.encode(Xte); h_bar = ae.decode(z, Xte.shape)
        h_flow = unit_frob(ema.shadow.refine(h_bar, z, n_steps=args.n_steps))
        nmse_flow = 10*np.log10(nmse_per_sample(h_flow, Xte).mean().item())

    def to_ant(t):     # (N,2,8,8) -> (N,64) complex antenna vector
        a = t.detach().cpu().numpy(); return (a[:, 0] + 1j*a[:, 1]).reshape(len(a), -1)
    ht = to_ant(Xte); hm = to_ant(h_bar); hfl = to_ant(h_flow)

    print(f"\n{'='*60}\nNARROWBAND reproduction (paper's regime), K={args.K} @30dB\n{'='*60}")
    print(f"{'method':<22}{'MU-MIMO %':>11}{'recon NMSE dB':>15}")
    print(f"{'Perfect CSI':<22}{rzf_pct(ht, ht, args.K):>10.1f}%{'--':>15}")
    print(f"{'MSE front-end':<22}{rzf_pct(ht, hm, args.K):>10.1f}%{nmse_mse:>15.2f}")
    print(f"{'Flow (direct)':<22}{rzf_pct(ht, hfl, args.K):>10.1f}%{nmse_flow:>15.2f}")
    print(f"\nDIAGNOSIS: flow NMSE {nmse_flow:.1f} dB -> " +
          ("ON-manifold (code WORKS; wideband was just harder)" if nmse_flow < -1.0
           else "OFF-manifold (+NMSE) -> flow_decoder.py likely BUGGY"))


if __name__ == "__main__":
    main()
