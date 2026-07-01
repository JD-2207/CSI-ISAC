"""Cheap no-retrain diagnostic: does the DIRECT flow decoder's poor MU-MIMO come from
too-few ODE steps (under-integration) or from a bad/low-capacity generative model?
Sweep n_steps on the SAVED checkpoint; report MU-MIMO % AND recon NMSE of the samples.
"""
import os, sys
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from beamforming_eval import to_antenna_freq, load_model, _read_meta_dims
from beamforming_baselines import etype2_r16_reconstruct
from mu_mimo_eval import collect_inputs, make_noisy, sumrate_vs_snr, _to_c
from multitask_train import nmse_per_sample
from flow_decoder import FlowRefiner
from data_feed import build_multitask_feeds
from exp.exp_flow_decoder import front_end, code_range_over, unit_frob
from torch.utils.data import DataLoader

DATA = "data/rt_munich_64ant_10000ue_los15"
FE = "results/beam_loss/10k_los15/dl_mse.pt"
FLOW = "results/flow_decoder/10k_los15_4b_direct/flow_direct.pt"
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
n_rows, n_cols = _read_meta_dims(DATA)

net, cfg = load_model(FE, device); net.eval()
for p in net.parameters():
    p.requires_grad_(False)
ck = torch.load(FLOW, map_location=device)
a = ck["cfg"]; cb = a["code_bits"]
ref = FlowRefiner(encoded_dim=256, base=a["base"], sigma0=a["sigma0"], mode=a["mode"]).to(device)
ref.load_state_dict(ck["model"]); ref.eval()
print(f"flow mode={a['mode']} base={a['base']} code_bits={cb}")

tr, va, te = build_multitask_feeds(DATA, angular_dft=True, use_magnitude=True, seed=42)
loader = DataLoader(tr, batch_size=64, shuffle=True, drop_last=True)
lo, hi = code_range_over(net, loader, device, 10.0)
X, mag, noise, sig_p = collect_inputs(te, 1000, device, True, seed=42)
noisy = make_noisy(X, noise, sig_p, 10.0).to(device)
af_true = to_antenna_freq(_to_c(X), True, n_rows, n_cols)
r_perf = float(sumrate_vs_snr(af_true, af_true, 4, [30.0])[0])
z, h_bar = front_end(net, noisy, lo, hi, cb)
Xc = X.to(device)

def frac(af):
    return float(sumrate_vs_snr(af_true, af, 4, [30.0])[0]) / r_perf

print(f"{'method':<20}{'MU-MIMO %':>11}{'recon NMSE dB':>15}")
af_mse = to_antenna_freq(_to_c(h_bar), True, n_rows, n_cols)
nm_mse = 10*np.log10(nmse_per_sample(h_bar, Xc).mean().item())
print(f"{'DL-MSE (h_bar)':<20}{100*frac(af_mse):>10.1f}%{nm_mse:>15.2f}")
for ns in [10, 25, 50, 100]:
    hf = ref.refine(h_bar, z, n_steps=ns)
    af = to_antenna_freq(_to_c(unit_frob(hf)), True, n_rows, n_cols)
    nm = 10*np.log10(nmse_per_sample(unit_frob(hf), Xc).mean().item())
    print(f"{'DL-flow n='+str(ns):<20}{100*frac(af):>10.1f}%{nm:>15.2f}")
for (pc, n3) in [(8, 64)]:
    g, _ = etype2_r16_reconstruct(to_antenna_freq(_to_c(noisy), True, n_rows, n_cols),
                                  n_rows, n_cols, param_comb=pc, n_sb=n3)
    print(f"{'eType-II 684b':<20}{100*frac(g):>10.1f}%")
