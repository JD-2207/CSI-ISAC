import os, sys
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from multitask_train import mu_mimo_rate_loss, _antenna_freq_torch, _rzf_sumrate_torch
from beamforming_eval import to_antenna_freq
from mu_mimo_eval import rzf_sumrate

torch.manual_seed(0)
B, Nc, Nt, nr, ncl = 32, 64, 64, 8, 8
x = torch.randn(B, 2, Nc, Nt, requires_grad=True)
tgt = torch.randn(B, 2, Nc, Nt)

# 1) torch antenna-freq matches numpy to_antenna_freq
af_t = _antenna_freq_torch(x.detach(), nr, ncl, True).numpy()
Hc = x.detach().numpy()[:, 0] + 1j * x.detach().numpy()[:, 1]
af_n = to_antenna_freq(Hc, True, nr, ncl)
print("antenna-freq torch-vs-numpy max abs diff:", np.abs(af_t - af_n).max())

# 2) torch RZF matches numpy rzf_sumrate
G, K = 8, 4
Ht = torch.randn(G, Nt, K, dtype=torch.cfloat)
Hh = torch.randn(G, Nt, K, dtype=torch.cfloat)
r_t = _rzf_sumrate_torch(Ht, Hh, torch.tensor(100.0)).numpy()
r_n, _ = rzf_sumrate(Ht.numpy(), Hh.numpy(), 100.0)
print("RZF sum-rate torch-vs-numpy max diff:", np.abs(r_t - r_n).max())

# 3) loss + backward
loss = mu_mimo_rate_loss(x, tgt, nr, ncl, K=4, snr_db=20.0, sc_stride=8)
loss.backward()
print("loss:", float(loss), "| grad finite:", bool(torch.isfinite(x.grad).all()),
      "| grad norm:", float(x.grad.norm()))
loss0 = mu_mimo_rate_loss(tgt, tgt, nr, ncl, K=4, snr_db=20.0, sc_stride=8)
print("perfect-recon loss (should be ~0):", float(loss0))
