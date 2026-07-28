"""Unit tests for the MU-MIMO RZF sum-rate metric (mu_mimo_eval.rzf_sumrate).

Closes the gap found in the code-vs-literature audit: test_beamforming_math.py only
covered the SINGLE-USER path (cosine/SE/Parseval); the RZF precoder + sum-rate that
underpins every §4c result had no test. Checks the defining RZF semantics:
  1. Perfect CSI nulls inter-user interference (off-diagonal of the effective channel
     Hᴴ W → ~0; SINR ≫ that of a random reconstruction).
  2. Interference-limited signature: with PERFECT CSI, sum-rate keeps growing with SNR
     (RZF→ZF nulls interference); with IMPERFECT CSI it saturates (residual leakage
     sets a floor) — the exact mechanism the thesis relies on.
  3. Monotonicity: reconstruction closer to the true channel → higher sum-rate.
  4. Perfect CSI ≥ any imperfect reconstruction.
Run (no GPU, no model):  python exp/test_mu_mimo_rzf.py
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from mu_mimo_eval import rzf_sumrate

rng = np.random.default_rng(0)
G, Nt, K = 300, 64, 8
H = (rng.standard_normal((G, Nt, K)) + 1j * rng.standard_normal((G, Nt, K))).astype(np.complex128)
Hrand = (rng.standard_normal((G, Nt, K)) + 1j * rng.standard_normal((G, Nt, K))).astype(np.complex128)


def db(x):
    return 10 ** (x / 10.0)


def offdiag_leakage(Htrue, Hhat, snr_lin):
    """Mean ratio of inter-user interference power to signal power of the RZF precoder."""
    Gp, Nt_, Kk = Hhat.shape
    reg = Kk / snr_lin
    HhH = np.einsum("gak,gam->gkm", np.conj(Hhat), Hhat)
    W = np.einsum("gak,gkm->gam", Hhat, np.linalg.inv(HhH + reg * np.eye(Kk)[None]))
    pw = np.sum(np.abs(W) ** 2, axis=(1, 2), keepdims=True) + 1e-12
    W = W * np.sqrt(snr_lin / pw)
    Heff = np.einsum("gak,gam->gkm", np.conj(Htrue), W)            # (G,K,K)
    sig = np.abs(np.einsum("gkk->gk", Heff)) ** 2
    interf = np.sum(np.abs(Heff) ** 2, axis=2) - sig
    return float((interf / (sig + 1e-12)).mean())


# 1) perfect CSI nulls interference vs random recon ---------------------------
snr = db(30)
leak_perf = offdiag_leakage(H, H, snr)
leak_rand = offdiag_leakage(H, Hrand, snr)
print(f"interf/signal: perfect CSI {leak_perf:.2e}  |  random recon {leak_rand:.2e}")
assert leak_perf < 1e-2, "perfect-CSI RZF did not null interference"
assert leak_rand > leak_perf * 10, "random recon should leak far more than perfect"
print("OK  perfect CSI nulls inter-user interference (random leaks >>)")

# 2) interference-limited signature: perfect grows with SNR, imperfect saturates
Hmix = 0.6 * H + 0.4 * Hrand                                       # imperfect reconstruction
r_perf_30 = rzf_sumrate(H, H, db(30))[0].mean()
r_perf_50 = rzf_sumrate(H, H, db(50))[0].mean()
r_imp_30 = rzf_sumrate(H, Hmix, db(30))[0].mean()
r_imp_50 = rzf_sumrate(H, Hmix, db(50))[0].mean()
print(f"sum-rate 30→50 dB: perfect {r_perf_30:.1f}→{r_perf_50:.1f} (+{r_perf_50-r_perf_30:.1f})  "
      f"imperfect {r_imp_30:.1f}→{r_imp_50:.1f} (+{r_imp_50-r_imp_30:.1f})")
assert (r_perf_50 - r_perf_30) > 3 * (r_imp_50 - r_imp_30), \
    "perfect CSI should keep scaling with SNR while imperfect saturates"
print("OK  interference-limited: perfect scales with SNR, imperfect saturates (leakage floor)")

# 3) monotonicity: closer recon -> higher sum-rate ----------------------------
prev = -1e9
for a in (0.0, 0.3, 0.6, 0.9, 1.0):
    Hhat = a * H + (1 - a) * Hrand
    r = rzf_sumrate(H, Hhat, db(20))[0].mean()
    print(f"    alpha={a:.1f}  sum-rate@20dB = {r:.3f}")
    assert r >= prev - 1e-6, f"non-monotone at alpha={a}"
    prev = r
print("OK  better reconstruction -> higher sum-rate (monotone)")

# 4) perfect >= any imperfect --------------------------------------------------
assert rzf_sumrate(H, H, db(20))[0].mean() >= rzf_sumrate(H, Hmix, db(20))[0].mean()
print("OK  perfect CSI >= imperfect reconstruction")

print("\nALL MU-MIMO RZF TESTS PASSED")
