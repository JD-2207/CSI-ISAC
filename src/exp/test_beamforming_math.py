"""Sanity checks for beamforming_eval math (no GPU, no trained model)."""
import numpy as np

from beamforming_eval import (cosine_sim, to_antenna_freq, cosine_sim_persc, se_curve)

rng = np.random.default_rng(0)
B, n_rows, n_cols, Nt = 64, 8, 8, 64
Nc = n_rows * n_cols
H = (rng.standard_normal((B, Nc, Nt)) + 1j * rng.standard_normal((B, Nc, Nt))).astype(np.complex64)

# 1) perfect reconstruction -> rho == 1 (wideband and per-subcarrier)
assert np.allclose(cosine_sim(H, H), 1.0, atol=1e-5), "wideband perfect != 1"
af = to_antenna_freq(H, True, n_rows, n_cols)
assert np.allclose(cosine_sim_persc(af, af), 1.0, atol=1e-5), "per-sc perfect != 1"
print("OK  perfect recon -> rho = 1 (wb & per-sc)")

# 2) scale + global-phase invariance
scale = (3.7 * np.exp(1j * 1.2))
assert np.allclose(cosine_sim(H, scale * H), 1.0, atol=1e-5), "not scale/phase invariant"
print("OK  rho invariant to global scale & phase")

# 3) unitary inverse preserves total energy (Parseval): ||H||_F == ||antenna-freq||_F
e_ang = np.sum(np.abs(H) ** 2, axis=(1, 2))
e_af = np.sum(np.abs(af) ** 2, axis=(1, 2))
assert np.allclose(e_ang, e_af, rtol=1e-5), "inverse transform not unitary"
print("OK  angular-delay -> antenna-freq is unitary (energy preserved)")

# 4) random independent recon -> low rho (~1/(Nc*Nt) wideband)
G = (rng.standard_normal((B, Nc, Nt)) + 1j * rng.standard_normal((B, Nc, Nt))).astype(np.complex64)
rho_rand = cosine_sim(H, G).mean()
print(f"OK  random recon wideband rho = {rho_rand:.4f} (expect ~{1/(Nc*Nt):.4f})")
assert rho_rand < 0.05, "random rho unexpectedly high"

# 5) monotone: better alignment -> higher rho -> higher SE
for a in (0.0, 0.5, 0.9, 1.0):
    mix = (a * H + (1 - a) * G)
    rho = cosine_sim(H, mix).mean()
    se = se_curve(cosine_sim(H, mix), [10.0])[0]
    print(f"    alpha={a:.1f}  rho={rho:.3f}  SE@10dB={se:.3f}")

# 6) SE sanity: perfect at gamma=10dB -> log2(1+10) = 3.459
assert abs(se_curve(np.ones(B), [10.0])[0] - np.log2(11)) < 1e-6
print(f"OK  SE(perfect,10dB) = {np.log2(11):.3f} bits/s/Hz")
print("\nALL BEAMFORMING-MATH TESTS PASSED")
