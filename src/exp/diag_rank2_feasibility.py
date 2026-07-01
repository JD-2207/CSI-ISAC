"""Tier-4 feasibility probe: does Munich RT yield USABLE rank-2 UE channels (dual-pol)?

Tier-4 (rank>1) only pays off if real UEs actually have a usable 2nd spatial layer. A single
DUAL-POLARIZED UE antenna (V+H, 2 ports) is the canonical rank-2 source: the two pol ports see
the same geometry but decorrelate through cross-polar coupling (XPD) + angular spread, so the
per-subcarrier channel H_f in C^{2 x 64} can have TWO significant singular values. In pure LOS
with one dominant non-depolarizing path the ports stay correlated (rank-deficient); rich NLOS
depolarizes -> rank-2. So this probe measures, per UE (split LOS/NLOS):

  * sigma2/sigma1  : 2nd-vs-1st singular-value ratio per subcarrier (rank-2 strength, 0..1).
  * layer-2 capacity share : at a nominal SNR, fraction of log-det MIMO capacity carried by the
    2nd eigenmode (water-filling-free, equal power) = the *operational* rank-2 payoff.

It does NOT modify the data generator: it reuses build_scene, overrides scene.rx_array to dual-pol,
traces a small UE batch, and analyzes the CFR. Decides whether the Tier-4 rank>1 regen is worth it.

  python exp/diag_rank2_feasibility.py [--n_ue 80] [--n_sub 128] [--pol cross]
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import sionna_rt_gen as g
from sionna.rt import PlanarArray, Receiver, subcarrier_frequencies


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_ue", type=int, default=80)
    ap.add_argument("--n_sub", type=int, default=128, help="subcarriers for the probe (rank is per-sc)")
    ap.add_argument("--pol", default="cross", choices=["cross", "VH"], help="UE dual-pol scheme")
    ap.add_argument("--snr_db", type=float, default=20.0, help="nominal SNR for the capacity-share metric")
    ap.add_argument("--azimuth_deg", type=float, default=None,
                    help="override gNB boresight azimuth (default 235=NLOS-only sector; ~60 gives a "
                         "LOS/NLOS mix, see los-coverage-orientation)")
    args = ap.parse_args()

    # Small single-gNB Munich config (defaults = the macro NLOS sector); keep path loss off-axis.
    cfg = g.RTSceneConfig(scene_name="munich", n_ue_total=args.n_ue, n_sub=args.n_sub,
                          cfr_chunk=16, batch_size=args.n_ue, save_toa=False)
    if args.azimuth_deg is not None:
        cfg.gnb_azimuth_deg = args.azimuth_deg
    scene, solver, _ = g.build_scene(cfg)
    # OVERRIDE the UE array to a single DUAL-POLARIZED element (2 ports) -- the rank-2 source.
    scene.rx_array = PlanarArray(num_rows=1, num_cols=1, vertical_spacing=0.5,
                                 horizontal_spacing=0.5, pattern="iso", polarization=args.pol)
    freqs = np.array(subcarrier_frequencies(num_subcarriers=cfg.n_sub,
                                            subcarrier_spacing=cfg.subcarrier_spacing))

    ue_xy = g.sample_positions(cfg, scene, args.n_ue, np.random.default_rng(cfg.seed))
    names = []
    for i, (x, y) in enumerate(ue_xy):
        scene.add(Receiver(f"rx{i}", position=[float(x), float(y), cfg.ue_height]))
        names.append(f"rx{i}")
    paths = solver(scene, max_depth=cfg.max_depth, los=True,
                   specular_reflection=cfg.specular_reflection,
                   diffuse_reflection=cfg.diffuse_reflection, refraction=cfg.refraction,
                   synthetic_array=cfg.synthetic_array, seed=cfg.seed)
    h = g._cfr_chunked(paths, freqs, cfg.normalize_cfr, cfg.cfr_chunk)
    # h: (num_rx=B, num_rx_ant=2, num_tx=1, num_tx_ant=64, num_time=1, n_sub)
    print(f"CFR shape {h.shape} (expect num_rx_ant=2 for dual-pol)")
    h = h[:, :, 0, :, 0, :]                              # -> (B, 2, 64, n_sub)
    los = g._los_flags(paths, [cfg.gnb_specs[0]["pos"]], ue_xy, cfg.ue_height, cfg.los_tol_ns * 1e-9)
    for n in names:
        scene.remove(n)

    # keep reached UEs
    power = np.sum(np.abs(h) ** 2, axis=(1, 2, 3))
    keep = power > 0
    h, los = h[keep], np.asarray(los)[keep]
    B = h.shape[0]
    if B == 0:
        print("no reached UEs"); return

    snr_lin = 10 ** (args.snr_db / 10.0)
    r2_ratio = np.zeros(B)          # median over sc of sigma2/sigma1
    cap_share = np.zeros(B)         # median over sc of layer-2 capacity share
    for u in range(B):
        Hf = np.transpose(h[u], (2, 0, 1))              # (n_sub, 2, 64)
        s = np.linalg.svd(Hf, compute_uv=False)         # (n_sub, 2) descending
        s1, s2 = s[:, 0], s[:, 1]
        ratio = np.where(s1 > 0, s2 / np.clip(s1, 1e-12, None), 0.0)
        # HONEST fixed-power per-eigenmode capacity: the UE's MEAN total gain sets its SNR ref, then
        # split power EQUALLY (P/2) across the 2 modes -> the weak 2nd mode keeps its true (small)
        # gain. (Do NOT renormalize each mode to equal average gain -- that inflates the weak layer.)
        g2 = s ** 2                                     # (n_sub, 2) eigen-gains
        gref = max(float(g2.sum(axis=1).mean()), 1e-12) # mean total gain over this UE's subcarriers
        cap = np.log2(1.0 + snr_lin * (g2 / gref) / 2.0)  # (n_sub, 2)
        share = cap[:, 1] / np.clip(cap.sum(axis=1), 1e-12, None)
        r2_ratio[u] = np.median(ratio)
        cap_share[u] = np.median(share)

    def block(name, mask):
        if mask.sum() == 0:
            print(f"  {name:<6} n=0"); return
        rr, cs = r2_ratio[mask], cap_share[mask]
        print(f"  {name:<6} n={mask.sum():<4} sigma2/sigma1 p50 {np.median(rr):.3f} "
              f"p10 {np.percentile(rr,10):.3f} p90 {np.percentile(rr,90):.3f} | "
              f"layer-2 cap-share p50 {np.median(cs):.3f} (frac UEs share>0.15: "
              f"{np.mean(cs>0.15):.2f})")

    print(f"\n=== Rank-2 feasibility (dual-pol '{args.pol}' UE, {B} UEs, SNR {args.snr_db:.0f} dB) ===")
    print("  sigma2/sigma1 ~1 => strong rank-2; ~0 => rank-1. cap-share = 2nd-layer capacity fraction.")
    block("ALL", np.ones(B, bool))
    block("LOS", los)
    block("NLOS", ~los)
    m = np.median(cap_share[~los] if (~los).any() else cap_share)
    verdict = ("RANK-2 USABLE (2nd layer carries real capacity) -> Tier-4 worthwhile"
               if m > 0.12 else
               f"MARGINAL RANK-2 (2nd-layer cap-share {m:.2f} at {args.snr_db:.0f} dB) -> "
               "effectively rank-1 at this SNR; rank>1 study needs higher SNR / richer scatter / "
               "polarized-variant check (see plan)")
    print(f"\n  VERDICT: {verdict}")


if __name__ == "__main__":
    main()
