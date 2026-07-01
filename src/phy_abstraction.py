"""PHY abstraction (link-to-system mapping) for the trace-driven E2E evaluation.

Turns the per-user post-precoding SINR that `mu_mimo_eval.rzf_sumrate` already
produces (from reconstructed CSI) into an APPLICATION-visible delivered goodput,
the same way a system-level simulator (e.g. ns-3 5G-LENA `NrEesmErrorModel`,
arXiv 2001.10309) abstracts the PHY -- but as a few lines of numpy here, with no
simulator dependency. This is the "PHY abstraction is a formula, not a framework"
core of the Tier-A E2E harness.

Two stages:
  1. EESM effective-SINR  : combine the per-resource (subcarrier / RB) SINRs of a
     transport block into ONE effective SINR (3GPP's recommended single-beta ESM).
        SINR_eff = -beta * ln( mean_i exp(-SINR_i / beta) )
  2. Link adaptation       : pick the highest CQI/MCS whose required SINR <= SINR_eff
     (TS 38.214 CQI table; CQI = highest index with TB BLER <= 10%), then
        goodput = spectral_efficiency(MCS) * (1 - BLER(SINR_eff, MCS)).

FIDELITY KNOBS (honest, documented):
  * The MCS table is TS 38.214 Table 5.2.2.1-2 (64QAM, 10% BLER target) -- the
    canonical default CQI table. Swap in -3 (256QAM) / -5 (1024QAM) by replacing
    CQI_TABLE_64QAM. SE endpoints (0.1523 .. 5.5547) verified against the on-disk
    38.214 summary.
  * The per-CQI REQUIRED SINR + the BLER ramp default to an SINR-GAP approximation
    (req_sinr = gamma * (2^SE - 1); a sigmoid BLER around it). This is a defensible
    first cut, NOT spec BLER. For NR-exact BLER, pass measured per-MCS curves via
    `bler_curves=` (e.g. extracted from 5G-LENA's NrEesmT1 SINR->BLER LUTs) -- the
    interface is left open precisely so that swap is a data change, not a code change.
  * `beta` is the single EESM calibration constant (per-MCS in a fully calibrated
    model; one global value is the standard simplification and is fine for a
    COMPARATIVE study -- we report rates relative to perfect CSI, not absolute).

All SINRs are LINEAR unless suffixed _db. Run `python phy_abstraction.py --selftest`.
"""
from dataclasses import dataclass, field
from typing import Optional, Sequence

import numpy as np


# --- TS 38.214 Table 5.2.2.1-2 (CQI, 64QAM, target BLER 1e-1) --------------
# (modulation_order, code_rate x1024, spectral_efficiency [bits/s/Hz]).
# CQI index 0 = "out of range" (no transmission); rows below are CQI 1..15.
CQI_TABLE_64QAM = np.array([
    [2,   78, 0.1523],
    [2,  120, 0.2344],
    [2,  193, 0.3770],
    [2,  308, 0.6016],
    [2,  449, 0.8770],
    [2,  602, 1.1758],
    [4,  378, 1.4766],
    [4,  490, 1.9141],
    [4,  616, 2.4063],
    [6,  466, 2.7305],
    [6,  567, 3.3223],
    [6,  666, 3.9023],
    [6,  772, 4.5234],
    [6,  873, 5.1152],
    [6,  948, 5.5547],
], dtype=np.float64)


@dataclass
class PhyAbstraction:
    """Link-to-system mapping: per-resource SINR array -> delivered goodput."""
    cqi_table: np.ndarray = field(default_factory=lambda: CQI_TABLE_64QAM.copy())
    beta: float = 1.6                 # EESM single calibration constant (linear-SINR)
    target_bler: float = 0.10         # CQI selection BLER target (TS 38.214 §5.2.2.1)
    gap_db: float = 3.0               # SINR gap for the default required-SINR model
    bler_slope: float = 1.0           # steepness of the default sigmoid BLER ramp (per dB)
    bler_curves: Optional[object] = None  # optional callable (sinr_db, cqi_idx)->BLER

    def __post_init__(self):
        self.se = self.cqi_table[:, 2]                       # (Ncqi,)
        gap = 10.0 ** (self.gap_db / 10.0)
        # Default per-CQI required (linear) SINR from the gap model: SE = log2(1+SINR/gap).
        self._req_sinr = gap * (2.0 ** self.se - 1.0)        # (Ncqi,)
        self._req_sinr_db = 10.0 * np.log10(self._req_sinr)

    # --- stage 1: EESM effective SINR --------------------------------------
    def eesm(self, sinr_lin: np.ndarray, axis: int = -1) -> np.ndarray:
        """Effective SINR over the resource axis. sinr_lin: (..., n_res) linear.

        SINR_eff = -beta * ln( mean exp(-SINR/beta) ). Reduces to min for spread
        SINRs and to the common value when all equal (the two sanity bounds).
        """
        sinr_lin = np.asarray(sinr_lin, dtype=np.float64)
        m = np.mean(np.exp(-sinr_lin / self.beta), axis=axis)
        return -self.beta * np.log(np.clip(m, 1e-300, None))

    # --- stage 2: BLER + link adaptation -----------------------------------
    def bler(self, sinr_eff_lin: np.ndarray, cqi_idx: np.ndarray) -> np.ndarray:
        """BLER for the chosen CQI at the effective SINR.

        Default = sigmoid centered on the per-CQI required SINR (gap model). If
        `bler_curves` is supplied it OVERRIDES this (NR-exact measured LUTs).
        cqi_idx is 1-based (0 => out of range => BLER 1.0).
        """
        sinr_eff_lin = np.asarray(sinr_eff_lin, dtype=np.float64)
        cqi_idx = np.asarray(cqi_idx)
        out = np.ones_like(sinr_eff_lin, dtype=np.float64)   # cqi 0 -> outage
        sel = cqi_idx >= 1
        if not np.any(sel):
            return out
        sinr_db = 10.0 * np.log10(np.clip(sinr_eff_lin[sel], 1e-30, None))
        ci = cqi_idx[sel] - 1
        if self.bler_curves is not None:
            out[sel] = np.clip(self.bler_curves(sinr_db, ci), 0.0, 1.0)
        else:
            # Center the sigmoid so that AT the per-CQI selection threshold the BLER
            # equals target_bler (self-consistent with CQI = "highest MCS at <=10%
            # BLER"); BLER then falls below target as SINR rises above threshold.
            cushion_db = np.log(1.0 / self.target_bler - 1.0) / self.bler_slope
            margin_db = sinr_db - (self._req_sinr_db[ci] - cushion_db)
            out[sel] = 1.0 / (1.0 + np.exp(self.bler_slope * margin_db))
        return out

    def select_cqi(self, sinr_eff_lin: np.ndarray) -> np.ndarray:
        """Highest CQI whose required SINR <= effective SINR (0 if none). 1-based.

        Count of thresholds met = the (1-based) CQI index; 0 if below CQI-1. Uses a
        LEADING broadcast axis so the output shape exactly matches the input
        (a 0-d scalar stays 0-d; (G,) stays (G,)).
        """
        sinr_eff_lin = np.asarray(sinr_eff_lin, dtype=np.float64)
        req = self._req_sinr.reshape((-1,) + (1,) * sinr_eff_lin.ndim)  # (Ncqi, ...)
        meets = req <= sinr_eff_lin                                     # (Ncqi, ...)
        return meets.sum(axis=0).astype(int)

    def goodput(self, sinr_lin: np.ndarray, axis: int = -1):
        """End-to-end: per-resource SINR -> delivered spectral efficiency.

        Returns dict with effective SINR (dB), chosen CQI, BLER, and goodput
        (bits/s/Hz) = SE(CQI) * (1 - BLER). Goodput is the application-facing rate.
        """
        sinr_eff = self.eesm(sinr_lin, axis=axis)
        cqi = self.select_cqi(sinr_eff)
        bler = self.bler(sinr_eff, cqi)
        se = np.where(cqi >= 1, self.se[np.clip(cqi - 1, 0, len(self.se) - 1)], 0.0)
        gp = se * (1.0 - bler)
        return {
            "sinr_eff_db": 10.0 * np.log10(np.clip(sinr_eff, 1e-30, None)),
            "cqi": cqi,
            "bler": bler,
            "se_selected": se,
            "goodput": gp,
        }


# ------------------------------------------------------------------ selftest
def _selftest():
    phy = PhyAbstraction()
    print(f"CQI table: {len(phy.se)} rows, SE {phy.se[0]:.4f}..{phy.se[-1]:.4f} "
          f"b/s/Hz; req SINR {phy._req_sinr_db[0]:.1f}..{phy._req_sinr_db[-1]:.1f} dB")

    # 1) EESM bounds: all-equal -> that value; spread -> below the arithmetic mean.
    eq = phy.eesm(np.array([5.0, 5.0, 5.0, 5.0]))
    assert abs(eq - 5.0) < 1e-9, "EESM of equal SINRs must equal that SINR"
    spread = np.array([0.1, 0.1, 50.0, 50.0])
    assert phy.eesm(spread) < spread.mean(), "EESM must penalize SINR spread"
    print(f"EESM equal={eq:.3f} (=5) | spread eff={phy.eesm(spread):.3f} < mean={spread.mean():.1f} OK")

    # 2) Monotonicity: higher SINR -> >= CQI and >= goodput.
    sinrs_db = np.array([-10, -5, 0, 5, 10, 15, 20, 25, 30.0])
    sinr_lin = 10 ** (sinrs_db / 10.0)
    gp_prev, cqi_prev = -1.0, -1
    print("\n SINR(dB)  CQI  BLER   goodput(b/s/Hz)")
    for s_db, s in zip(sinrs_db, sinr_lin):
        r = phy.goodput(np.full((1, 48), s))   # 1 TB of 48 flat resources
        gp, cqi, bler = float(r["goodput"][0]), int(r["cqi"][0]), float(r["bler"][0])
        print(f" {s_db:>6.0f}   {cqi:>3d}  {bler:>5.2f}   {gp:>6.3f}")
        assert cqi >= cqi_prev, "CQI must be non-decreasing in SINR"
        assert gp >= gp_prev - 1e-9, "goodput must be non-decreasing in SINR"
        gp_prev, cqi_prev = gp, cqi
    assert int(phy.goodput(np.full((1, 48), 10 ** (-2.0)))["cqi"][0]) == 0  # deep low -> outage
    assert float(phy.goodput(np.full((1, 48), 10 ** 4.0))["goodput"][0]) > 5.0  # high -> near cap
    print("\nPHY-ABSTRACTION SELF-TEST PASSED (EESM bounds + monotone link adaptation)")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        _selftest()
    else:
        _selftest()
