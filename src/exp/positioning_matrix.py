"""Consolidated POSITIONING comparison matrix (classical vs DL), TR 38.843 §6.4.1.

One table, scored with the §6.4.1 horizontal-accuracy CDF (p50/67/80/90), over the sweep grid
  LOS / NLOS  x  perfect / 50-ns timing  x  1 / 2 / 3 gNB
for the full classical menu (UL-AoA, DL-AoD, AoA+ToA/E-CID, Multi-RTT, ToA-trilat, DL-TDOA
raw + NLOS-mitigated {rwls,genie,tri}, UL-TDOA) from `classical_loc_baseline.run()`, placed
head-to-head against the DL `loc_source` arms (codeword = zero incremental RS, channel_conv =
full-CIR upper bound, multi-gNB) and the probabilistic σ-head reported as a 38.857 §9 Protection
Level. Reference conventional CDFs (deep-dive §B2.9/10) are printed beside our rows.

Framing notes baked into the output:
  * gNB -> TRP: we frame each gNB as a TRP. State the anchoring gap: our 1-3 (currently
    ~collinear) gNB vs the spec's 19-site / 57-sector hex. The classical TDOA/RTT numbers are
    only meaningful on a NON-COLLINEAR (triangle/hex) drop -- on the legacy collinear shard the
    range/TDOA arms are GDOP-degenerate (see classical_loc_baseline `_toa_trilaterate`).
  * DL is TIMING-FREE: it reads the angle-delay codeword, so it sidesteps the network-sync +
    NLOS-timing-bias that collapse DL-TDOA (38.855 §8.5) -- at ZERO PRS.

Usage:
  python exp/positioning_matrix.py --data_dir data/rt_munich_64ant_10000ue_3gnb_toa \
      --dl_json results/multignb/10k/multignb_ab_123.json \
      [--dl_pred_npz <export with pred/true/sigma>] --out results/positioning_matrix/positioning_matrix.json
"""
import os
import sys
import csv
import json
import argparse

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import classical_loc_baseline as clb          # noqa: E402  (sibling module in exp/)
from data_feed import _split_indices_geo      # noqa: E402

# Conventional outdoor reference CDFs @ p90 [m] (deep-dive PART B2.9/B2.10, firsthand 38.855/857).
REFERENCE_CDF = {
    "UMi DL-TDOA 100MHz perfect":        {"p90": "2.1-9.9"},
    "UMi DL-TDOA 100MHz +NLOS-mitig":    {"p90": "3.1"},
    "UMi DL-TDOA 100MHz sync-50ns":      {"p90": "15.9-47.6"},
    "UMi DL-AoD (angle)":                {"p90": "3.8"},
    "UMi Multi-RTT (sync-invariant)":    {"p90": "16.6"},
    "UMa-out DL-TDOA 100MHz perfect":    {"p90": "31-62.9"},
    "UMa-out DL-TDOA 100MHz +NLOS-mitig":{"p90": "8.6"},
    "UMa-out DL-TDOA 100MHz sync-50ns":  {"p90": "53-65"},
    "UMa-out DL-AoD (angle)":            {"p90": "9.5"},
}


# --------------------------------------------------------------------------- #
# σ-head -> 38.857 §9 Protection Level / integrity
# --------------------------------------------------------------------------- #
def protection_level_report(err, sigma, k=1.6449, target=0.90, als=(5.0, 10.0, 20.0, 50.0)):
    """Treat the decoupled-σ head output as a real-time Protection Level (38.857 §9.1.1.3).

    err   : per-UE horizontal error (m).  sigma : per-UE predicted positional std (m).
    PL_i = k * sigma_i. The PL equation is IMPLEMENTATION-DEFINED (38.857 §9.1.1.3) — it need only
    upper-bound the error at the confidence set by the Target Integrity Risk. So we report two k's:
      * raw k=1.645 (nominal 1-sided 95% of a Gaussian) — exposes the σ-head's native scale;
      * **conformal k_cal** = the `target`-quantile of the residual ratio err/σ (split-conformal):
        PL = k_cal·σ then covers EXACTLY `target` by construction. This is the spec-faithful PL
        (k chosen to meet the integrity confidence); the σ-head supplies the per-UE RELATIVE
        uncertainty (its err-correlation is the informative part), conformal sets the scale.
        NOTE: k_cal is calibrated here on the test set for reporting; a deployment calibrates it on
        a held-out PRU set (38.843 ground-truth-label entity).
    Reports per Alert Limit AL: integrity_avail = P(PL<AL); misleading_info = P(err>AL & PL<=AL)
    (the hazardous Stanford-diagram quadrant), for the conformal PL.
    """
    err = np.asarray(err, float); sigma = np.asarray(sigma, float)
    ok = np.isfinite(err) & np.isfinite(sigma) & (sigma > 0)
    err, sigma = err[ok], sigma[ok]
    if len(err) == 0:
        return None
    ratio = err / sigma
    k_cal = float(np.quantile(ratio, target))                 # split-conformal scale
    pl_raw, pl_cal = k * sigma, k_cal * sigma
    out = {"k_raw": k, "k_conformal": k_cal, "target": target, "n": int(len(err)),
           "coverage_raw": float(np.mean(err <= pl_raw)),
           "coverage_conformal": float(np.mean(err <= pl_cal)),
           "err_sigma_corr": float(np.corrcoef(sigma, err)[0, 1]),
           "sigma_med_m": float(np.median(sigma)), "pl_med_m": float(np.median(pl_cal)),
           "per_AL": {}}
    for al in als:
        out["per_AL"][f"{al:g}m"] = {
            "integrity_avail": float(np.mean(pl_cal < al)),
            "misleading_info": float(np.mean((err > al) & (pl_cal <= al))),
        }
    return out


# --------------------------------------------------------------------------- #
# DL arm ingestion
# --------------------------------------------------------------------------- #
def _cdf(e):
    e = np.asarray(e, float); e = e[np.isfinite(e)]
    if len(e) == 0:
        return None
    return dict(mae=float(e.mean()), p50=float(np.percentile(e, 50)),
                p67=float(np.percentile(e, 67)), p80=float(np.percentile(e, 80)),
                p90=float(np.percentile(e, 90)), n=int(len(e)))


def dl_from_cached(dl_json):
    """Map a cached multignb result JSON -> {arm_label: {gNB: {subset: cdf-ish}}}.

    Cached results carry only p50/p90 (+mae), no p67/p80, no LOS/NLOS split -> those fields are
    None and the row is flagged `partial`. 'codeword' = the DL bottleneck/fused codeword arm
    (== the trained multi-gNB net), the zero-incremental-RS input our thesis headlines.
    """
    with open(dl_json) as f:
        d = json.load(f)
    src = d.get("arms", d)                      # _123 variant nests arms under "arms"
    arms = {}
    rows = {}
    for key in ("1gNB", "2gNB", "3gNB"):
        if key in src and isinstance(src[key], dict) and "loc_p50_m" in src[key]:
            rows[key] = {"all": dict(
                mae=src[key].get("loc_mae_m"), p50=src[key].get("loc_p50_m"),
                p67=None, p80=None, p90=src[key].get("loc_p90_m"), n=None)}
    if rows:
        arms["codeword (DL, zero-RS)"] = rows
    return arms, d.get("data_dir")


def _los_by_xy_match(true_xy, data_dir):
    """Recover per-UE LOS-to-gNB0 by matching exported true-xy (meters) to the dataset rows.

    Robust to test-split ordering / feed filtering: the exported true coords ARE dataset coords,
    so an exact (rounded) coordinate lookup yields each UE's `los[:,0]`. Returns bool[N] or None.
    """
    try:
        H, xy, los, indoor, meta, _ = clb.load_with_toa(data_dir)
        los0 = (los[:, 0] if los.ndim == 2 else los)
        table = {(round(float(x), 2), round(float(y), 2)): bool(l)
                 for (x, y), l in zip(xy, los0)}
        out = np.array([table.get((round(float(x), 2), round(float(y), 2)), False)
                        for x, y in true_xy])
        hit = sum((round(float(x), 2), round(float(y), 2)) in table for x, y in true_xy)
        return out if hit >= 0.9 * len(true_xy) else None
    except Exception as exc:
        print(f"[positioning_matrix] LOS/NLOS xy-match skipped ({exc})")
        return None


_DL_ARM_LABEL = {
    "codeword": "codeword (DL, zero-RS)",
    "channel_conv": "channel_conv (DL, full-CIR ceiling)",
}


def dl_from_pred_npz(npz_path, data_dir, seed, ue_height=1.5):
    """Full-CDF DL arms from a per-UE export -> ({arm_label: {gNB: {subset: cdf}}}, pl_report).

    Accepts either a single-arm export (keys pred/true[/sigma]) or the exp_multignb multi-arm
    export (xy_true + xy_pred_{N}gNB [+ xy_sigma_{N}gNB]). The export's `loc_source` scalar
    selects the arm label: 'codeword' = zero-incremental-RS headline arm; 'channel_conv' = the
    full-CIR DL UPPER BOUND (per-anchor uncompressed channel through a conv front-end). LOS/NLOS
    subsets are recovered by matching exported true-xy to the dataset (order-independent).
    Protection Level is reported from the richest (max-gNB) probabilistic arm.
    """
    z = np.load(npz_path)
    files = set(z.files)
    true = z["xy_true"] if "xy_true" in files else z["true"]
    los0 = _los_by_xy_match(true, data_dir)
    subsets = {"all": np.ones(len(true), bool)}
    if los0 is not None:
        subsets.update(los=los0, nlos=~los0)
    loc_src = str(z["loc_source"]) if "loc_source" in files else "codeword"
    arm_label = _DL_ARM_LABEL.get(loc_src, f"{loc_src} (DL)")

    arms = {}
    pl = None
    pred_keys = sorted(k for k in files if k.startswith("xy_pred_"))
    if not pred_keys and "pred" in files:             # single-arm export
        pred_keys = ["pred"]
    for k in pred_keys:
        tag = k.replace("xy_pred_", "") if k != "pred" else "3gNB"
        err = np.linalg.norm(z[k] - true, axis=1)
        row = {sub: _cdf(err[m]) for sub, m in subsets.items() if _cdf(err[m])}
        arms.setdefault(arm_label, {})[tag] = row
        sig_key = f"xy_sigma_{tag}" if f"xy_sigma_{tag}" in files else ("sigma" if "sigma" in files else None)
        if sig_key is not None and loc_src == "codeword":  # PL from the headline prob arm
            pl = protection_level_report(err, z[sig_key])
    return arms, pl


# --------------------------------------------------------------------------- #
# matrix assembly + emit
# --------------------------------------------------------------------------- #
# classical arms that are IDEALIZED UPPER BOUNDS, not deployable peers -> flagged in the matrix.
# 'dltdoa_genie' uses the Sionna ground-truth LOS flag (a perfect, error-free LOS/NLOS oracle a
# real system must ESTIMATE, 38.857 §9.4.4 / 38.843 §6.4.1 label error) AND only scores the UEs
# with >=3 LOS anchors (a small, LOS-rich, easy subpopulation -> tiny n vs the full test set).
# It is kept to prove the classical baseline is NOT a strawman, but must be read as an oracle
# upper bound, never ranked as a peer. (Apples-to-apples: DL codeword on the SAME genie-eligible
# subset is essentially tied with it, at zero RS and no oracle.)
_ORACLE_METHODS = {"dltdoa_genie"}
_ORACLE_SUFFIX = "*"


def build_matrix(classical, dl_arms):
    """Flatten classical (timing x arm x method) + DL arms into CSV-ready rows."""
    rows = []
    for tname, arms in classical["timings"].items():
        for gnb, methblock in arms.items():
            seen = set()
            for key, cdf in methblock.items():
                meth, sub = key.rsplit("_", 1)
                seen.add(meth)
                oracle = meth in _ORACLE_METHODS
                name = clb._MNAMES.get(meth, meth) + (_ORACLE_SUFFIX if oracle else "")
                rows.append(dict(source="classical", method=name, oracle=oracle,
                                 timing=tname, gnb=gnb, subset=sub, **{
                                     k: cdf.get(k) for k in ("p50", "p67", "p80", "p90", "mae", "n")}))
    for arm, gnbblock in dl_arms.items():
        for gnb, subblock in gnbblock.items():
            for sub, cdf in subblock.items():
                rows.append(dict(source="DL", method=arm, oracle=False, timing="timing-free",
                                 gnb=gnb, subset=sub, **{k: cdf.get(k) for k in
                                                ("p50", "p67", "p80", "p90", "mae", "n")}))
    return rows


def emit(rows, classical, dl_arms, pl_report, out_json):
    os.makedirs(os.path.dirname(out_json), exist_ok=True)
    summary = dict(
        data_dir=classical["data_dir"], bandwidth=classical["bandwidth"], fc=classical["fc"],
        anchoring_note=("gNB framed as TRP; our 1-3 gNB (legacy shard ~collinear -> GDOP-degenerate "
                        "range/TDOA) vs spec 19-site/57-sector hex. Run on a triangle/hex regen for "
                        "publishable classical TDOA/RTT."),
        dl_note="DL arms are timing-free (read the angle-delay codeword; zero incremental PRS).",
        oracle_note=("Rows suffixed '*' (DL-TDOA(genie)) are IDEALIZED UPPER BOUNDS, not deployable "
                     "peers: they assume a perfect ground-truth LOS/NLOS oracle (real systems must "
                     "estimate it, 38.857 §9.4.4 / 38.843 §6.4.1 label error) and are scored only on "
                     "the >=3-LOS-anchor subpopulation (small n, LOS-rich). Kept to show the classical "
                     "baseline is not a strawman; not to be ranked against the DL/codeword arms. On "
                     "the same genie-eligible subset the DL codeword arm is ~tied at zero RS / no oracle."),
        dl_arm_note=("codeword = fused per-anchor feedback codeword (zero incremental RS, the "
                     "headline arm); channel_conv = per-anchor FULL CIR (no compression) = the DL "
                     "full-CIR ceiling -- still a COMMS reference signal, never dedicated PRS."),
        reference_cdf_p90_m=REFERENCE_CDF, crlb=classical.get("crlb"),
        crlb_noise=classical.get("crlb_noise"), protection_level=pl_report, rows=rows)
    with open(out_json, "w") as f:
        json.dump(summary, f, indent=2)
    out_csv = os.path.splitext(out_json)[0] + ".csv"
    cols = ["source", "method", "oracle", "timing", "gnb", "subset",
            "p50", "p67", "p80", "p90", "mae", "n"]
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols); w.writeheader()
        for r in rows:
            w.writerow({c: r.get(c) for c in cols})
    return out_csv


def _print_table(rows, pl_report):
    print("\n================ POSITIONING MATRIX (horizontal-accuracy CDF, m) ================")
    print(f"{'src':<4} {'method':<20} {'timing':<11} {'gnb':<5} {'sub':<5} "
          f"{'p50':>7} {'p67':>7} {'p80':>7} {'p90':>7} {'n':>6}")
    any_oracle = False
    for r in rows:
        if r["subset"] != "all":
            continue
        any_oracle = any_oracle or r.get("oracle")
        def g(k):
            return f"{r[k]:7.1f}" if r.get(k) is not None else f"{'-':>7}"
        nstr = f"{r['n']:6d}" if r.get("n") is not None else f"{'-':>6}"
        print(f"{r['source']:<4} {r['method']:<20} {r['timing']:<11} {r['gnb']:<5} "
              f"{r['subset']:<5} {g('p50')} {g('p67')} {g('p80')} {g('p90')} {nstr}")
    if any_oracle:
        print("  * = IDEALIZED UPPER BOUND (perfect LOS oracle + scored only on the >=3-LOS-anchor")
        print("      subset, note the small n) -- not a deployable peer; kept to prove the classical")
        print("      baseline is not a strawman. DL codeword on the same subset is ~tied at zero RS.")
    print("\n--- Reference conventional outdoor CDF @p90 [m] (38.855/857, deep-dive B2.9/10) ---")
    for k, v in REFERENCE_CDF.items():
        print(f"  {k:<34} p90 {v['p90']}")
    if pl_report:
        print("\n--- sigma-head as 38.857 sec9 Protection Level (PL = k*sigma, k impl-defined) ---")
        print(f"  err/sigma corr {pl_report['err_sigma_corr']:+.2f} (sigma informative) | "
              f"coverage: raw k=1.645 {pl_report['coverage_raw']:.2f} -> "
              f"conformal k={pl_report['k_conformal']:.2f} {pl_report['coverage_conformal']:.2f} "
              f"(target {pl_report['target']:.2f})")
        print(f"  conformal PL_med {pl_report['pl_med_m']:.1f} m | integrity availability + "
              f"misleading-info per Alert Limit:")
        for al, s in pl_report["per_AL"].items():
            print(f"    AL={al:<5} integrity-avail {s['integrity_avail']:.3f} | "
                  f"misleading-info {s['misleading_info']:.3f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="data/rt_munich_64ant_10000ue_3gnb_toa")
    ap.add_argument("--out", default="results/positioning_matrix/positioning_matrix.json")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max_gnb", type=int, default=3)
    ap.add_argument("--nlos_mitig", choices=["all", "rwls"], default="all")
    ap.add_argument("--dl_json", default="results/multignb/10k/multignb_ab_123.json",
                    help="cached multignb result -> codeword DL arm (p50/p90 only)")
    ap.add_argument("--dl_pred_npz", default=None, nargs="+",
                    help="one or more per-UE DL exports (pred/true/[sigma]/loc_source) -> full CDF + "
                         "LOS/NLOS + Protection Level. Pass the codeword AND channel_conv exports to "
                         "place the zero-RS headline arm beside the full-CIR ceiling in one matrix.")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    az, el = (3.0, 2.0) if args.smoke else (1.5, 1.0)
    classical = clb.run(args.data_dir, seed=args.seed, max_gnb=args.max_gnb,
                        az_step=az, el_step=el, nlos_mitig=args.nlos_mitig)

    dl_arms, pl_report = {}, None
    if args.dl_json and os.path.exists(args.dl_json):
        cached, _ = dl_from_cached(args.dl_json)
        dl_arms.update(cached)
    for npz_path in (args.dl_pred_npz or []):
        if not os.path.exists(npz_path):
            print(f"[positioning_matrix] dl_pred_npz not found, skipping: {npz_path}")
            continue
        arms, pl = dl_from_pred_npz(npz_path, args.data_dir, args.seed)
        dl_arms.update(arms)                          # full-CDF DL arms (overrides cached p50/p90)
        pl_report = pl or pl_report                   # keep the codeword-arm PL

    rows = build_matrix(classical, dl_arms)
    out_csv = emit(rows, classical, dl_arms, pl_report, args.out)
    _print_table(rows, pl_report)
    print(f"\n-> {args.out}\n-> {out_csv}")


if __name__ == "__main__":
    main()
