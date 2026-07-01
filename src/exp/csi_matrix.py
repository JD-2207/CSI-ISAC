"""Consolidated CSI / beamforming comparison matrix (classical vs DL), TR 38.843 §6.2.

The KPIs + baselines already exist (mu_mimo_eval.py, beamforming_baselines.py, exp_csi_repr.py,
sumrate_vs_k.py) and are validated -- the gap this fills is ONE consolidated, provenance-tagged
matrix output. It aggregates the per-experiment result JSONs into a single normalized table:

  classical { Rel-16 eType-II (faithful) @ overheads, CS-OMP, Perfect CSI, weak DFT/L=4 floor }
  x DL      { Option-2b explicit, Option-1b precoding target, code_bits sweep, recon_loss nmse/sgcs }

KPIs per row: SGCS, scale-inv NMSE (dB), per-user SE (mean / 5%-cell-edge / CDF), MU-MIMO
sum-rate-vs-K (pct-of-perfect at K), overhead bits + overhead-reduction %, enc+dec params + FLOPs.

The internally-consistent matched-overhead CORE is `exp_csi_repr` (one data_dir / K / feedback-SNR
/ 1024-bit budget, all KPIs + complexity); rows from other experiments (different data_dir / K /
metric) are kept with explicit provenance rather than silently merged. The sum-rate-vs-K curves
(same 100k_los15 data) enrich the matching methods. Headline carried through: the Option-1b
precoding target lifts the 5%-cell-edge SE (the one positive); rank-1 = §6.2.2.19 low end
(rank>1 = Tier-4, out of scope).

Usage:
  python exp/csi_matrix.py [--sources a.json b.json ...] --out results/csi_matrix/csi_matrix.json
"""
import os
import sys
import csv
import json
import argparse

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

DEFAULT_SOURCES = [
    "results/csi_repr/csi_repr_results.json",            # matched-overhead CORE (SGCS/NMSE/SE/params)
    "results/sumrate_vs_k/100k_los15/sumrate_vs_k.json",  # sum-rate-vs-K curves (same data)
    "results/beamforming/baselines_results.json",        # rho/SE classical table (eType-II/CS-OMP)
    "results/beamforming/mu_mimo_results.json",          # RZF sum-rate vs SNR (K-user)
]

# canonical method + config from each experiment's idiosyncratic labels
_CANON = {
    "Perfect CSI":       ("Perfect CSI", {}),
    "Raw noisy":         ("Raw noisy", {}),
    "Raw noisy (no DL)": ("Raw noisy", {}),
    "explicit:nmse":     ("DL Option-2b explicit", {"repr": "explicit", "loss": "nmse"}),
    "precoding:sgcs":    ("DL Option-1b precoding", {"repr": "precoding", "loss": "sgcs"}),
    "precoding:nmse":    ("DL Option-1b precoding", {"repr": "precoding", "loss": "nmse"}),
    "Rel-16 eType-II":   ("eType-II (faithful Rel-16)", {}),
    "DL reconstruction": ("DL reconstruction", {}),
}


def _canon(label):
    if label in _CANON:
        return _CANON[label]
    low = label.lower()
    if "etype" in low:
        return ("eType-II", {"note": label})
    if "cs-omp" in low:
        return ("CS-OMP", {"note": label})
    if low.startswith("dl"):
        return ("DL", {"note": label})       # e.g. 'DL 4-bit (1024b)'
    return (label, {})


def _row(source, data_dir, method, cfg, **kpis):
    r = dict(source=source, data_dir=os.path.basename(str(data_dir or "")),
             method=method, config=";".join(f"{k}={v}" for k, v in cfg.items()))
    r.update(kpis)
    return r


# --------------------------------------------------------------------------- #
# per-experiment normalizers (detected by signature keys)
# --------------------------------------------------------------------------- #
def from_csi_repr(d, fname):
    """exp_csi_repr: the matched-overhead core (SGCS/NMSE/SE mean+edge+CDF/overhead%/params)."""
    cx = d.get("complexity", {})
    rows = []
    for label, v in d.get("rows", {}).items():
        m, cfg = _canon(label)
        rows.append(_row("csi_repr", d.get("data_dir"), m, cfg,
                         bits=v.get("bits"), sgcs=v.get("sgcs"), nmse_db=v.get("nmse_db"),
                         se_mean=v.get("se_mean"), se_edge_5pct=v.get("se_edge"),
                         se_p5=(v.get("se_cdf") or {}).get("5"),
                         se_p50=(v.get("se_cdf") or {}).get("50"),
                         se_p95=(v.get("se_cdf") or {}).get("95"),
                         se_edge_pct=v.get("se_edge_pct"),
                         upt_avg_mbps=v.get("upt_avg_mbps"), upt_p5_mbps=v.get("upt_p5_mbps"),
                         upt_p50_mbps=v.get("upt_p50_mbps"), upt_avg_pct=v.get("upt_avg_pct"),
                         upt_edge_pct=v.get("upt_edge_pct"),
                         overhead_red_pct=v.get("overhead_red_pct"),
                         enc_params=cx.get("encoder_params"), dec_params=cx.get("decoder_params"),
                         enc_flops=cx.get("encoder_flops"), dec_flops=cx.get("decoder_flops"),
                         K=d.get("K"), feedback_snr=d.get("feedback_snr"),
                         matched_overhead=(v.get("bits") == d.get("bits")), provenance=fname))
    return rows


def from_sumrate_vs_k(d, fname):
    """sumrate_vs_k: per-method % of perfect-CSI sum-rate at selected K (interference-limited)."""
    klist = d.get("k_list", [])
    want = [k for k in (1, 4, 8, 16) if k in klist]
    rows = []
    perfect = d.get("perfect_capacity", [])
    for label, cur in d.get("curves", {}).items():
        m, cfg = _canon(label)
        hi = cur.get("sumrate_hi", [])
        pk = {f"sumrate_pctperfect_K{k}":
              (100.0 * hi[klist.index(k)] / perfect[klist.index(k)]
               if perfect and hi and perfect[klist.index(k)] else None)
              for k in want}
        rows.append(_row("sumrate_vs_k", d.get("data_dir"), m, cfg,
                         bits=d.get("bits", {}).get(label), K="sweep",
                         feedback_snr=d.get("feedback_snr"), provenance=fname, **pk))
    return rows


def from_baselines(d, fname):
    """beamforming_baselines: classical rho / SE-ref table (single-UE MRT), with bits."""
    rows = []
    for label, v in d.get("table", {}).items():
        m, cfg = _canon(label)
        rows.append(_row("baselines_rho", d.get("data_dir"), m, cfg,
                         bits=v.get("bits"), mean_rho=v.get("mean_rho"), rho_db=v.get("rho_db"),
                         se_ref=v.get("se"), se_pct=v.get("se_pct"), p10_rho=v.get("p10"),
                         feedback_snr=d.get("feedback_snr"), provenance=fname))
    return rows


def from_mu_mimo(d, fname):
    """mu_mimo_eval: RZF sum-rate vs SNR (K-user); take the top-SNR sum-rate per method."""
    sweep = d.get("snr_sweep", [])
    rows = []
    for label, curve in d.get("sumrate", {}).items():
        m, cfg = _canon(label)
        rows.append(_row("mu_mimo", d.get("data_dir"), m, cfg,
                         K=d.get("K"), feedback_snr=d.get("feedback_snr"),
                         sumrate_topSNR=(curve[-1] if curve else None),
                         snr_top=(sweep[-1] if sweep else None), provenance=fname))
    return rows


def normalize(path):
    with open(path) as f:
        d = json.load(f)
    fname = os.path.basename(path)
    if "rows" in d and "complexity" in d:
        return from_csi_repr(d, fname)
    if "curves" in d and "k_list" in d:
        return from_sumrate_vs_k(d, fname)
    if "table" in d and "se_gammas" in d:
        return from_baselines(d, fname)
    if "sumrate" in d and "snr_sweep" in d:
        return from_mu_mimo(d, fname)
    print(f"[csi_matrix] unrecognized schema, skipped: {fname}")
    return []


# --------------------------------------------------------------------------- #
# emit
# --------------------------------------------------------------------------- #
_COLS = ["source", "method", "config", "data_dir", "bits", "matched_overhead",
         "sgcs", "nmse_db", "se_mean", "se_edge_5pct", "se_edge_pct", "se_p5", "se_p50", "se_p95",
         "upt_avg_mbps", "upt_p5_mbps", "upt_p50_mbps", "upt_avg_pct", "upt_edge_pct",
         "overhead_red_pct", "sumrate_pctperfect_K1", "sumrate_pctperfect_K4",
         "sumrate_pctperfect_K8", "sumrate_pctperfect_K16", "mean_rho", "rho_db", "se_ref",
         "sumrate_topSNR", "enc_params", "dec_params", "enc_flops", "dec_flops",
         "K", "feedback_snr", "provenance"]


def emit(rows, out_json):
    os.makedirs(os.path.dirname(out_json), exist_ok=True)
    summary = dict(
        note=("Consolidated CSI/beamforming matrix. CORE (source=csi_repr) is the internally-"
              "consistent matched-overhead grid (one data_dir/K/feedback-SNR/1024-bit budget) with "
              "all KPIs + complexity; other sources kept with provenance (different data_dir/K/"
              "metric). KPIs: SE = full-buffer spectral-efficiency PROXY; UPT (upt_*) = the TR 38.843 "
              "§6.2.1 EVENTUAL KPI (FTP-1 link-to-system avg/5%-edge/CDF, % of Perfect-CSI). Rank-1 "
              "(n_rx=1) = TR 38.843 §6.2.2.19 low end; rank>1 = Tier-4 deferred."),
        headline=("Option-1b precoding target lifts 5%-cell-edge SE vs Option-2b explicit (the one "
                  "positive); see se_edge_5pct/se_edge_pct on the DL Option-1b vs Option-2b rows."),
        rows=rows)
    with open(out_json, "w") as f:
        json.dump(summary, f, indent=2)
    out_csv = os.path.splitext(out_json)[0] + ".csv"
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=_COLS, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)
    return out_csv


def _print(rows):
    core = [r for r in rows if r["source"] == "csi_repr"]
    print("\n=========== CSI MATRIX — matched-overhead CORE (exp_csi_repr) ===========")
    print(f"{'method':<26} {'cfg':<22} {'bits':>5} {'sgcs':>6} {'nmse':>7} "
          f"{'se_mean':>8} {'edge5%':>7} {'edge%':>6}")
    for r in core:
        def g(k, f="{:.3f}"):
            return f.format(r[k]) if r.get(k) is not None else "-"
        print(f"{r['method']:<26} {r['config']:<22} {str(r.get('bits') or '-'):>5} "
              f"{g('sgcs'):>6} {g('nmse_db','{:.1f}'):>7} {g('se_mean','{:.3f}'):>8} "
              f"{g('se_edge_5pct','{:.3f}'):>7} {g('se_edge_pct','{:.0f}'):>6}")
    if any(r.get("upt_avg_mbps") is not None for r in core):
        print("\n--- EVENTUAL KPI: FTP-1 UPT (Mbit/s) + % of Perfect-CSI (avg / 5%-edge) ---")
        print(f"{'method':<26} {'cfg':<22} {'UPTavg':>7} {'UPTp5':>7} {'avg%':>6} {'edge%':>6}")
        for r in core:
            def g(k, f="{:.1f}"):
                return f.format(r[k]) if r.get(k) is not None else "-"
            print(f"{r['method']:<26} {r['config']:<22} {g('upt_avg_mbps'):>7} "
                  f"{g('upt_p5_mbps'):>7} {g('upt_avg_pct','{:.0f}'):>6} {g('upt_edge_pct','{:.0f}'):>6}")
    sk = [r for r in rows if r["source"] == "sumrate_vs_k"]
    if sk:
        print("\n--- sum-rate as % of perfect-CSI (interference-limited, vs K) ---")
        print(f"{'method':<26} {'bits':>6} {'K1':>6} {'K4':>6} {'K8':>6} {'K16':>6}")
        for r in sk:
            def g(k):
                return f"{r[k]:.0f}" if r.get(k) is not None else "-"
            print(f"{r['method']:<26} {str(r.get('bits') or '-'):>6} "
                  f"{g('sumrate_pctperfect_K1'):>6} {g('sumrate_pctperfect_K4'):>6} "
                  f"{g('sumrate_pctperfect_K8'):>6} {g('sumrate_pctperfect_K16'):>6}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sources", nargs="*", default=DEFAULT_SOURCES)
    ap.add_argument("--out", default="results/csi_matrix/csi_matrix.json")
    args = ap.parse_args()
    rows = []
    for p in args.sources:
        if os.path.exists(p):
            rows += normalize(p)
        else:
            print(f"[csi_matrix] missing source: {p}")
    out_csv = emit(rows, args.out)
    _print(rows)
    print(f"\n-> {args.out}\n-> {out_csv}  ({len(rows)} rows)")


if __name__ == "__main__":
    main()
