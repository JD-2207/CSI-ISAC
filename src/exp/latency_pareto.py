"""Analytical positioning-latency Pareto (TR 38.857 §5.2.3 + §8.1.3), CSI-ISAC thesis.

Latency in 38.857 is a REPORTED KPI, not a noise term (that's the separate ns-scale timing-error
model in classical_loc_baseline). Target (38.857 §5.1): E2E < 100 ms, PHY < 10 ms. This module
assembles the per-method END-TO-END higher-layer latency by summing the firsthand
**Table 5.2.3.1.2-1** components, anchored on the authoritative **Table 8.1.3.1-1** DL-TDOA/DL-AoD
breakdown (9 steps, total 222.5-353 ms), and contrasts the conventional methods with our
**codeword DL-ISAC reframe**: positions come from the ALREADY-SENT comms CSI feedback codeword, so
the dedicated **DL-PRS measurement phase (Step 7, T_DL-Meas = 88.5 ms)** + its assistance-data /
measurement-gap setup (Steps 3/5/6) are SKIPPED — a latency win on top of the zero-incremental-RS
argument. Emits the accuracy(p90) x latency x RS-overhead Pareto (JSON + CSV + table); accuracy is
pulled from the positioning matrix when available.

All values verbatim from TR 38.857 V17.0.0: Table 5.2.3.1.2-1 (latency components, p.14),
Table 8.1.3.1-1 (DL-TDOA/DL-AoD E2E, p.44), Table 8.1.2.11-1 (L1/physical latency, p.42).
"""
import os
import sys
import csv
import json
import argparse

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# --- TR 38.857 Table 5.2.3.1.2-1 latency components [ms] (min, max) -------------------- #
COMP = {
    "UEProc-RRCReconf": (10, 10), "UEProc-RRCDLInfo": (5, 5), "UEProc-RRCULInfo": (2, 5),
    "UEProc-RRCLocationMeas": (2, 5), "UEProc-LPPCapab": (10, 20), "UEProc-LPPAssi": (10, 10),
    "UEProc-LPPLocationRe": (5, 5), "UEProc-MAC-SRSAct": (1, 3), "gNBProc-RRC": (3, 3),
    "gNBProc-NRPPa": (3, 3), "gNBProc-NAS/LPP": (3, 3), "AMFProc": (3, 3), "LMFProc": (3, 3),
    "UE-gNB": (0, 0.5), "gNB-AMF": (3, 10), "AMF-LMF": (1, 10), "AMF-GMLC": (3, 10),
    "LMF-Calc": (2, 30), "DL-Meas": (88.5, 88.5), "UL-Meas": (12, 12),
}

# --- TR 38.857 §8.1.3 per-method E2E (higher-layer) totals [ms] (min,max), UE-assisted ---- #
# Verbatim "Total values" rows: 8.1.3.1-1 (DL-TDOA), 8.1.3.2-1 (UL), 8.1.3.3-1 (Multi-RTT),
# 8.1.3.4-1 (DL E-CID). Multi-RTT is the largest (full NRPPa SRS flow + DL-PRS & UL-SRS meas,
# the two measurement phases run in PARALLEL so only the larger 88.5 ms is summed).
E2E = {
    "DL-TDOA/DL-AoD": (222.5, 353.0),
    "UL-TDOA/UL-AoA": (149.0, 322.0),
    "Multi-RTT":      (288.5, 486.0),
    "E-CID":          (88.0, 198.0),
}
# --- TR 38.857 Table 8.1.2.11-1 L1 / PHYSICAL-layer latency [ms] (min,max), NW-init, ------ #
# EXCLUDING preparation/processing (the pure-radio number compared to the PHY < 10 ms target).
L1 = {
    "DL-TDOA/DL-AoD": (23.97, 249.11),   # Case 1
    "UL-TDOA/UL-AoA": (0.78, 2.64),      # Case 3  (meets PHY < 10 ms)
    "Multi-RTT":      (24.75, 251.75),   # Case 4
    "E-CID":          (2.41, 85.55),     # Case 5
}

# DL-TDOA/DL-AoD E2E step breakdown (Table 8.1.3.1-1) -> used to DERIVE the codeword reframe.
DL_TDOA_STEPS = [
    ("1 LPP Request capabilities",          18.0, 34.5),
    ("2 LPP Provide Capabilities",          25.0, 54.5),
    ("3 LPP Provide Assistance Data",       28.0, 44.5),   # PRS assistance  -> skipped by codeword
    ("4 LPP Request Location Information",   23.0, 39.5),
    ("5 RRC Location Measurement Indication", 5.0, 8.5),   # PRS meas setup  -> skipped by codeword
    ("6 RRC Measurement Gap configuration", 13.0, 13.5),   # PRS meas gap    -> skipped by codeword
    ("7 DL PRS measurement (T_DL-Meas)",    88.5, 88.5),   # DEDICATED PRS   -> skipped by codeword
    ("8 LPP Provide Location Information",   20.0, 39.5),
    ("9 LMF calculation (T_LMF-Calc)",        2.0, 30.0),
]
_CODEWORD_SKIP = {"3", "5", "6", "7"}    # no dedicated DL-PRS: assistance/meas-indication/gap/meas
_CODEWORD_ONETIME = {"1", "2"}           # capabilities obtained once per UE -> amortized


def _sum(steps):
    return (round(sum(a for _, a, _ in steps), 1), round(sum(b for _, _, b in steps), 1))


def assemble():
    """Per-method latency [ms]: both L1 (physical) and E2E (higher-layer), + the codeword reframe."""
    out = {}
    for m in E2E:
        out[f"{m} (conventional)"] = {"e2e_ms": E2E[m], "l1_ms": L1[m],
                                      "note": f"TR 38.857 §8.1.3 (E2E) + Table 8.1.2.11-1 (L1) for {m}."}
    out["DL-TDOA/DL-AoD (conventional)"]["steps"] = DL_TDOA_STEPS
    out["DL-TDOA/DL-AoD (conventional)"]["note"] = (
        "Table 8.1.3.1-1; Step 7 (88.5 ms DL-PRS meas) + PRS assistance/meas-gap setup dominate.")
    out["Multi-RTT (conventional)"]["note"] = (
        "Table 8.1.3.3-1; the largest E2E (full NRPPa SRS flow + DL-PRS&UL-SRS meas).")
    out["E-CID (conventional)"]["note"] = (
        "Table 8.1.3.4-1 (DL E-CID); lightest conventional (reuses RRM, no dedicated PRS).")

    # codeword DL-ISAC: position from the comms CSI feedback already on PUSCH -> drop the dedicated
    # DL-PRS steps. (a) cold E2E = remaining LPP/LMF steps; (b) incremental = LMF inference only
    # (feedback + its report are already part of the comms loop -> no extra radio measurement).
    keep = [s for s in DL_TDOA_STEPS
            if s[0][0] not in _CODEWORD_SKIP and s[0][0] not in _CODEWORD_ONETIME]
    out["Codeword DL-ISAC (cold E2E)"] = {
        "steps": keep, "e2e_ms": _sum(keep), "l1_ms": (0.0, 0.0),
        "note": "skip steps 3/5/6/7 (no dedicated DL-PRS); capabilities (1,2) one-time/amortized."}
    incr = [s for s in DL_TDOA_STEPS if s[0].startswith("9")]
    out["Codeword DL-ISAC (incremental)"] = {
        "steps": incr, "e2e_ms": _sum(incr), "l1_ms": (0.0, 0.0),
        "note": "feedback already sent for beamforming -> only LMF inference (T_LMF-Calc) added; "
                "no dedicated radio measurement (L1 ~ 0)."}
    return out


# accuracy (p90, m) + RS-overhead tags for the Pareto, keyed to the assembled methods.
_ACCURACY_KEY = {           # which positioning_matrix row supplies p90 for each latency method
    "DL-TDOA/DL-AoD (conventional)":  ("DL-TDOA(genie)", "3gNB", "perfect"),
    "UL-TDOA/UL-AoA (conventional)":  ("UL-TDOA", "3gNB", "perfect"),
    "Multi-RTT (conventional)":       ("Multi-RTT", "3gNB", "perfect"),
    "E-CID (conventional)":           ("AoA+ToA/E-CID", "3gNB", "perfect"),
    "Codeword DL-ISAC (cold E2E)":    ("codeword (DL, zero-RS)", "3gNB"),
    "Codeword DL-ISAC (incremental)": ("codeword (DL, zero-RS)", "3gNB"),
}
_RS_OVERHEAD = {
    "DL-TDOA/DL-AoD (conventional)":  "DL-PRS (comb-6, 8 sym x 4 occ, 19 sites)",
    "Codeword DL-ISAC (cold E2E)":    "ZERO incremental (comms CSI feedback codeword)",
    "Codeword DL-ISAC (incremental)": "ZERO incremental (comms CSI feedback codeword)",
    "Multi-RTT (conventional)":       "DL-PRS + UL-SRS",
    "UL-TDOA/UL-AoA (conventional)":  "UL-SRS",
    "E-CID (conventional)":           "RRM (existing)",
}


def _accuracy_from_matrix(matrix_json):
    """p90 [m] per method from a positioning_matrix JSON (classical + DL rows)."""
    if not matrix_json or not os.path.exists(matrix_json):
        return {}
    rows = json.load(open(matrix_json)).get("rows", [])
    acc = {}
    for meth_label, keys in _ACCURACY_KEY.items():
        name, gnb = keys[0], keys[1]
        timing = keys[2] if len(keys) > 2 else None
        for r in rows:
            if r.get("method") == name and r.get("gnb") == gnb and r.get("subset") == "all" \
                    and (timing is None or r.get("timing") in (timing, "timing-free")):
                if r.get("p90") is not None:
                    acc[meth_label] = r["p90"]
                    break
    return acc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--matrix_json", default="results/positioning_matrix/positioning_matrix_tri.json",
                    help="positioning_matrix JSON to pull accuracy (p90) from for the Pareto")
    ap.add_argument("--out", default="results/latency_pareto/latency_pareto.json")
    args = ap.parse_args()

    methods = assemble()
    acc = _accuracy_from_matrix(args.matrix_json)
    target = {"E2E_ms": 100.0, "PHY_ms": 10.0}     # 38.857 §5.1 commercial

    rows = []
    for m, d in methods.items():
        e2e = d.get("e2e_ms", (None, None))
        rows.append(dict(method=m, e2e_min_ms=e2e[0], e2e_max_ms=e2e[1],
                         l1_min_ms=d.get("l1_ms", (None, None))[0],
                         l1_max_ms=d.get("l1_ms", (None, None))[1],
                         accuracy_p90_m=acc.get(m), rs_overhead=_RS_OVERHEAD.get(m),
                         meets_E2E_100ms=(None if e2e[1] is None else e2e[1] <= target["E2E_ms"]),
                         note=d["note"]))

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    summary = dict(spec="TR 38.857 V17.0.0 §5.2.3 + §8.1.3", target_ms=target,
                   headline=("Codeword DL-ISAC positions from the already-sent comms CSI feedback, "
                             "skipping the dedicated DL-PRS phase (Step 7 T_DL-Meas 88.5 ms + "
                             "assistance/meas-gap steps 3/5/6): E2E 222.5-353 ms -> "
                             f"{methods['Codeword DL-ISAC (cold E2E)']['e2e_ms']} ms (cold) / "
                             f"{methods['Codeword DL-ISAC (incremental)']['e2e_ms']} ms (incremental, "
                             "meets the <10 ms PHY target)."),
                   components_table="TR 38.857 Table 5.2.3.1.2-1", rows=rows,
                   dl_tdoa_steps=[{"step": s, "min_ms": a, "max_ms": b} for s, a, b in DL_TDOA_STEPS])
    json.dump(summary, open(args.out, "w"), indent=2)
    out_csv = os.path.splitext(args.out)[0] + ".csv"
    cols = ["method", "e2e_min_ms", "e2e_max_ms", "l1_min_ms", "l1_max_ms",
            "accuracy_p90_m", "meets_E2E_100ms", "rs_overhead"]
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore"); w.writeheader()
        for r in rows:
            w.writerow(r)

    print("\n===== POSITIONING LATENCY PARETO (38.857 §5.2.3/§8.1.3; target E2E<100ms, PHY<10ms) =====")
    print(f"{'method':<34} {'E2E ms':>14} {'L1 ms':>14} {'p90 m':>7}  RS overhead")
    for r in rows:
        e = f"{r['e2e_min_ms']}-{r['e2e_max_ms']}" if r['e2e_min_ms'] is not None else "-"
        l1 = f"{r['l1_min_ms']}-{r['l1_max_ms']}" if r['l1_min_ms'] is not None else "-"
        p90 = f"{r['accuracy_p90_m']:.1f}" if r.get('accuracy_p90_m') is not None else "-"
        print(f"{r['method']:<34} {e:>14} {l1:>14} {p90:>7}  {r['rs_overhead']}")
    print(f"\n  {summary['headline']}")
    print(f"\n-> {args.out}\n-> {out_csv}")


if __name__ == "__main__":
    main()
