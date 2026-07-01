"""Scout DeepMIMO scenes for SPREAD-OUT base stations (good multi-gNB GDOP).

Motivation: the NYC `city_0_newyork_3p5` multi-gNB A/B was a NEGATIVE result because
its 3 BS are clustered near scene centre (anchor-triangle area ~1030 m^2 in a 290x108 m
scene) -> no triangulation diversity. This tool downloads (if needed) each candidate
scene, reads per-BS tx_pos + the UE-grid extent, and scores how well the anchors SPAN
the scene, so we can pick a scene where the multi-gNB loc gain should reappear.

Metrics per scene (more = better triangulation geometry):
  n_bs            number of base stations
  tri_area_m2     area of the BS polygon (convex-hull) in the XY plane
  scene_area_m2   UE-grid bounding-box area
  span_ratio      tri_area / scene_area  (anchors covering more of the map)
  max_sep_m       largest BS-BS separation
  diag_frac       max_sep / scene diagonal
  centroid_off    mean BS distance from the UE centroid / scene radius (spread vs centred)

CPU-only (no Sionna). Run in `venv`:
    python exp/dm_scout_bs.py                 # default city_*_3p5 catalogue
    python exp/dm_scout_bs.py asu_campus_3p5 city_5_philadelphia_3p5 ...
"""
import os
import sys
import json

import numpy as np
import deepmimo as dm

# 3.5 GHz catalogue (from data_gen.py RT_MODELS); asu is single-BS (sanity row).
DEFAULT = [
    "city_0_newyork_3p5", "city_1_losangeles_3p5", "city_2_chicago_3p5",
    "city_3_houston_3p5", "city_4_phoenix_3p5", "city_5_philadelphia_3p5",
    "city_6_miami_3p5", "city_7_sandiego_3p5", "city_8_dallas_3p5",
    "city_9_sanfrancisco_3p5", "city_10_austin_3p5", "city_11_santaclara_3p5",
    "city_12_fortworth_3p5", "city_13_columbus_3p5", "city_14_charlotte_3p5",
    "city_15_indianapolis_3p5", "city_16_sanfrancisco_3p5", "city_17_seattle_3p5",
    "city_18_denver_3p5", "city_19_oklahoma_3p5",
]


def _hull_area(P):
    """Area of the convex hull of 2D points P (n,2); 0 for <3 pts or collinear."""
    P = np.asarray(P, float)
    if len(P) < 3:
        return 0.0
    # Andrew's monotone chain
    pts = sorted(map(tuple, P))
    if len(pts) < 3:
        return 0.0

    def cross(o, a, b):
        return (a[0]-o[0])*(b[1]-o[1]) - (a[1]-o[1])*(b[0]-o[0])
    lower = []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    upper = []
    for p in reversed(pts):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    hull = np.array(lower[:-1] + upper[:-1])
    x, y = hull[:, 0], hull[:, 1]
    return float(0.5 * abs(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1))))


def scout(scenario):
    avail = []
    try:
        avail = list(dm.get_available_scenarios())
    except Exception:
        pass
    if scenario not in avail:
        dm.download(scenario)
    ds = dm.load(scenario, matrices=["rx_pos", "tx_pos"])
    # collect per-BS tx positions + the shared UE grid extent
    if np.isscalar(getattr(ds, "n_ue", 0)):     # single-BS Dataset
        bs_list = [ds]
    else:
        bs_list = [ds[b] for b in range(len(ds))]
    tx = np.array([np.asarray(b.tx_pos).reshape(-1, 3)[0] for b in bs_list])  # (n_bs,3)
    rx = np.asarray(bs_list[0].rx_pos)[:, :2]
    n_bs = len(bs_list)

    xy_min, xy_max = rx.min(0), rx.max(0)
    scene_area = float((xy_max[0]-xy_min[0]) * (xy_max[1]-xy_min[1]))
    diag = float(np.hypot(*(xy_max - xy_min)))
    centroid = rx.mean(0)
    radius = float(np.median(np.linalg.norm(rx - centroid, axis=1)))

    tri = _hull_area(tx[:, :2])
    seps = [np.linalg.norm(tx[i, :2]-tx[j, :2])
            for i in range(n_bs) for j in range(i+1, n_bs)]
    max_sep = float(max(seps)) if seps else 0.0
    cent_off = float(np.linalg.norm(tx[:, :2] - centroid, axis=1).mean() / (radius + 1e-9))
    return {
        "scenario": scenario, "n_bs": n_bs,
        "tri_area_m2": round(tri, 0), "scene_area_m2": round(scene_area, 0),
        "span_ratio": round(tri / (scene_area + 1e-9), 4),
        "max_sep_m": round(max_sep, 1), "diag_frac": round(max_sep / (diag + 1e-9), 3),
        "centroid_off": round(cent_off, 2), "bs_z_m": [round(float(z), 1) for z in tx[:, 2]],
    }


def main():
    scenarios = sys.argv[1:] or DEFAULT
    rows = []
    for s in scenarios:
        try:
            r = scout(s)
            rows.append(r)
            print(f"[ok] {s:28s} n_bs={r['n_bs']} tri={r['tri_area_m2']:>9.0f} m2 "
                  f"scene={r['scene_area_m2']:>9.0f} m2 span={r['span_ratio']:.3f} "
                  f"max_sep={r['max_sep_m']:6.1f} diag_frac={r['diag_frac']:.2f}", flush=True)
        except Exception as e:
            print(f"[!!] {s}: {repr(e)[:160]}", flush=True)

    # rank multi-BS scenes by span_ratio (anchors covering the scene) then tri area
    multi = [r for r in rows if r["n_bs"] >= 3]
    multi.sort(key=lambda r: (r["span_ratio"], r["tri_area_m2"]), reverse=True)
    print("\n=== Ranked (>=3 BS) by anchor spread — best multi-gNB GDOP first ===")
    print(f"  {'scenario':28s} {'n_bs':>4} {'tri_m2':>9} {'span':>6} {'max_sep':>8} {'diag_frac':>9} {'cent_off':>8}")
    for r in multi:
        print(f"  {r['scenario']:28s} {r['n_bs']:>4} {r['tri_area_m2']:>9.0f} "
              f"{r['span_ratio']:>6.3f} {r['max_sep_m']:>8.1f} {r['diag_frac']:>9.2f} {r['centroid_off']:>8.2f}")
    print(f"\n  (NYC city_0 baseline was tri~1030 m2 / span~0.03 = clustered -> negative.)")

    out = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                       "results", "dm_bs_scout.json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w") as f:
        json.dump(rows, f, indent=2)
    print(f"  -> {out}")


if __name__ == "__main__":
    main()
