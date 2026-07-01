"""Azimuth LOS-coverage scan: where should the gNB panel point for more LOS UEs?

The UE sampling wedge is tied to `gnb_azimuth_deg` (sample_positions samples in
[boresight +/- span/2]), and the LOS flag is purely geometric (first-path delay
~= ||gnb-ue||/c), independent of the antenna pattern. So rotating the boresight
re-samples the UEs into a new slice of the city, and the LOS fraction is decided
by which buildings sit in that slice. This sweeps the boresight over 360 deg and
reports, per direction, the reached / indoor / LOS fractions so we can pick an
orientation (and radius range) that yields a richer LOS/NLOS mix than the current
1.4% LOS (az=235 into the dense interior).

Cheap vs real generation: a LOS scan needs only ray *paths* (first-path delay),
NOT the CFR over 1024 subcarriers -- so we skip _cfr_chunked entirely.

Run from src/:  python exp/diag_los_coverage.py --n_az 12 --n_per 150
"""
import os
import sys
import argparse
import dataclasses

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # src/ on path
from sionna_rt_gen import (RTSceneConfig, build_scene, sample_positions,
                           indoor_flags, C)
from sionna.rt import Receiver


def _los_reached(paths, gnb_xyz, ue_xy, ue_h, tol_s):
    """Return (los, reached) per UE from traced paths (mirrors _los_flags + a
    'has any path' mask = the power>0 UEs the real pipeline keeps)."""
    _, tau = paths.cir(normalize_delays=False, out_type="numpy")   # (rx, tx, paths)
    n = ue_xy.shape[0]
    los = np.zeros(n, dtype=bool)
    reached = np.zeros(n, dtype=bool)
    for i in range(n):
        ue = np.array([ue_xy[i, 0], ue_xy[i, 1], ue_h], dtype=np.float64)
        geo = np.linalg.norm(gnb_xyz - ue) / C
        ti = np.asarray(tau[i]).ravel()
        ti = ti[np.isfinite(ti) & (ti > 0)]
        if ti.size:
            reached[i] = True
            los[i] = abs(ti.min() - geo) < tol_s
    return los, reached


def trace_los(scene, solver, cfg, ue_xy):
    """Trace one batch of UEs and return (los, reached, indoor) -- no CFR."""
    indoor = indoor_flags(scene, ue_xy, cfg.ue_height, cfg.roof_zmax)
    names = []
    for i, (x, y) in enumerate(ue_xy):
        scene.add(Receiver(f"scan_rx{i}", position=[float(x), float(y), cfg.ue_height]))
        names.append(f"scan_rx{i}")
    paths = solver(scene, max_depth=cfg.max_depth, los=True,
                   specular_reflection=cfg.specular_reflection,
                   diffuse_reflection=cfg.diffuse_reflection,
                   refraction=cfg.refraction,
                   synthetic_array=cfg.synthetic_array, seed=cfg.seed)
    los, reached = _los_reached(paths, np.array(cfg.gnb_pos, np.float64),
                                ue_xy, cfg.ue_height, cfg.los_tol_ns * 1e-9)
    for nm in names:
        scene.remove(nm)
    return los, reached, indoor


def scan_azimuth(cfg, n_az, n_per, batch, seed, az_min=0.0, az_max=360.0):
    """Slide the boresight over [az_min, az_max); collect per-az xy/los/reached/indoor."""
    scene, solver, _ = build_scene(cfg)          # one scene load; orientation irrelevant to LOS
    gnb_xy = np.array(cfg.gnb_pos[:2], np.float64)
    full = abs((az_max - az_min) - 360.0) < 1e-6
    azimuths = np.linspace(az_min, az_max, n_az, endpoint=not full)
    out = []
    for k, az in enumerate(azimuths):
        cfg_az = dataclasses.replace(cfg, gnb_azimuth_deg=float(az))
        rng = np.random.default_rng(seed + k)
        xy = sample_positions(cfg_az, scene, n_per, rng)
        los = np.zeros(len(xy), bool); reached = np.zeros(len(xy), bool)
        indoor = np.zeros(len(xy), bool)
        for s in range(0, len(xy), batch):
            sl = slice(s, s + batch)
            los[sl], reached[sl], indoor[sl] = trace_los(scene, solver, cfg_az, xy[sl])
        r = np.linalg.norm(xy - gnb_xy, axis=1)
        out.append(dict(az=az, xy=xy, r=r, los=los, reached=reached, indoor=indoor))
        print(f"  az={az:5.0f} deg  reached={reached.mean()*100:5.1f}%  "
              f"indoor={indoor.mean()*100:5.1f}%  "
              f"LOS(reached)={ _pct(los, reached):5.1f}%  "
              f"LOS(outdoor)={ _pct(los, reached & ~indoor):5.1f}%", flush=True)
    return out


def _pct(num_mask, denom_mask):
    d = int(denom_mask.sum())
    return 100.0 * int((num_mask & denom_mask).sum()) / d if d else 0.0


def report(out, cfg):
    print("\n" + "=" * 78)
    print(f"AZIMUTH LOS-COVERAGE SCAN  (span={cfg.sector_span_deg:.0f} deg, "
          f"r=[{cfg.sector_r_min:.0f},{cfg.sector_r_max:.0f}] m, depth={cfg.max_depth})")
    print("=" * 78)
    print(f"{'az':>5}{'reached%':>10}{'indoor%':>9}{'LOS%(all)':>11}"
          f"{'LOS%(reach)':>12}{'LOS%(outdr)':>12}")
    best = None
    for o in out:
        los, reached, indoor = o["los"], o["reached"], o["indoor"]
        row = dict(az=o["az"],
                   reached=reached.mean() * 100,
                   indoor=indoor.mean() * 100,
                   los_all=los.mean() * 100,
                   los_reach=_pct(los, reached),
                   los_out=_pct(los, reached & ~indoor))
        mark = "  <- current" if abs(o["az"] - cfg.gnb_azimuth_deg) < 1e-6 else ""
        print(f"{row['az']:>5.0f}{row['reached']:>10.1f}{row['indoor']:>9.1f}"
              f"{row['los_all']:>11.1f}{row['los_reach']:>12.1f}{row['los_out']:>12.1f}{mark}")
        if best is None or row["los_reach"] > best["los_reach"]:
            best = row; best_o = o
    print("-" * 78)
    print(f"best LOS(reached): az={best['az']:.0f} deg -> {best['los_reach']:.1f}% "
          f"(current az={cfg.gnb_azimuth_deg:.0f} for comparison)")

    # radius breakdown at the best azimuth (LOS concentrates near the gNB)
    edges = [cfg.sector_r_min, 80, 150, cfg.sector_r_max]
    los, reached, r = best_o["los"], best_o["reached"], best_o["r"]
    print(f"\nradius breakdown at az={best['az']:.0f} (LOS% over reached UEs):")
    for a, b in zip(edges[:-1], edges[1:]):
        m = reached & (r >= a) & (r < b)
        print(f"  {a:3.0f}-{b:3.0f} m: {_pct(los, reached & (r>=a) & (r<b)):5.1f}%  "
              f"(n={int(m.sum())})")
    return best


def polar_plot(out, cfg, best, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    az = np.deg2rad([o["az"] for o in out])
    los_reach = np.array([_pct(o["los"], o["reached"]) for o in out])
    los_out = np.array([_pct(o["los"], o["reached"] & ~o["indoor"]) for o in out])
    az_c = np.append(az, az[0]); lr = np.append(los_reach, los_reach[0])
    lo = np.append(los_out, los_out[0])
    fig = plt.figure(figsize=(7, 7))
    ax = fig.add_subplot(111, projection="polar")
    ax.set_theta_zero_location("E"); ax.set_theta_direction(1)
    ax.plot(az_c, lr, "-o", label="LOS% (reached)", color="tab:blue")
    ax.plot(az_c, lo, "-s", label="LOS% (outdoor)", color="tab:green")
    ax.axvline(np.deg2rad(cfg.gnb_azimuth_deg), color="red", ls="--", label=f"current ({cfg.gnb_azimuth_deg:.0f})")
    ax.axvline(np.deg2rad(best["az"]), color="orange", ls=":", label=f"best ({best['az']:.0f})")
    ax.set_title("LOS coverage vs gNB boresight azimuth")
    ax.legend(loc="lower left", bbox_to_anchor=(-0.1, -0.1), fontsize=8)
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)
    print(f"\n[fig] polar LOS-vs-azimuth -> {path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", default="munich")
    ap.add_argument("--gnb_x", type=float, default=8.5, help="gNB x (default = Munich macro site)")
    ap.add_argument("--gnb_y", type=float, default=21.0)
    ap.add_argument("--gnb_z", type=float, default=27.0)
    ap.add_argument("--n_az", type=int, default=12, help="azimuth bins over the scanned arc")
    ap.add_argument("--az_min", type=float, default=0.0, help="scan arc start (deg)")
    ap.add_argument("--az_max", type=float, default=360.0, help="scan arc end (deg)")
    ap.add_argument("--n_per", type=int, default=150, help="candidate UEs per azimuth")
    ap.add_argument("--batch", type=int, default=25, help="UEs per PathSolver call")
    ap.add_argument("--max_depth", type=int, default=5,
                    help="interaction depth for the scan (LOS = direct path, depth-insensitive)")
    ap.add_argument("--span", type=float, default=None, help="override sector_span_deg")
    ap.add_argument("--r_max", type=float, default=None, help="override sector_r_max")
    ap.add_argument("--seed", type=int, default=40)
    ap.add_argument("--out", default="results/figures/los_coverage_scan.png")
    args = ap.parse_args()

    over = dict(scene_name=args.scene, max_depth=args.max_depth, seed=args.seed,
                gnb_pos=(args.gnb_x, args.gnb_y, args.gnb_z))
    if args.span is not None:
        over["sector_span_deg"] = args.span
    if args.r_max is not None:
        over["sector_r_max"] = args.r_max
    cfg = RTSceneConfig(**over)

    print(f"scanning {args.n_az} azimuths x {args.n_per} UEs on '{cfg.scene_name}' "
          f"(gNB {cfg.gnb_pos}, current boresight {cfg.gnb_azimuth_deg:.0f} deg)\n")
    out = scan_azimuth(cfg, args.n_az, args.n_per, args.batch, args.seed,
                       az_min=args.az_min, az_max=args.az_max)
    best = report(out, cfg)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    polar_plot(out, cfg, best, args.out)


if __name__ == "__main__":
    main()
