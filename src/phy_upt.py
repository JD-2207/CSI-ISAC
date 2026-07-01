"""User-Perceived Throughput (UPT) via FTP-1 traffic over the link-to-system PHY abstraction.

This is the Tier-3 EVENTUAL-KPI upgrade that replaces the full-buffer SE proxy
(`mu_mimo_eval.peruser_se_stats`, an honest log2(1+SINR) average with no traffic/queue) with the
TR 38.843 §6.2.1 eventual KPI shape: **average / 5%-ile / CDF of UPT** under bursty traffic.

Pipeline (all numpy, no ns-3):
  reconstructed CSI -> RZF per-user SINR  (mu_mimo_eval.rzf_sumrate; interference-coupled, so CSI
       reconstruction quality flows straight through -- the thing the thesis compares)
    -> EESM eff-SINR -> CQI/MCS select -> BLER -> per-user delivered goodput  (phy_abstraction)
    -> served bit-rate  g_k = bandwidth * goodput_k  [bits/s]
    -> FTP-1 traffic (fixed-size files, Poisson arrivals) + a proportional-fair MU-MIMO scheduler
       (serves up to K co-scheduled users per slot) + per-user queue
    -> UPT_file = file_bits / (completion_time - arrival_time)  -> avg / 5%-ile / CDF.

FTP-1 (TR 36.814 Annex A.2.1.3.1): each user draws files of fixed size S (default 0.5 MB) with
Poisson inter-arrival; UPT = file size / time to deliver it. Offered load is set by lambda (files/s
per user); a moderate load (utilization < 1) is the regime where UPT is meaningful (full buffer ->
UPT collapses to the served rate). The per-user served rate already embeds the multi-user
interference from RZF, so method differences (Perfect / DL / eType-II / CS-OMP) propagate to UPT.

HONEST SCOPE: a comparative system-level UPT, not a calibrated absolute. The per-slot achievable
rate per user is its RZF+PHY goodput (static-snapshot channel); the scheduler/queue add the traffic
dynamics. No HARQ retransmission delay (BLER already discounts goodput), no fast fading across slots
(snapshot dataset). Reported relative to Perfect CSI, the comparison is fair. `--selftest` checks
the load->UPT monotonicity + the perfect>=DL>=eType ordering shape.
"""
from dataclasses import dataclass

import numpy as np

from phy_abstraction import PhyAbstraction
from mu_mimo_eval import rzf_sumrate


def peruser_goodput(af_true, af_hat, K, snr_db, sc_stride=4, phy=None):
    """Per-user delivered goodput [bits/s/Hz] over K-user RZF groups + subcarriers.

    Returns (goodput[n_user], se_eff[n_user]) pooled over groups; goodput = SE(CQI)*(1-BLER) with
    the per-user EESM over the (strided) subcarriers of its transport block. Mirrors the data path
    of mu_mimo_eval.peruser_se_stats but emits link-to-system goodput instead of log2(1+SINR).
    """
    phy = phy or PhyAbstraction()
    n, Nt, Nf = af_hat.shape
    ng = n // K
    if ng < 1:
        return np.zeros(0), np.zeros(0)
    snr_lin = 10 ** (snr_db / 10.0)
    gt = af_true[:ng * K].reshape(ng, K, Nt, Nf)
    gh = af_hat[:ng * K].reshape(ng, K, Nt, Nf)
    scs = list(range(0, Nf, sc_stride))
    sinr_per_sc = np.empty((ng, K, len(scs)))            # per-user per-resource SINR (linear)
    for j, f in enumerate(scs):
        Htrue = np.transpose(gt[:, :, :, f], (0, 2, 1))  # (ng, Nt, K)
        Hhat = np.transpose(gh[:, :, :, f], (0, 2, 1))
        _, sinr = rzf_sumrate(Htrue, Hhat, snr_lin)      # (ng, K)
        sinr_per_sc[:, :, j] = sinr
    flat = sinr_per_sc.reshape(ng * K, len(scs))         # one TB per user (its RBs = the subcarriers)
    flat = np.nan_to_num(flat, nan=0.0, posinf=1e12, neginf=0.0)   # degenerate recon -> finite SINR
    res = phy.goodput(flat, axis=1)
    return res["goodput"], res["sinr_eff_db"]


@dataclass
class FTP1Config:
    file_bytes: float = 0.5e6        # FTP model 1 file size (TR 36.814: 0.5 MB)
    bandwidth_hz: float = 100e6      # served bandwidth (the per-user rate scale)
    K: int = 8                       # MU-MIMO co-scheduled users per slot
    slot_ms: float = 1.0             # scheduling interval (1 ms TTI)
    sim_files_per_user: int = 40     # files generated per user over the run (percentile stability)
    offered_load: float = 0.5        # target cell utilization in (0,1] -> sets the Poisson rate
    max_slots: int = 400_000         # hard horizon cap (400 s @1ms) -> robust to degenerate goodput
    seed: int = 0


def simulate_upt(goodput_bps_hz, cfg: FTP1Config, ref_rate_bps_hz=None):
    """FTP-1 + PF MU-MIMO scheduler + queue -> per-file UPT [Mbit/s]. goodput_bps_hz: (N,) per user.

    Each user k has a constant served rate r_k = bandwidth * goodput_k when scheduled. Files of
    `file_bytes` arrive Poisson at rate lambda (set from offered_load vs a REFERENCE capacity).
    Each slot the PF scheduler picks up to K backlogged users maximizing r_k / R_k_avg and drains
    r_k * slot bits from each; UPT = file_bits / sojourn. Returns dict(avg, p5, cdf, n_files).

    `ref_rate_bps_hz` sets the OFFERED-LOAD reference per-user rate [b/s/Hz]. Pass the Perfect-CSI
    mean goodput here so EVERY method sees the SAME arrival process -> a worse recon shows lower UPT
    via QUEUE BUILDUP (the physical mechanism), not via a degenerate arrival rate. When None, the
    method's own mean rate is used (standalone), floored so a near-outage recon can't make lambda
    collapse (which would explode the simulation horizon). The horizon is hard-capped at
    cfg.max_slots regardless, so a degenerate input is bounded, never a hang/crash.
    """
    rng = np.random.default_rng(cfg.seed)
    N = len(goodput_bps_hz)
    if N == 0:
        return {"avg_mbps": 0.0, "p5_mbps": 0.0, "p50_mbps": 0.0, "cdf": {}, "n_files": 0}
    r = np.asarray(goodput_bps_hz, float) * cfg.bandwidth_hz      # bits/s when scheduled
    r = np.nan_to_num(r, nan=0.0, posinf=0.0, neginf=0.0)
    r = np.clip(r, 1.0, None)
    file_bits = cfg.file_bytes * 8.0
    slot_s = cfg.slot_ms * 1e-3

    # offered load -> per-user Poisson file rate, from a REFERENCE per-user capacity (method-
    # independent when ref_rate_bps_hz is given). Floor it at a small fraction of the cell PEAK
    # rate so a degenerate (near-outage) recon cannot drive lambda -> 0 and blow up the horizon.
    mean_r = float(np.mean(r))
    ref_per_user = (ref_rate_bps_hz * cfg.bandwidth_hz) if ref_rate_bps_hz is not None else mean_r
    ref_per_user = max(ref_per_user, 0.01 * float(np.max(r)), 1.0)
    cap_bps = ref_per_user * min(cfg.K, N)                        # reference served capacity
    lam_cell = cfg.offered_load * cap_bps / file_bits            # files/s for the whole cell
    lam_user = lam_cell / N                                       # files/s per user

    # generate arrival times per user (Poisson process) up to sim_files_per_user each
    arrivals = []      # (arrival_time, user)
    for k in range(N):
        n_f = cfg.sim_files_per_user
        gaps = rng.exponential(1.0 / max(lam_user, 1e-9), n_f)
        t = np.cumsum(gaps)
        arrivals.extend((float(ti), k) for ti in t)
    arrivals.sort()
    T_end = arrivals[-1][0] + 5.0 if arrivals else 0.0
    if not np.isfinite(T_end):
        T_end = cfg.max_slots * slot_s

    remaining = {}     # file_id -> remaining bits ; queues per user
    queue = [[] for _ in range(N)]                               # user -> list of file_ids (FIFO)
    info = {}          # file_id -> [arrival, user, completion]
    R_avg = np.full(N, 1e3)                                       # PF average-rate tracker
    fc = 0.10                                                     # PF forgetting factor
    ai = 0
    t = 0.0
    fid = 0
    completed = []
    n_slots = min(int(np.ceil(T_end / slot_s)) + 1, cfg.max_slots)   # hard horizon cap
    for _ in range(n_slots):
        # admit arrivals up to t
        while ai < len(arrivals) and arrivals[ai][0] <= t:
            at, u = arrivals[ai]
            remaining[fid] = file_bits
            info[fid] = [at, u, None]
            queue[u].append(fid)
            fid += 1
            ai += 1
        # backlogged users
        active = [k for k in range(N) if queue[k]]
        served = set()
        if active:
            metric = np.array([r[k] / R_avg[k] for k in active])
            order = [active[i] for i in np.argsort(-metric)][:cfg.K]
            served = set(order)
            for k in order:
                f0 = queue[k][0]
                drained = r[k] * slot_s
                remaining[f0] -= drained
                if remaining[f0] <= 0:                            # file done this slot
                    info[f0][2] = t + slot_s
                    completed.append(f0)
                    queue[k].pop(0)
        # PF average-rate update (served get r_k, others 0)
        for k in range(N):
            inst = r[k] if k in served else 0.0
            R_avg[k] = (1 - fc) * R_avg[k] + fc * max(inst, 1.0)
        t += slot_s
        if ai >= len(arrivals) and not any(queue):
            break

    upt = []
    for f0 in completed:
        at, u, ct = info[f0]
        if ct is not None and ct > at:
            upt.append(file_bits / (ct - at) / 1e6)              # Mbit/s
    upt = np.array(upt) if upt else np.zeros(0)
    if len(upt) == 0:
        return {"avg_mbps": 0.0, "p5_mbps": 0.0, "p50_mbps": 0.0, "cdf": {}, "n_files": 0}
    return {"avg_mbps": float(upt.mean()), "p5_mbps": float(np.percentile(upt, 5)),
            "p50_mbps": float(np.percentile(upt, 50)),
            "cdf": {str(p): float(np.percentile(upt, p)) for p in (5, 50, 95)},
            "n_files": int(len(upt))}


def upt_stats(af_true, af_hat, K, snr_db, bandwidth_hz=100e6, sc_stride=4,
              offered_load=0.5, file_bytes=0.5e6, seed=0, phy=None, ref_goodput_bps_hz=None):
    """Drop-in eventual-KPI: reconstructed CSI -> UPT avg / 5%-ile / CDF (Mbit/s).

    Signature parallels mu_mimo_eval.peruser_se_stats so csi_matrix can swap UPT for the SE proxy.
    `ref_goodput_bps_hz` (the Perfect-CSI mean goodput) makes the offered-load arrival process
    method-independent so a worse recon shows lower UPT via queue buildup (see simulate_upt).
    """
    gp, _ = peruser_goodput(af_true, af_hat, K, snr_db, sc_stride=sc_stride, phy=phy)
    cfg = FTP1Config(file_bytes=file_bytes, bandwidth_hz=bandwidth_hz, K=K,
                     offered_load=offered_load, seed=seed)
    out = simulate_upt(gp, cfg, ref_rate_bps_hz=ref_goodput_bps_hz)
    out["mean_goodput_bps_hz"] = float(gp.mean()) if len(gp) else 0.0
    return out


def _selftest():
    rng = np.random.default_rng(0)
    n, Nt, Nf, K = 64, 64, 32, 8
    # synth antenna-freq CSI; "hat" = true + scaled noise (worse recon -> lower UPT)
    af_true = (rng.standard_normal((n, Nt, Nf)) + 1j * rng.standard_normal((n, Nt, Nf)))
    def noisy(scale):
        return af_true + scale * (rng.standard_normal((n, Nt, Nf)) + 1j * rng.standard_normal((n, Nt, Nf)))
    perfect = upt_stats(af_true, af_true, K, 20.0)
    good = upt_stats(af_true, noisy(0.3), K, 20.0)
    bad = upt_stats(af_true, noisy(1.0), K, 20.0)
    print(f"perfect avg {perfect['avg_mbps']:.1f} p5 {perfect['p5_mbps']:.1f} Mbps (n={perfect['n_files']})")
    print(f"good    avg {good['avg_mbps']:.1f} p5 {good['p5_mbps']:.1f} Mbps")
    print(f"bad     avg {bad['avg_mbps']:.1f} p5 {bad['p5_mbps']:.1f} Mbps")
    # load monotonicity: higher offered load -> lower (or equal) UPT
    lo = upt_stats(af_true, af_true, K, 20.0, offered_load=0.2)["avg_mbps"]
    hi = upt_stats(af_true, af_true, K, 20.0, offered_load=0.9)["avg_mbps"]
    assert perfect["avg_mbps"] >= good["avg_mbps"] >= bad["avg_mbps"] - 1e-6, "recon quality ordering"
    assert lo >= hi - 1e-6, "UPT should not increase with offered load"
    print(f"load 0.2 avg {lo:.1f} >= load 0.9 avg {hi:.1f} Mbps OK")

    # robustness: a near-OUTAGE recon (goodput ~ 0) must terminate (bounded horizon), not blow up.
    import time as _t
    t0 = _t.time()
    degen = simulate_upt(np.full(20, 1e-6), FTP1Config(K=4, offered_load=0.5, seed=0))
    assert np.isfinite(degen["avg_mbps"]) and _t.time() - t0 < 10.0, "degenerate goodput must be bounded"
    # method-independent arrivals: a worse recon, scored against the SAME (perfect) reference, has
    # lower UPT via queue buildup -- not a collapsed arrival rate.
    perf_gp = upt_stats(af_true, af_true, K, 20.0)["mean_goodput_bps_hz"]
    bad_ref = upt_stats(af_true, noisy(1.0), K, 20.0, ref_goodput_bps_hz=perf_gp)
    assert bad_ref["avg_mbps"] <= perfect["avg_mbps"] + 1e-6, "ref-arrival recon ordering"
    print(f"degenerate goodput bounded ({degen['n_files']} files, {_t.time()-t0:.1f}s) | "
          f"ref-arrival bad avg {bad_ref['avg_mbps']:.1f} <= perfect {perfect['avg_mbps']:.1f} OK")
    print("PHY-UPT SELF-TEST PASSED (recon-quality ordering + load monotonicity + degenerate guard)")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.parse_args()
    _selftest()
