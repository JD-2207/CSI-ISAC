"""Position-aided beam management: the sensing -> comms payback of ISAC.

The rest of the thesis proves one ISAC direction (comms -> sensing: the CSI
codeword yields the UE position, for free). This script measures the PAYBACK
direction (sensing -> comms): use the predicted [X,Y] to PRE-SELECT downlink
beams, so the gNB sweeps only the k beams near the predicted direction instead
of the whole N-beam codebook -- an N/k reduction in beam-management overhead.

Mechanism (one serving cell, gNB0; no CoMP):
  codebook  = grid of MRT beams over gNB0's front sector (exact Sionna manifold,
              reused from classical_loc_baseline);
  genie beam= argmax over the codebook of wideband beam power w^H R w from the
              TRUE channel (R = sum_tap h h^H);  exhaustive sweep cost = N;
  aided     = from a position estimate -> geometric AoD -> rank the codebook by
              angular proximity -> "sweep" only the top-k -> take the best.
Position sources: genie (true xy), classical UL-AoA (1 gNB), and -- wired in a
second pass -- the multi-gNB net (1 vs 3 anchors).

PHYSICS / honest expectation: position-aiding has an intrinsic NLOS ceiling. In
LOS the best beam points AT the UE so the geometric AoD ~ optimal beam and a
tiny k suffices; in deep NLOS the best beam points at a REFLECTOR, not the UE,
so even a PERFECT position picks a suboptimal beam (the genie-position-vs-
exhaustive gap below quantifies this directly). The position-accuracy lever
(net vs classical) therefore pays mostly in LOS/mild-NLOS, where the AoD must
land within a beamwidth -- reported as "k needed for equal quality".

Metrics vs sweep budget k, split LOS/NLOS, per position source:
  - realized beamforming gain ratio  10log10(g_aided / g_exhaustive)  [dB]
  - top-1 hit rate (genie-best beam inside the position-selected top-k)
  - MU-MIMO sum-rate (K co-scheduled users): analog (beam = precoder, primary)
    and hybrid (analog beam + digital RZF on the K-dim effective channel).
CPU/numpy only (no GPU, no Sionna) for the genie/classical sources. Run in venv.
"""
import os
import sys
import json
import argparse

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from data_feed import _split_indices_geo  # noqa: E402
from classical_loc_baseline import (  # noqa: E402
    load_with_toa, gnb_boresight, upa_elem_positions, steer_matrix, dir_grid,
    snapshot, aoa_directions, ray_plane_xy, C)


# --------------------------------------------------------------------------- #
# beam codebook (MRT beams over gNB0's front sector; exact manifold)
# --------------------------------------------------------------------------- #
def build_codebook(elem_pos, boresight, lam, sign, az_fov, el_fov, az_step, el_step):
    """MRT codebook over a front-sector (az,el) grid. Returns (W (Nb,Na) unit beams,
    dirs (Nb,3) world pointing directions). Beam n = a(dirs[n]) / sqrt(Na), where
    a(d)=exp(+j sign k0 d.p) is the array response (so w^H h peaks at h's AoD)."""
    b = boresight / np.linalg.norm(boresight)
    az0 = np.degrees(np.arctan2(b[1], b[0]))
    el0 = np.degrees(np.arcsin(-b[2]))                  # boresight elevation (downtilt)
    dirs, _, _ = dir_grid(np.arange(az0 - az_fov, az0 + az_fov + 1e-6, az_step),
                          np.arange(el0 - el_fov, el0 + el_fov + 1e-6, el_step))
    keep = dirs @ b > np.cos(np.deg2rad(89.0))          # front hemisphere only
    dirs = dirs[keep]
    S = steer_matrix(elem_pos, dirs, lam, sign)         # (Nb, Na) = a(dirs)
    W = (S / np.sqrt(S.shape[1])).astype(np.complex64)  # unit-norm beams
    return W, dirs


def beam_power(H_g0, W, chunk=256):
    """Wideband beam power P (n, Nb): per UE/beam, sum_tap |w^H h_tap|^2 = w^H R w.

    H_g0: (n, Na, n_taps) delay-domain gNB0 channel. W: (Nb, Na) unit beams."""
    Wc = np.conj(W)                                     # w^H h = sum_a conj(w_a) h_a
    P = np.empty((len(H_g0), W.shape[0]), np.float64)
    for s in range(0, len(H_g0), chunk):
        Hc = H_g0[s:s + chunk]                          # (c, Na, T)
        proj = np.einsum("ba,nat->nbt", Wc, Hc)         # (c, Nb, T)
        P[s:s + chunk] = (np.abs(proj) ** 2).sum(axis=2)
    return P


# --------------------------------------------------------------------------- #
# position -> beam selection
# --------------------------------------------------------------------------- #
def aod_from_xy(xy_pred, gpos0, ue_h):
    """Unit world AoD gNB0 -> predicted UE position. xy_pred (n,2) -> (n,3)."""
    p = np.concatenate([xy_pred, np.full((len(xy_pred), 1), ue_h)], axis=1)
    d = p - gpos0
    return d / np.linalg.norm(d, axis=1, keepdims=True)


def topk_beams(beam_dirs, pred_dirs, k):
    """Indices (n,k) of the k codebook beams nearest (angularly) to each pred dir."""
    cos = pred_dirs @ beam_dirs.T                       # (n, Nb)
    return np.argsort(-cos, axis=1)[:, :k]


def realized_ratio(P, genie_idx, sel_idx):
    """Per-UE realized/exhaustive gain ratio: best beam power within the selected
    set / global-best beam power. P (n,Nb), genie_idx (n,), sel_idx (n,k)."""
    g_best = P[np.arange(len(P)), genie_idx]            # (n,)
    sel_best = np.take_along_axis(P, sel_idx, axis=1).max(axis=1)
    return sel_best / np.clip(g_best, 1e-30, None)


# --------------------------------------------------------------------------- #
# MU-MIMO sum-rate from selected beams (analog primary; hybrid optional)
# --------------------------------------------------------------------------- #
def _groups(idx, K):
    n = (len(idx) // K) * K
    return idx[:n].reshape(-1, K)                       # (G, K)


def mu_sumrate(H_af, sel_beam, W, groups, snr_lin, sc_stride=4, hybrid=False):
    """Mean MU sum-rate (bits/s/Hz) over user groups + subcarriers.

    H_af (M,Na,Nf) antenna-freq true channels; sel_beam (M,) chosen codebook index
    per user; W (Nb,Na) beams; groups (G,K) user indices (rows of the eval set).
    analog : precoder columns = the K selected beams (no digital ZF).
    hybrid : analog beams B (Na,K) + digital RZF on the K-dim effective channel
             H_eff[j,k] = h_j^H b_k (only a K x K matrix fed back)."""
    Nf = H_af.shape[2]
    scs = range(0, Nf, sc_stride)
    rates = []
    for grp in groups:
        B = W[sel_beam[grp]].T                          # (Na, K) analog beams
        for f in scs:
            Ht = H_af[grp, :, f].T                       # (Na, K) true channels
            if hybrid:
                Heff = np.conj(B).T @ Ht                 # (K, K): b_k^H h_j  -> col=user
                K = Heff.shape[0]
                reg = K / snr_lin
                Wbb = np.conj(Heff) @ np.linalg.inv(
                    Heff.T @ np.conj(Heff) + reg * np.eye(K))   # RZF on effective ch
                Wp = B @ Wbb                             # (Na, K) full precoder
            else:
                Wp = B.copy()                            # analog only
            pw = np.sum(np.abs(Wp) ** 2) + 1e-12
            Wp = Wp * np.sqrt(snr_lin / pw)              # total power = P, noise = 1
            Geff = np.conj(Ht).T @ Wp                    # (K, K): h_k^H w_j
            sig = np.abs(np.diag(Geff)) ** 2
            interf = (np.abs(Geff) ** 2).sum(axis=1) - sig
            rates.append(np.sum(np.log2(1.0 + sig / (interf + 1.0))))
    return float(np.mean(rates))


# --------------------------------------------------------------------------- #
# evaluate a set of position sources on one UE index set (all metrics vs k)
# --------------------------------------------------------------------------- #
def eval_block(label, idx, P, genie, H_af, los0, sources_xy, beam_dirs, W,
               gpos0, ue_h, k_list, K_users, snr_lin):
    Pi, gi, Hi, li = P[idx], genie[idx], H_af[idx], los0[idx]
    pred_dirs = {s: aod_from_xy(np.asarray(p, float), gpos0, ue_h)
                 for s, p in sources_xy.items()}
    subsets = {"all": np.ones(len(idx), bool), "los": li, "nlos": ~li}
    block = {"n": int(len(idx)), "n_los": int(li.sum()), "sources": {}}
    print(f"\n########## {label}: {len(idx)} UEs "
          f"({int(li.sum())} LOS / {int((~li).sum())} NLOS) ##########")

    print(f"-- realized gain 10log10(aided/exhaustive) dB | k={list(k_list)} --")
    for s in sources_xy:
        block["sources"][s] = {"gain_db": {}, "hit_rate": [], "sumrate": {}}
        for sub, m in subsets.items():
            row = [10 * np.log10(np.clip(realized_ratio(
                Pi[m], gi[m], topk_beams(beam_dirs, pred_dirs[s][m], k)).mean(),
                1e-6, None)) for k in k_list]
            block["sources"][s]["gain_db"][sub] = row
            print(f"  {s[:24]:<24} {sub:<5} " + "".join(f"{v:>6.2f}" for v in row))

    for s in sources_xy:                                # top-1 hit rate (genie in top-k)
        block["sources"][s]["hit_rate"] = [
            float((topk_beams(beam_dirs, pred_dirs[s], k) == gi[:, None]).any(1).mean())
            for k in k_list]

    groups = _groups(np.arange(len(idx)), K_users)
    sr_e = mu_sumrate(Hi, gi, W, groups, snr_lin)
    sr_eh = mu_sumrate(Hi, gi, W, groups, snr_lin, hybrid=True)
    block["sumrate_exhaustive"] = {"analog": sr_e, "hybrid": sr_eh}
    print(f"-- MU sum-rate K={K_users} | exhaustive sweep: analog {sr_e:.2f} hybrid {sr_eh:.2f} --")
    for s in sources_xy:
        an, hy = [], []
        for k in k_list:
            sel = topk_beams(beam_dirs, pred_dirs[s], k)
            best = sel[np.arange(len(idx)), np.take_along_axis(Pi, sel, 1).argmax(1)]
            an.append(mu_sumrate(Hi, best, W, groups, snr_lin))
            hy.append(mu_sumrate(Hi, best, W, groups, snr_lin, hybrid=True))
        block["sources"][s]["sumrate"] = {"analog": an, "hybrid": hy}
        print(f"  {s[:24]:<24} analog " + "".join(f"{v:>6.2f}" for v in an))
        print(f"  {'':<24} hybrid " + "".join(f"{v:>6.2f}" for v in hy))
    return block


# --------------------------------------------------------------------------- #
# driver
# --------------------------------------------------------------------------- #
def run(data_dir, seed=42, az_fov=70.0, el_fov=22.0, az_step=4.0, el_step=4.0,
        k_list=(1, 2, 4, 8, 16, 32), K_users=4, snr_db=20.0, ue_height=1.5,
        cal_az_step=1.5, cal_el_step=1.0, net_export=""):
    H, xy, los, indoor, meta, _ = load_with_toa(data_dir)
    n_rows, n_cols = int(meta["n_tx_rows"]), int(meta["n_tx_cols"])
    lam = C / float(meta["fc"])
    gpos0 = np.asarray(meta["gnbs"][0]["pos"], np.float64)
    bores0 = gnb_boresight(meta["gnbs"][0])
    ep0 = upa_elem_positions(bores0, n_rows, n_cols, lam)

    # reproduce the DL/classical test population: reach gNB0, then geo split (seed 42)
    fro = np.linalg.norm(H[:, 0].reshape(len(H), -1), axis=1)
    med = np.median(fro[fro > 0])
    keep = fro >= 1e-3 * med
    H, xy, los, indoor = H[keep], xy[keep], los[keep], indoor[keep]
    los0 = los[:, 0] if los.ndim == 2 else los
    H_g0 = H[:, 0]                                       # (M, Na, T) gNB0 delay-domain
    # Non-learned sources (genie/UL-AoA) involve no training -> evaluate the beam-
    # management PHYSICS on the full kept population for robust LOS/NLOS statistics.
    # (The net position source, Step B, will be restricted to the geo-test split.)
    te = np.arange(len(H))
    print(f"[beam] kept {len(H)} UEs (reach gNB0) | eval {len(te)} "
          f"({int(los0[te].sum())} LOS / {int((~los0[te]).sum())} NLOS) | lam {lam*100:.2f}cm")

    # ---- calibrate the global phase sign on pooled LOS (== classical_loc_baseline) ----
    cgrid = dir_grid(np.arange(0, 360, cal_az_step),
                     np.arange(-22.0, 22.0 + 1e-6, cal_el_step))
    ue_xyz = np.concatenate([xy, np.full((len(xy), 1), ue_height)], axis=1)
    lg = np.where(los0)[0][:300]
    def sign_err(sign):
        dd = aoa_directions(snapshot(H_g0[lg]), ep0, lam, sign, cgrid, bores0)
        td = ue_xyz[lg] - gpos0; td /= np.linalg.norm(td, axis=1, keepdims=True)
        return np.median(np.degrees(np.arccos(np.clip((dd * td).sum(1), -1, 1))))
    sign = 1.0 if sign_err(1.0) <= sign_err(-1.0) else -1.0
    print(f"[beam] phase sign {sign:+.0f} | pooled-LOS AoA err {sign_err(sign):.1f} deg")

    # ---- codebook + genie beams + antenna-freq channels on the full kept set ----
    W, beam_dirs = build_codebook(ep0, bores0, lam, sign, az_fov, el_fov, az_step, el_step)
    P = beam_power(H_g0, W)                              # (M, Nb) wideband beam power
    genie = P.argmax(axis=1)
    H_af = np.fft.fft(H_g0, axis=2)                      # (M, Na, Nf) antenna-freq
    # normalize each user/subcarrier to unit power (equal-power MU, isolates the
    # CSI/beam-selection effect from RT path-loss imbalance; == mu_mimo_eval).
    H_af = (H_af / (np.linalg.norm(H_af, axis=1, keepdims=True) + 1e-12)).astype(np.complex64)
    snr_lin = 10 ** (snr_db / 10.0)
    print(f"[beam] codebook N={W.shape[0]} beams (az+-{az_fov:.0f} el+-{el_fov:.0f} "
          f"@ {az_step:.0f}/{el_step:.0f} deg) | exhaustive sweep = {W.shape[0]}")

    # ---- UL-AoA beam-pointing baseline (NOT a position source: Bartlett tracks the
    # DOMINANT-PATH angle ~ the optimal beam, sidestepping the NLOS position ceiling
    # but needing an UL sounding/AoA estimate). Classical beam-acquisition control. ----
    aoa_dir = aoa_directions(snapshot(H_g0), ep0, lam, sign, cgrid, bores0)
    cls_xy = np.array([ray_plane_xy(gpos0, d, ue_height) for d in aoa_dir])
    np.clip(cls_xy, meta["xy_min"], meta["xy_max"], out=cls_xy)

    out = {"data_dir": data_dir, "seed": seed, "codebook_N": int(W.shape[0]),
           "K_users": K_users, "snr_db": snr_db, "k_list": list(k_list)}

    # ---- (1) full-population physics: genie ceiling + UL-AoA control ----
    phys = {"genie (true xy)": xy, "UL-AoA pointing (1gNB)": cls_xy}
    out["full_pop"] = eval_block("FULL POPULATION (physics)", np.arange(len(H)),
                                 P, genie, H_af, los0, phys, beam_dirs, W,
                                 gpos0, ue_height, k_list, K_users, snr_lin)

    # ---- (2) geo-test head-to-head: net positions (1 vs 3 gNB) vs genie/UL-AoA ----
    if net_export:
        z = np.load(net_export)
        xy_true = z["xy_true"].astype(np.float64)
        # align the export's test UEs to our kept array by nearest true xy (round-trip
        # of the net's xy normalization -> sub-meter match; bulletproof vs ordering).
        d2 = ((xy[None, :, :] - xy_true[:, None, :]) ** 2).sum(-1)
        te_idx = d2.argmin(axis=1)
        match_err = np.sqrt(d2[np.arange(len(te_idx)), te_idx]).max()
        print(f"\n[beam] net export: {len(te_idx)} test UEs aligned "
              f"(max match err {match_err:.3f} m)")
        if match_err > 1.0:
            print("  WARNING: alignment error > 1 m -- export/dataset mismatch?")
        net_src = {"genie (true xy)": xy[te_idx],
                   "UL-AoA pointing (1gNB)": cls_xy[te_idx]}
        for key in sorted(k for k in z.files if k.startswith("xy_pred_")):
            net_src[f"net {key.replace('xy_pred_', '')}"] = z[key].astype(np.float64)
        out["test_split"] = eval_block("GEO-TEST SPLIT (net head-to-head)", te_idx,
                                       P, genie, H_af, los0, net_src, beam_dirs, W,
                                       gpos0, ue_height, k_list, K_users, snr_lin)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="data/rt_munich_64ant_10000ue_3gnb_toa")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--az_fov", type=float, default=70.0)
    ap.add_argument("--el_fov", type=float, default=22.0)
    ap.add_argument("--az_step", type=float, default=4.0)
    ap.add_argument("--el_step", type=float, default=4.0)
    ap.add_argument("--k_list", default="1,2,4,8,16,32")
    ap.add_argument("--K_users", type=int, default=4)
    ap.add_argument("--snr_db", type=float, default=20.0)
    ap.add_argument("--net_export", default="",
                    help="npz from exp_multignb.py --export_pos; adds the net 1/3-gNB "
                         "position sources on the geo-test split (head-to-head vs genie).")
    ap.add_argument("--out", default="results/beamforming/beam_mgmt.json")
    args = ap.parse_args()
    summary = run(args.data_dir, seed=args.seed, az_fov=args.az_fov, el_fov=args.el_fov,
                  az_step=args.az_step, el_step=args.el_step,
                  k_list=tuple(int(x) for x in args.k_list.split(",")),
                  K_users=args.K_users, snr_db=args.snr_db, net_export=args.net_export)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\n-> {args.out}")
