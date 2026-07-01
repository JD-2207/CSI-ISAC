"""Identifiability diagnostic for single-gNB NLOS localization.

Question this answers: is the ~5 m (random) / ~20 m (geographic) localization
floor an INFORMATION limit (distinct positions produce near-identical observable
channels -> no estimator can separate them) or a LEARNABILITY / REPRESENTATION
gap (the position signal IS in the CSI, but the model can't learn a map that
generalizes across geography)?

Three estimator-INDEPENDENT measurements on the test split:

  (1) Channel-fingerprinting floor vs grid floor.
      - grid floor   = oracle spatial-1NN: spatial dist to the nearest TRAIN UE in
                       SPACE (best any fingerprint method could reach given DB density).
      - channel-1NN  = spatial error of the nearest TRAIN UE in CHANNEL space, under
                       two similarities: magnitude-Euclidean (what KNN used) and the
                       metric-free complex correlation rho=|<hi,hj>|/(||hi||||hj||).
      Read against the trained net (--net_mae): net << channel-1NN means the net
      learned a representation raw similarity misses -> representation IS a lever.

  (2) Intrinsic channel ambiguity = the information floor (model- and metric-free).
      For each test UE, the max rho to any SPATIALLY-FAR UE (> --far_m). A far UE
      with high rho is a confuser no receiver can resolve. We report the fraction of
      test UEs with rho_far above thresholds, and the spatial distance to that
      confuser (the error such an ambiguity would induce).

  (3) (1)+(2) split by LOS / NLOS.

  (optional, --ckpt) Learned-codeword 1NN spatial error: does the model's OWN
      representation make space-near <=> code-near (vs raw channel)? Direct probe of
      whether a learned representation already closes the ambiguity gap.

Decision rule:
  channel-1NN ~ grid floor & few far-confusers  -> learnability/representation limited
      -> channel charting / contrastive spatial loss is the right (cheap) lever.
  channel-1NN >> grid floor & many far-confusers -> information floor
      -> multi-gNB / added diversity is the right (expensive) lever.

Run in `venv`:  python exp/diag_identifiability.py --data_dir data/rt_munich_64ant_100000ue_los15
"""
import os
import sys
import json
import argparse

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from data_feed import build_multitask_feeds, denorm_xy


def _complex_flat(feed, idx):
    """Unit-norm complex channel vectors (n, D) + raw (un-normalized) for mag feat."""
    ch = feed.channel[idx]                                  # complex (n, Na, Nt)
    v = ch.reshape(len(idx), -1).astype(np.complex64)
    return v


def _pctl(e):
    return f"{e.mean():6.1f}{np.median(e):8.1f}{np.percentile(e, 90):8.1f}"


def _nn_spatial_err(sim, Ydb, Yq, larger_is_closer=True):
    """Given a (nq, ndb) similarity/distance matrix, return spatial error of the 1-NN."""
    idx = sim.argmax(1) if larger_is_closer else sim.argmin(1)
    return np.linalg.norm(Ydb[idx] - Yq, axis=1), idx


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="data/rt_munich_64ant_100000ue_los15")
    ap.add_argument("--split_mode", default="random", choices=["random", "geographic"])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--n_test", type=int, default=4000, help="test UEs evaluated")
    ap.add_argument("--db_size", type=int, default=20000, help="train fingerprint DB cap")
    ap.add_argument("--far_m", type=float, default=20.0, help="confuser must be > this far")
    ap.add_argument("--rho_thresh", default="0.9,0.95,0.99")
    ap.add_argument("--ckpt", default=None, help="optional: also probe learned codeword 1NN")
    ap.add_argument("--backbone", default="csinet")
    ap.add_argument("--net_mae", type=float, default=None, help="trained-net loc MAE for context")
    ap.add_argument("--out_dir", default="results/identifiability")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tr, va, te = build_multitask_feeds(args.data_dir, angular_dft=True, use_magnitude=True,
                                       seed=args.seed, return_flags=True,
                                       split_mode=args.split_mode)

    # ---- sample test + DB indices (into the FULL arrays via feed.indices) ----
    te_idx = np.asarray(te.indices)
    tr_idx = np.asarray(tr.indices)
    if len(te_idx) > args.n_test:
        te_idx = rng.choice(te_idx, args.n_test, replace=False)
    if len(tr_idx) > args.db_size:
        tr_idx = rng.choice(tr_idx, args.db_size, replace=False)

    Yte = denorm_xy(te.xy[te_idx], te.xy_min, te.xy_max, te.pos_norm)   # (nt,2) meters
    Ytr = denorm_xy(tr.xy[tr_idx], tr.xy_min, tr.xy_max, tr.pos_norm)
    los_te = te.los[te_idx].astype(bool)
    nlos = ~los_te
    print(f"[{args.split_mode}] test {len(te_idx)} ({los_te.sum()} LOS / {nlos.sum()} NLOS) "
          f"| DB {len(tr_idx)} | scene {Yte.min(0)}..{Yte.max(0)} m", flush=True)

    Vte = torch.from_numpy(_complex_flat(te, te_idx)).to(dev)          # (nt, D) complex
    Vtr = torch.from_numpy(_complex_flat(tr, tr_idx)).to(dev)
    Ute = Vte / (Vte.abs().pow(2).sum(1, keepdim=True).sqrt() + 1e-12)  # unit norm
    Utr = Vtr / (Vtr.abs().pow(2).sum(1, keepdim=True).sqrt() + 1e-12)
    mag_te = Vte.abs().cpu().numpy()                                    # |h| feature
    mag_tr = Vtr.abs().cpu().numpy()

    def chunked(fn, n, chunk=512):
        out = []
        for i in range(0, n, chunk):
            out.append(fn(i, min(i + chunk, n)))
        return np.concatenate(out)

    # ---- (1) grid floor: oracle spatial-1NN (test vs DB, in SPACE) ----
    def sp_block(a, b):
        d = np.linalg.norm(Yte[a:b, None, :] - Ytr[None, :, :], axis=2)
        return d.min(1), d.argmin(1)
    dsp = chunked(lambda a, b: sp_block(a, b)[0], len(te_idx))
    grid_err = dsp  # nearest train UE distance == oracle label error

    # ---- (1) channel-1NN, magnitude-Euclidean (matches KNN script) ----
    mt = torch.from_numpy(mag_te).to(dev); mr = torch.from_numpy(mag_tr).to(dev)
    def mageuc(a, b):
        d = torch.cdist(mt[a:b], mr)                # (chunk, ndb)
        return d.argmin(1).cpu().numpy()
    idx_mag = chunked(lambda a, b: mageuc(a, b), len(te_idx))
    mag_err = np.linalg.norm(Ytr[idx_mag] - Yte, axis=1)

    # ---- (1) channel-1NN, complex correlation (metric-free) ----
    def corr_db(a, b):
        S = (Ute[a:b].conj() @ Utr.T).abs()         # (chunk, ndb) rho
        return S.argmax(1).cpu().numpy()
    idx_corr = chunked(lambda a, b: corr_db(a, b), len(te_idx))
    corr_err = np.linalg.norm(Ytr[idx_corr] - Yte, axis=1)

    # ---- (2) intrinsic ambiguity: test-vs-test max rho to a SPATIALLY-FAR UE ----
    rho_far = np.empty(len(te_idx)); conf_dist = np.empty(len(te_idx))
    Yte_t = torch.from_numpy(Yte).to(dev)
    for i in range(0, len(te_idx), 512):
        j = min(i + 512, len(te_idx))
        S = (Ute[i:j].conj() @ Ute.T).abs()                         # (c, nt)
        D = torch.cdist(Yte_t[i:j], Yte_t)                          # (c, nt) meters
        S = torch.where(D > args.far_m, S, torch.full_like(S, -1.0))  # mask near UEs
        mx, am = S.max(1)
        rho_far[i:j] = mx.cpu().numpy()
        conf_dist[i:j] = D[torch.arange(j - i), am].cpu().numpy()

    thr = [float(x) for x in args.rho_thresh.split(",")]
    frac = {t: float((rho_far >= t).mean()) for t in thr}

    # ---- (opt) learned-codeword 1NN ----
    code_line = None
    if args.ckpt:
        from torch.utils.data import DataLoader, Subset
        from beamforming_eval import load_model
        net, cfg = load_model(args.ckpt, dev, backbone=args.backbone)
        net.eval()

        @torch.no_grad()
        def codes(feed, sel):
            # feed.indices are positions into the full arrays; feed[row] yields the
            # processed encoder input for the row-th split member -> map sel->row.
            pos = {v: k for k, v in enumerate(feed.indices)}
            rows = [pos[s] for s in sel]
            Z = []
            for i in range(0, len(rows), 256):
                batch = [feed[r] for r in rows[i:i + 256]]
                x = torch.stack([b[0] for b in batch]).to(dev)
                Z.append(net.encoder(x).cpu())
            return torch.cat(Z).numpy()
        zt = torch.from_numpy(codes(te, te_idx)).to(dev)
        zr = torch.from_numpy(codes(tr, tr_idx)).to(dev)
        idx_z = chunked(lambda a, b: torch.cdist(zt[a:b], zr).argmin(1).cpu().numpy(),
                        len(te_idx))
        code_line = np.linalg.norm(Ytr[idx_z] - Yte, axis=1)

    # ----------------------------------------------------------------- report
    def grp(e, name):
        return (f"  {name:<10}{_pctl(e)}   | LOS {_pctl(e[los_te])} | NLOS {_pctl(e[nlos])}")

    print(f"\n=== Identifiability ({args.split_mode} split, {args.data_dir}) ===")
    print(f"{'':12}{'MAE':>6}{'p50':>8}{'p90':>8}   (meters)")
    print(grp(grid_err, "grid floor"))     # oracle spatial-1NN
    print(grp(mag_err, "chan-1NN|h|"))     # magnitude-Euclidean fingerprint
    print(grp(corr_err, "chan-1NN rho"))   # correlation fingerprint (metric-free)
    if code_line is not None:
        print(grp(code_line, "code-1NN"))  # learned representation fingerprint
    if args.net_mae:
        print(f"  trained net (context): MAE {args.net_mae} m")

    print(f"\n--- intrinsic ambiguity (far = > {args.far_m:.0f} m, metric-free) ---")
    for t in thr:
        m = rho_far >= t
        cd = conf_dist[m]
        cd_s = f"confuser dist median {np.median(cd):5.1f} m" if m.any() else "—"
        print(f"  rho_far >= {t:.2f}: {100*frac[t]:5.1f}% of test UEs  | {cd_s}"
              f"  (LOS {100*(rho_far[los_te]>=t).mean():.1f}% / "
              f"NLOS {100*(rho_far[nlos]>=t).mean():.1f}%)")
    print(f"  rho_far distribution: median {np.median(rho_far):.3f}, "
          f"p90 {np.percentile(rho_far,90):.3f}, max {rho_far.max():.3f}")

    # gap diagnosis
    amb_gap = float(np.median(corr_err) - np.median(grid_err))
    print(f"\n--- verdict inputs ---")
    print(f"  ambiguity gap (chan-1NN rho p50 - grid floor p50): {amb_gap:+.1f} m")
    print(f"  far-confuser rate (rho>=0.9): {100*frac[0.9]:.1f}%" if 0.9 in frac else "")

    out = dict(
        data_dir=args.data_dir, split_mode=args.split_mode, n_test=len(te_idx),
        db_size=len(tr_idx), far_m=args.far_m,
        floors={
            "grid": dict(mae=float(grid_err.mean()), p50=float(np.median(grid_err))),
            "chan1nn_mag": dict(mae=float(mag_err.mean()), p50=float(np.median(mag_err))),
            "chan1nn_rho": dict(mae=float(corr_err.mean()), p50=float(np.median(corr_err)),
                                nlos_p50=float(np.median(corr_err[nlos]))),
        },
        ambiguity=dict(rho_far_median=float(np.median(rho_far)),
                       frac=frac,
                       confuser_dist_p50_at_0p9=(float(np.median(conf_dist[rho_far >= 0.9]))
                                                 if (rho_far >= 0.9).any() else None)),
        ambiguity_gap_m=amb_gap, net_mae=args.net_mae,
    )
    if code_line is not None:
        out["floors"]["code1nn"] = dict(mae=float(code_line.mean()),
                                        p50=float(np.median(code_line)))
    fn = os.path.join(args.out_dir, f"identifiability_{args.split_mode}.json")
    with open(fn, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nsaved -> {fn}")


if __name__ == "__main__":
    main()
