"""FAITHFUL channel charting vs supervised loc — the re-test of the mis-scoped
"charting NEGATIVE" (see code-vs-literature-audit / identifiability-diagnostic).

The dropped `charting_loss`/`triplet_charting_loss` used GROUND-TRUTH xy to build
their targets -> that is supervised metric learning, NOT channel charting. CC is
DEFINED as label-free (Studer 1807.05247 §II-B "without using the true spatial
locations"; Ferrand 2005.12242 "self-supervised"). This script implements CC
faithfully and tests where CC actually earns its keep — the LABEL-SCARCE regime:

  feature/encoder : the same angular-delay CSI image -> a small conv ChartEncoder
  dissimilarity   : CSI-CORRELATION  d_ij = 1 - |<h_i,h_j>|/(||h_i||||h_j||)
                    (Studer's metric-free dissimilarity; the diag_identifiability
                    primitive), NEVER xy. Siamese/MDS distance-preservation loss
                    (Studer SM eq.5 / Ferrand C_s eq.7), mean-normalized.
  transductive    : the loss runs over train UNION held-out(target)-region channels,
                    all UNLABELED -> the embedding can organize the held-out block
                    via channel similarity (the mechanism a label-based loss lacks).
  anchoring       : fit a linear chart->xy map on k labeled TRAIN anchors (lstsq),
                    apply to the held-out chart (semi-supervised, à la Ferrand
                    partial-supervision / UNILocPro LoS anchors). Test labels never used.

Arms, per label budget k (geographic split = the honest generalization test):
  supervised(k)   : same encoder, MSE-to-xy on k labeled train UEs (no unlabeled use)
  charting(k)     : label-free CC on ALL channels + k anchors for alignment
  supervised(all) : full-supervision reference line
Reports test loc MAE/p50/p90 AND trustworthiness/continuity (TW/CT, Studer §III) —
CC's native quality metric (chart valid up to isometry). HYPOTHESIS: charting(k)
beats supervised(k) at small k (uses unlabeled structure); the gap shrinks as k grows.

Run from src/ in venv (GPU). CPU smoke: --smoke (few UEs, 2 ep).
  python exp/exp_charting_faithful.py --data_dir data/rt_munich_64ant_100000ue_los15
"""
import argparse
import json
import os
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from data_feed import build_multitask_feeds, denorm_xy


class ChartEncoder(nn.Module):
    """Compact conv forward-charting function C: (2,Nc,Nt) angle-delay image -> R^chart_dim."""

    def __init__(self, chart_dim=2, ch=(32, 64, 128)):
        super().__init__()
        c0, c1, c2 = ch
        self.net = nn.Sequential(
            nn.Conv2d(2, c0, 3, 2, 1), nn.GroupNorm(8, c0), nn.SiLU(),     # 64->32
            nn.Conv2d(c0, c1, 3, 2, 1), nn.GroupNorm(8, c1), nn.SiLU(),    # 32->16
            nn.Conv2d(c1, c2, 3, 2, 1), nn.GroupNorm(8, c2), nn.SiLU(),    # 16->8
            nn.AdaptiveAvgPool2d(1), nn.Flatten())
        self.head = nn.Sequential(nn.Linear(c2, c2), nn.SiLU(), nn.Linear(c2, chart_dim))

    def forward(self, x):
        return self.head(self.net(x))


def gather_feed(feed, device, cap=None, seed=0):
    """Encoder inputs X (n,2,Nc,Nt), unit-norm complex V (n,D) for dissimilarity,
    xy in meters (n,2), and los flags — all in the SAME (feed.indices) order."""
    idx = np.asarray(feed.indices)
    if cap and len(idx) > cap:
        idx = np.random.default_rng(seed).choice(idx, cap, replace=False)
    pos = {v: k for k, v in enumerate(feed.indices)}
    rows = [pos[s] for s in idx]
    loader = DataLoader(Subset(feed, rows), batch_size=256)
    X = torch.cat([b[0] for b in loader])                     # (n,2,Nc,Nt) in `rows` order
    V = feed.channel[idx].reshape(len(idx), -1).astype(np.complex64)
    V = torch.from_numpy(V)
    V = V / (V.abs().pow(2).sum(1, keepdim=True).sqrt() + 1e-12)
    Y = denorm_xy(feed.xy[idx], feed.xy_min, feed.xy_max, feed.pos_norm).astype(np.float32)
    los = feed.los[idx].astype(bool)
    return X, V, torch.from_numpy(Y), los


def csi_dissim(Vb):
    """Studer correlation dissimilarity d_ij = 1 - |<h_i,h_j>| for unit-norm complex Vb."""
    G = (Vb.conj() @ Vb.T).abs().clamp(0, 1)                  # (B,B) rho
    return 1.0 - G


def siamese_loss(emb, d_target, eps=1e-6):
    """Mean-normalized distance-preservation (Studer SM / Ferrand Siamese C_s)."""
    B = emb.shape[0]
    de = torch.cdist(emb, emb)
    iu = torch.triu_indices(B, B, 1, device=emb.device)
    de = de[iu[0], iu[1]]; dx = d_target[iu[0], iu[1]]
    de = de / (de.mean() + eps); dx = dx / (dx.mean() + eps)
    return F.mse_loss(de, dx)


def train_charting(X, V, device, chart_dim, epochs, bs, lr, log):
    """Label-free transductive CC: X/V already include train+target channels (no labels)."""
    enc = ChartEncoder(chart_dim).to(device)
    opt = torch.optim.AdamW(enc.parameters(), lr=lr, weight_decay=1e-4)
    n = X.shape[0]
    for ep in range(epochs):
        enc.train(); perm = torch.randperm(n); tot = 0.0; nb = 0
        for i in range(0, n - bs + 1, bs):
            mb = perm[i:i + bs]
            xb = X[mb].to(device)
            d = csi_dissim(V[mb].to(device))
            loss = siamese_loss(enc(xb), d)
            opt.zero_grad(); loss.backward(); opt.step()
            tot += loss.item(); nb += 1
        if log and (ep % max(1, epochs // 5) == 0 or ep == epochs - 1):
            print(f"    [CC {ep+1:3d}/{epochs}] siamese {tot/max(nb,1):.4f}", flush=True)
    return enc


def train_supervised(X, Y, device, epochs, bs, lr, chart_dim=2):
    """Supervised loc baseline: same encoder arch, MSE-to-xy (meters) on the given labels."""
    enc = ChartEncoder(chart_dim=2).to(device)
    opt = torch.optim.AdamW(enc.parameters(), lr=lr, weight_decay=1e-4)
    n = X.shape[0]
    for ep in range(epochs):
        enc.train(); perm = torch.randperm(n)
        for i in range(0, max(1, n - bs + 1), bs):
            mb = perm[i:i + bs]
            pred = enc(X[mb].to(device))
            loss = F.mse_loss(pred, Y[mb].to(device))
            opt.zero_grad(); loss.backward(); opt.step()
    return enc


@torch.no_grad()
def embed(enc, X, device, bs=256):
    enc.eval()
    return torch.cat([enc(X[i:i + bs].to(device)).cpu() for i in range(0, X.shape[0], bs)])


def fit_linear(src, dst):
    """Least-squares affine src->dst: [src,1] @ W = dst. src (n,d), dst (n,2)."""
    A = torch.cat([src, torch.ones(src.shape[0], 1)], 1)
    W = torch.linalg.lstsq(A, dst).solution
    return W


def apply_linear(src, W):
    return torch.cat([src, torch.ones(src.shape[0], 1)], 1) @ W


def mae_stats(pred, true):
    e = (pred - true).norm(dim=1).numpy()
    return float(e.mean()), float(np.median(e)), float(np.percentile(e, 90))


def tw_ct(chart, truth, K):
    """Trustworthiness & continuity (Studer §III) between chart and true-space neighborhoods."""
    chart = chart.numpy(); truth = truth.numpy(); n = len(chart)
    Dc = np.linalg.norm(chart[:, None] - chart[None], axis=2)
    Dt = np.linalg.norm(truth[:, None] - truth[None], axis=2)
    rc = Dc.argsort(1).argsort(1); rt = Dt.argsort(1).argsort(1)   # ranks (0=self)
    tw = ct = 0.0
    for i in range(n):
        nn_c = np.argsort(Dc[i])[1:K + 1]                          # chart neighbors
        nn_t = np.argsort(Dt[i])[1:K + 1]                          # true neighbors
        fc = [j for j in nn_c if j not in set(nn_t)]               # false neighbors
        mc = [j for j in nn_t if j not in set(nn_c)]               # missed neighbors
        tw += sum(rt[i, j] - K for j in fc)
        ct += sum(rc[i, j] - K for j in mc)
    norm = 2.0 / (n * K * (2 * n - 3 * K - 1))
    return float(1 - norm * tw), float(1 - norm * ct)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="data/rt_munich_64ant_100000ue_los15")
    ap.add_argument("--chart_dim", type=int, default=2)
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--sup_epochs", type=int, default=120)
    ap.add_argument("--batch_size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--budgets", default="50,100,200,500,1000")
    ap.add_argument("--n_train", type=int, default=8000, help="train-region channel cap")
    ap.add_argument("--n_test", type=int, default=2000, help="held-out target channels")
    ap.add_argument("--block_m", type=float, default=25.0)
    ap.add_argument("--margin_m", type=float, default=5.0)
    ap.add_argument("--tw_k", type=int, default=0, help="0=auto 0.05*n_test")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--cpu", action="store_true", help="force CPU (smoke without touching a busy GPU)")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out_dir", default="results/charting_faithful")
    args = ap.parse_args()
    if args.smoke:
        args.n_train, args.n_test, args.epochs, args.sup_epochs = 300, 200, 2, 2
        args.budgets = "50,100"
    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device("cpu" if args.cpu or not torch.cuda.is_available() else "cuda")
    if device.type == "cpu":
        torch.set_num_threads(1)
    torch.manual_seed(args.seed); np.random.seed(args.seed)

    tr, va, te = build_multitask_feeds(args.data_dir, angular_dft=True, use_magnitude=True,
                                       seed=args.seed, return_flags=True, split_mode="geographic")
    Xtr, Vtr, Ytr, _ = gather_feed(tr, device, cap=args.n_train, seed=args.seed)
    Xte, Vte, Yte, _ = gather_feed(te, device, cap=args.n_test, seed=args.seed)
    print(f"[faithful CC] geo split | train {len(Xtr)} (labeled region) | "
          f"test {len(Xte)} (held-out target) | chart_dim={args.chart_dim} | device={device}", flush=True)

    # transductive label-free CC over train UNION target channels (NO labels used here)
    Xcc = torch.cat([Xtr, Xte]); Vcc = torch.cat([Vtr, Vte])
    print("  training label-free transductive charting ...", flush=True)
    enc_cc = train_charting(Xcc, Vcc, device, args.chart_dim, args.epochs,
                            args.batch_size, args.lr, log=True)
    chart_te = embed(enc_cc, Xte, device)
    chart_tr = embed(enc_cc, Xtr, device)

    K = args.tw_k or max(5, int(0.05 * len(Xte)))
    tw, ct = tw_ct(chart_te, Yte, K)
    print(f"  chart quality (held-out, K={K}): trustworthiness {tw:.3f} | continuity {ct:.3f}", flush=True)

    budgets = [int(b) for b in args.budgets.split(",") if b]
    rng = np.random.default_rng(args.seed)
    rows = {}
    # full-supervision reference
    enc_full = train_supervised(Xtr, Ytr, device, args.sup_epochs, args.batch_size, args.lr)
    rows["supervised(all)"] = mae_stats(embed(enc_full, Xte, device), Yte)
    for k in budgets:
        k = min(k, len(Xtr))
        anc = rng.choice(len(Xtr), k, replace=False)
        # charting(k): align the (frozen, label-free) chart with k anchors
        W = fit_linear(chart_tr[anc], Ytr[anc])
        rows[f"charting(k={k})"] = mae_stats(apply_linear(chart_te, W), Yte)
        # supervised(k): same encoder arch trained on the same k labels
        enc_k = train_supervised(Xtr[anc], Ytr[anc], device, args.sup_epochs,
                                 min(args.batch_size, k), args.lr)
        rows[f"supervised(k={k})"] = mae_stats(embed(enc_k, Xte, device), Yte)
        print(f"  k={k:5d}: charting MAE {rows[f'charting(k={k})'][0]:6.1f} m  | "
              f"supervised MAE {rows[f'supervised(k={k})'][0]:6.1f} m", flush=True)

    print(f"\n{'='*64}\nFAITHFUL CHANNEL CHARTING vs SUPERVISED (geo split)\n{'='*64}")
    print(f"trustworthiness {tw:.3f} | continuity {ct:.3f}  (chart, held-out target)")
    print(f"{'arm':<20}{'MAE':>8}{'p50':>8}{'p90':>8}  (m)")
    for kk, (mae, p50, p90) in rows.items():
        print(f"{kk:<20}{mae:>8.1f}{p50:>8.1f}{p90:>8.1f}")
    for k in budgets:
        k = min(k, len(Xtr))
        cc = rows[f"charting(k={k})"][0]; su = rows[f"supervised(k={k})"][0]
        print(f"  k={k}: charting {'BEATS' if cc < su - 0.3 else 'ties/loses'} "
              f"supervised ({cc:.1f} vs {su:.1f} m, Δ {cc-su:+.1f})")

    out = dict(data_dir=args.data_dir, chart_dim=args.chart_dim, n_train=len(Xtr),
               n_test=len(Xte), budgets=budgets, trustworthiness=tw, continuity=ct,
               rows={k: dict(mae=v[0], p50=v[1], p90=v[2]) for k, v in rows.items()})
    with open(os.path.join(args.out_dir, "charting_faithful.json"), "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nsaved -> {args.out_dir}/charting_faithful.json")


if __name__ == "__main__":
    main()
