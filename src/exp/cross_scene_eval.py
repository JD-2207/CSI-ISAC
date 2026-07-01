"""Cross-scene generalization: a Munich-trained ISAC model evaluated on Paris (etoile).

Tests the [[identifiability-diagnostic]] prediction that single-snapshot loc is a SCENE-SPECIFIC
fingerprint (should COLLAPSE zero-shot across scenes), while CSI reconstruction rides on
angular-delay sparsity that is scene-AGNOSTIC (should degrade-but-RECOVER). Then a few-shot
fine-tune curve quantifies how much target-scene data buys each head back -> the practical
"cheap re-instantiation via the RT digital twin" boundary.

Protocol:
  * zero-shot: load a Munich checkpoint, run inference on the etoile geo-split test set.
  * few-shot:  warm-start from the same checkpoint, fine-tune on N etoile (geo-split) TRAIN
               samples for a few epochs, re-eval the SAME etoile test set. Sweep N.
All metrics split by LOS/NLOS (the scenes' aggregate LOS ratios differ, so we compare matched
conditions). recon NMSE is per-sample normalized => scene-agnostic/comparable. Loc is reported
in TARGET-frame meters (best-case affine alignment via each scene's own min-max bounds; absolute
cross-frame loc is undefined) and in normalized [0,1] space.

Run in venv from src/:
  mamba run -n venv python exp/cross_scene_eval.py \
      --ckpt checkpoint/los_compare_100k/joint_los15_az170.pt \
      --src_data data/rt_munich_64ant_100000ue_los15 \
      --tgt_data data/rt_etoile_64ant_10000ue
"""
import os
import sys
import json
import copy
import argparse

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from data_feed import build_multitask_feeds, denorm_xy
from multitask_ae import MultiTaskAE
from multitask_train import add_awgn, nmse_per_sample


def build_model(cfg, device):
    net = MultiTaskAE(cfg["encoded_dim"], cfg["Nc"], cfg["Nt"], backbone=cfg["backbone"],
                      use_magnitude=cfg["use_magnitude"], loc_source=cfg["loc_source"],
                      code_bits=cfg.get("code_bits"), loc_prob=cfg.get("loc_prob", False),
                      loc_sigma_detached=cfg.get("loc_sigma_detached", False),
                      loc_fourier_features=cfg.get("loc_fourier_features", 0),
                      loc_fourier_scale=cfg.get("loc_fourier_scale", 10.0)).to(device)
    return net


@torch.no_grad()
def evaluate(net, feed, cfg, snr_val, device):
    """Return per-UE nmse, loc err (m, target-frame), loc err (normalized), LOS flag."""
    net.eval()
    NM, EM, EN, LOS = [], [], [], []
    for batch in DataLoader(feed, batch_size=256):
        ch, xy = batch[0].to(device), batch[1].to(device)
        mag = batch[2].to(device) if cfg["use_magnitude"] else None
        out = net(add_awgn(ch, snr_val), mag)
        NM.append(nmse_per_sample(out["csi"], ch).cpu().numpy())
        pn = out["xy"].cpu().numpy(); tn = xy.cpu().numpy()
        EN.append(np.linalg.norm(pn - tn, axis=1))
        p = denorm_xy(pn, feed.xy_min, feed.xy_max, feed.pos_norm)
        t = denorm_xy(tn, feed.xy_min, feed.xy_max, feed.pos_norm)
        EM.append(np.linalg.norm(p - t, axis=1))
        LOS.append(batch[3].numpy().astype(bool)[:, 0])
    return (np.concatenate(NM), np.concatenate(EM),
            np.concatenate(EN), np.concatenate(LOS))


def stat_block(nm, em, en, los):
    def grp(mask):
        if mask.sum() == 0:
            return None
        return dict(n=int(mask.sum()),
                    nmse_db=float(10 * np.log10(nm[mask].mean())),
                    loc_mae_m=float(em[mask].mean()), loc_p50_m=float(np.median(em[mask])),
                    loc_norm_p50=float(np.median(en[mask])))
    return dict(all=grp(np.ones_like(los)), los=grp(los), nlos=grp(~los))


def fmt(tag, b):
    if b is None:
        return f"  {tag:<10} n=0"
    return (f"  {tag:<10} n={b['n']:>5}  NMSE {b['nmse_db']:7.2f} dB  "
            f"loc {b['loc_mae_m']:6.1f} m (p50 {b['loc_p50_m']:5.1f}, norm {b['loc_norm_p50']:.3f})")


def finetune(net, feed, cfg, n_shots, epochs, lr, snr_range, device, seed=0):
    """Warm-start fine-tune on the first n_shots samples of the target train feed."""
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(feed))[:n_shots]
    sub = torch.utils.data.Subset(feed, idx.tolist())
    loader = DataLoader(sub, batch_size=min(64, n_shots), shuffle=True, drop_last=False)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    net.train()
    for _ in range(epochs):
        for batch in loader:
            ch, xy = batch[0].to(device), batch[1].to(device)
            mag = batch[2].to(device) if cfg["use_magnitude"] else None
            snr = float(rng.uniform(*snr_range))
            out = net(add_awgn(ch, snr), mag)
            l_rec = nmse_per_sample(out["csi"], ch).mean()
            l_loc = ((out["xy"] - xy) ** 2).sum(dim=1).mean()
            (l_rec + l_loc).backward()
            opt.step(); opt.zero_grad()
    return net


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="checkpoint/los_compare_100k/joint_los15_az170.pt")
    ap.add_argument("--src_data", default="data/rt_munich_64ant_100000ue_los15")
    ap.add_argument("--tgt_data", default="data/rt_etoile_64ant_10000ue")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--snr_val", type=float, default=10.0)
    ap.add_argument("--shots", type=int, nargs="+", default=[100, 500, 2000])
    ap.add_argument("--ft_epochs", type=int, default=30)
    ap.add_argument("--ft_lr", type=float, default=3e-4)
    ap.add_argument("--split_mode", default="geographic")
    ap.add_argument("--out", default="results/cross_scene/etoile_xscene.json")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(args.ckpt, map_location=device)
    cfg = ck["cfg"]
    print(f"source ckpt: {args.ckpt}  (backbone {cfg['backbone']}, loc_source {cfg['loc_source']})")

    # target (etoile) feeds: geo split train pool / held-out test
    tr_t, _, te_t = build_multitask_feeds(
        args.tgt_data, angular_dft=cfg["angular_dft"], use_magnitude=cfg["use_magnitude"],
        seed=args.seed, return_flags=True, split_mode=args.split_mode)
    # source (munich) reference test
    _, _, te_s = build_multitask_feeds(
        args.src_data, angular_dft=cfg["angular_dft"], use_magnitude=cfg["use_magnitude"],
        seed=args.seed, return_flags=True, split_mode=args.split_mode)

    net = build_model(cfg, device); net.load_state_dict(ck["model"])

    print("\n=== SOURCE (Munich) test — reference ceiling ===")
    s = stat_block(*evaluate(net, te_s, cfg, args.snr_val, device))
    for k in ("all", "los", "nlos"):
        print(fmt(k, s[k]))

    print("\n=== ZERO-SHOT on TARGET (etoile) ===")
    z = stat_block(*evaluate(net, te_t, cfg, args.snr_val, device))
    for k in ("all", "los", "nlos"):
        print(fmt(k, z[k]))

    results = dict(ckpt=args.ckpt, src=args.src_data, tgt=args.tgt_data,
                   snr_val=args.snr_val, source=s, zero_shot=z, few_shot={})
    print(f"\n=== FEW-SHOT fine-tune curve (epochs={args.ft_epochs}, lr={args.ft_lr}) ===")
    for n in args.shots:
        if n > len(tr_t):
            continue
        net_ft = build_model(cfg, device); net_ft.load_state_dict(ck["model"])
        finetune(net_ft, tr_t, cfg, n, args.ft_epochs, args.ft_lr, (0.0, 20.0), device)
        b = stat_block(*evaluate(net_ft, te_t, cfg, args.snr_val, device))
        results["few_shot"][str(n)] = b
        print(f"\n[{n} shots]")
        for k in ("all", "los", "nlos"):
            print(fmt(k, b[k]))

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\njson -> {args.out}")


if __name__ == "__main__":
    main()
