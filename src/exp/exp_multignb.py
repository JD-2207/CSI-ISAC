"""Multi-gNB cooperative-localization A/B (roadmap "NEXT — multi-gNB").

Trains TWO arms on the SAME 10k 2-gNB dataset + identical geographic split + seed:
  control = 1 gNB (gNB0 only, == the los15 single-gNB setup, ~the §3 baseline)
  dual    = 2 gNB (gNB0 + the 150 m triangulation anchor)
Everything else (shared CsiNet+ enc256, masked-concat fusion, joint uncertainty
weighting + MSE loc, 120ep, bs32, SNR schedule) is held fixed so the only variable
is the number of anchors.

Honest expectation (memory identifiability-diagnostic): single-gNB channel ambiguity
is ~0, so the 2nd anchor should help the TAIL (deep-indoor/NLOS UEs) far more than the
median. P90 IS THE KEY METRIC; p50/MAE are secondary.

Writes results/multignb/10k/multignb_ab.json.

  python exp/exp_multignb.py                       # full A/B (joint), 10k geo split
  python exp/exp_multignb.py --task loc            # loc-only isolation
  python exp/exp_multignb.py --smoke               # tiny CPU sanity (3 ep, few UEs)
"""

import argparse
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data_feed import build_multignb_feeds, denorm_xy
from multignb_ae import MultiAnchorAE
from multitask_train import (nmse_per_sample, add_awgn, UncertaintyWeighting,
                             set_random_state, _fmt_hms, gaussian_nll)


def _add_awgn_multi(channels, snr_db):
    """AWGN per anchor on a (B, G, 2, Nc, Nt) batch (per-sample noise, like add_awgn)."""
    B, G = channels.shape[0], channels.shape[1]
    flat = channels.reshape(B * G, *channels.shape[2:])
    return add_awgn(flat, snr_db).reshape(channels.shape)


def _recon_nmse_masked(csi, target, mask):
    """Mean reconstruction NMSE over REACHED (anchor,UE) pairs only.

    csi/target (B, G, 2, Nc, Nt), mask (B, G) bool. Unreached anchors carry
    meaningless ~unit-norm noise (raw channel ~0), so they are excluded — both
    from the loss and from the reported NMSE (recon-nmse-zero-norm-bug)."""
    B, G = csi.shape[0], csi.shape[1]
    nm = nmse_per_sample(csi.reshape(B * G, *csi.shape[2:]),
                         target.reshape(B * G, *target.shape[2:])).reshape(B, G)
    m = mask.float()
    denom = m.sum().clamp_min(1.0)
    return (nm * m).sum() / denom


@torch.no_grad()
def evaluate(net, loader, feed, device, snr_db, use_magnitude, do_recon):
    net.eval()
    errs, nmse_terms, nmse_w = [], 0.0, 0.0
    for batch in loader:
        ch = batch[0].to(device)
        xy = batch[1].to(device)
        idx = 2
        mag = batch[idx].to(device) if use_magnitude else None
        if use_magnitude:
            idx += 1
        mask = batch[idx].to(device)
        x_in = _add_awgn_multi(ch, snr_db) if snr_db is not None else ch
        out = net(x_in, mag, mask)
        p = denorm_xy(out["xy"].cpu().numpy(), feed.xy_min, feed.xy_max, feed.pos_norm)
        t = denorm_xy(xy.cpu().numpy(), feed.xy_min, feed.xy_max, feed.pos_norm)
        errs.append(np.linalg.norm(p - t, axis=1))
        if do_recon:
            w = mask.float().sum().item()
            nmse_terms += _recon_nmse_masked(out["csi"], ch, mask).item() * w
            nmse_w += w
    errs = np.concatenate(errs)
    res = {"loc_mae_m": float(errs.mean()),
           "loc_p50_m": float(np.median(errs)),
           "loc_p90_m": float(np.percentile(errs, 90))}
    if do_recon and nmse_w > 0:
        res["nmse_db"] = float(10 * np.log10(max(nmse_terms / nmse_w, 1e-12)))
    return res


@torch.no_grad()
def predict_xy(net, feed, device, snr_db, use_magnitude):
    """Per-UE predicted + true [X,Y] in meters over `feed` (no shuffle -> stable order).

    Used to EXPORT net positions (beam_mgmt_eval.py / positioning_matrix.py). The export is
    aligned downstream by true xy, so ordering is not load-bearing, but DataLoader(shuffle=False)
    keeps it deterministic anyway. With a probabilistic head (`net.loc_prob`) also returns the
    per-UE positional sigma in METERS = sqrt(sum_coord (exp(0.5*logvar)*span_coord)^2), the
    38.857 §9 Protection-Level input; else sigma is None."""
    net.eval()
    loader = DataLoader(feed, batch_size=64)
    lo, hi = feed.pos_norm
    span = (np.asarray(feed.xy_max) - np.asarray(feed.xy_min)) / (hi - lo)   # per-coord m/unit
    preds, trues, sigmas = [], [], []
    prob = getattr(net, "loc_prob", False)
    for batch in loader:
        ch = batch[0].to(device)
        idx = 2
        mag = batch[idx].to(device) if use_magnitude else None
        if use_magnitude:
            idx += 1
        mask = batch[idx].to(device)
        x_in = _add_awgn_multi(ch, snr_db) if snr_db is not None else ch
        out = net(x_in, mag, mask)
        preds.append(denorm_xy(out["xy"].cpu().numpy(), feed.xy_min, feed.xy_max, feed.pos_norm))
        trues.append(denorm_xy(batch[1].numpy(), feed.xy_min, feed.xy_max, feed.pos_norm))
        if prob:
            lv = out["xy_logvar"].detach().clamp(-20.0, 20.0)   # guard exp() overflow -> finite sigma
            sig_m = np.exp(0.5 * lv.cpu().numpy()) * span        # (B,2) meters
            sigmas.append(np.sqrt((sig_m ** 2).sum(axis=1)))     # (B,) positional
    sigma = np.concatenate(sigmas) if sigmas else None
    return np.concatenate(preds), np.concatenate(trues), sigma


def train_arm(tr, va, te, n_gnb_use, *, encoded_dim=256, epochs=120, lr=1e-3,
              batch_size=32, warmup_epochs=15, snr_train=(0.0, 20.0), snr_val=10.0,
              weight_decay=1e-4, task="joint", use_magnitude=True, seed=42,
              verbose=True, tag="", return_net=False, loc_prob=False,
              loc_sigma_weight=1.0, loc_source="codeword"):
    """Train one arm (n_gnb_use anchors) and return its test metrics + history."""
    assert task in ("joint", "loc")
    do_recon = task == "joint"
    set_random_state(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    Nc, Nt = tr.channel.shape[2], tr.channel.shape[3]

    train_loader = DataLoader(tr, batch_size=batch_size, shuffle=True, drop_last=True)
    val_loader = DataLoader(va, batch_size=batch_size)
    test_loader = DataLoader(te, batch_size=batch_size)

    net = MultiAnchorAE(encoded_dim, n_gnb_use, Nc, Nt, use_magnitude=use_magnitude,
                        do_recon=do_recon, loc_prob=loc_prob, loc_source=loc_source).to(device)
    params = list(net.parameters())
    uw = None
    if task == "joint":
        uw = UncertaintyWeighting(2).to(device)
        params += list(uw.parameters())
    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    if verbose:
        print(f"[{tag}] device={device} G={n_gnb_use} Nc={Nc} Nt={Nt} task={task} "
              f"train/val/test={len(tr)}/{len(va)}/{len(te)}")

    best = {"loc_mae_m": float("inf")}
    best_state, history, t0 = None, [], time.time()
    for epoch in range(epochs):
        net.train()
        loc_on = (task == "loc") or (epoch >= warmup_epochs)
        for batch in train_loader:
            ch = batch[0].to(device)
            xy = batch[1].to(device)
            idx = 2
            mag = batch[idx].to(device) if use_magnitude else None
            if use_magnitude:
                idx += 1
            mask = batch[idx].to(device)
            x_in = _add_awgn_multi(ch, snr_train)
            out = net(x_in, mag, mask)

            l_loc = F.mse_loss(out["xy"], xy)           # MSE trains the mean (point estimate)
            if do_recon:
                l_rec = _recon_nmse_masked(out["csi"], ch, mask)
                loss = l_rec if not loc_on else uw([l_rec, l_loc])
            else:
                loss = l_loc
            if loc_prob and loc_on:
                # decoupled sigma (matches multitask_train nll_decoupled): a SEPARATE term added
                # OUTSIDE the uncertainty-weighting so the detached logvar head can't destabilize
                # the recon<->loc balance (folding it into uw made the 3gNB logvar diverge to inf).
                l_sigma = gaussian_nll(out["xy"].detach(), out["xy_logvar"], xy)
                loss = loss + loc_sigma_weight * l_sigma
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        scheduler.step()

        val = evaluate(net, val_loader, va, device, snr_val, use_magnitude, do_recon)
        history.append({"epoch": epoch, "loc_on": loc_on, **val})
        improved = loc_on and val["loc_mae_m"] < best["loc_mae_m"]
        if improved:
            best = {**val, "epoch": epoch}
            best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
        if verbose:
            el = time.time() - t0
            eta = el / (epoch + 1) * (epochs - epoch - 1)
            extra = f" NMSE {val.get('nmse_db', float('nan')):.1f}dB" if do_recon else ""
            print(f"[{tag}|{epoch+1:3d}/{epochs}] loc {val['loc_mae_m']:5.1f}m "
                  f"(p50 {val['loc_p50_m']:.1f} p90 {val['loc_p90_m']:.1f}){extra} | "
                  f"ETA {_fmt_hms(eta)}{' *' if improved else ''}", flush=True)

    if best_state is not None:
        net.load_state_dict(best_state)
    test = evaluate(net, test_loader, te, device, snr_val, use_magnitude, do_recon)
    if verbose:
        print(f"[{tag}] BEST val MAE {best.get('loc_mae_m', float('nan')):.2f}m "
              f"@ep{best.get('epoch','-')} | TEST loc MAE {test['loc_mae_m']:.1f}m "
              f"(p50 {test['loc_p50_m']:.1f} p90 {test['loc_p90_m']:.1f})")
    out = {"best": best, "test": test, "history": history}
    if return_net:
        out["net"] = net
    return out


def _subset(feed, n):
    """Tiny smoke subset: keep the first n indices of a feed split (shares arrays)."""
    feed.indices = feed.indices[:n]
    return feed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="data/rt_munich_64ant_10000ue_2gnb")
    ap.add_argument("--out", default="results/multignb/10k/multignb_ab.json")
    ap.add_argument("--task", default="joint", choices=["joint", "loc"])
    ap.add_argument("--encoded_dim", type=int, default=256)
    ap.add_argument("--epochs", type=int, default=120)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--warmup_epochs", type=int, default=15)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--snr_val", type=float, default=10.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max_gnb", type=int, default=2,
                    help="sweep arms 1..max_gnb anchors (e.g. 3 for the 1/2/3 study). "
                         "All arms keep the SAME gNB0-reachable UEs (controlled A/B).")
    ap.add_argument("--smoke", action="store_true",
                    help="tiny CPU sanity: 3 epochs, ~400 UEs, all arms")
    ap.add_argument("--export_pos", default="",
                    help="if set, write per-arm test-set predicted+true [X,Y] (meters) "
                         "to this .npz for beam_mgmt_eval.py / positioning_matrix.py "
                         "(aligned by true xy; + per-UE sigma when --loc_prob).")
    ap.add_argument("--loc_prob", action="store_true",
                    help="probabilistic (decoupled-sigma) loc head -> per-UE sigma export "
                         "= the 38.857 §9 Protection-Level input. Mean stays MSE-trained.")
    ap.add_argument("--loc_source", default="codeword", choices=["codeword", "channel_conv"],
                    help="'codeword' = fused per-anchor feedback codeword (zero incremental RS, "
                         "the headline arm); 'channel_conv' = per-anchor FULL-CIR through a shared "
                         "conv front-end (no compression) = the multi-gNB full-CIR DL upper bound.")
    args = ap.parse_args()

    if args.smoke:
        args.epochs, args.warmup_epochs = 3, 1

    base = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_dir = args.data_dir if os.path.isabs(args.data_dir) else os.path.join(base, args.data_dir)
    out_path = args.out if os.path.isabs(args.out) else os.path.join(base, args.out)

    results = {}
    pos_export = {} if args.export_pos else None
    arms = [(g, f"{g}gNB") for g in range(1, args.max_gnb + 1)]
    for n_gnb_use, tag in arms:
        # rebuild feeds per arm so n_gnb_use selects the anchors; split/seed identical
        tr, va, te = build_multignb_feeds(data_dir, n_gnb_use=n_gnb_use,
                                          split_mode="geographic", seed=args.seed)
        if args.smoke:
            tr, va, te = _subset(tr, 400), _subset(va, 100), _subset(te, 100)
        res = train_arm(tr, va, te, n_gnb_use, encoded_dim=args.encoded_dim,
                        epochs=args.epochs, lr=args.lr, batch_size=args.batch_size,
                        warmup_epochs=args.warmup_epochs, snr_val=args.snr_val,
                        task=args.task, seed=args.seed, tag=tag,
                        return_net=bool(args.export_pos), loc_prob=args.loc_prob,
                        loc_source=args.loc_source)
        results[tag] = res["test"]
        results[tag]["best_val"] = res["best"]
        if pos_export is not None:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            pred, true, sigma = predict_xy(res["net"], te, device, args.snr_val, use_magnitude=True)
            pos_export[f"xy_pred_{tag}"] = pred.astype(np.float32)
            pos_export["xy_true"] = true.astype(np.float32)   # identical across arms
            pos_export["loc_source"] = np.array(args.loc_source)   # codeword | channel_conv
            if sigma is not None:
                pos_export[f"xy_sigma_{tag}"] = sigma.astype(np.float32)

    # deltas vs the 1-gNB control (negative = improvement) for every added anchor
    mkeys = ("loc_mae_m", "loc_p50_m", "loc_p90_m")
    ctrl = results["1gNB"]
    deltas = {tag: {k: results[tag][k] - ctrl[k] for k in mkeys}
              for _, tag in arms if tag != "1gNB"}
    summary = {"task": args.task, "data_dir": data_dir, "seed": args.seed,
               "epochs": args.epochs, "loc_source": args.loc_source, "arms": results,
               "delta_vs_1gNB": deltas}

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2)

    if pos_export is not None:
        exp_path = args.export_pos if os.path.isabs(args.export_pos) else os.path.join(base, args.export_pos)
        os.makedirs(os.path.dirname(exp_path), exist_ok=True)
        np.savez(exp_path, **pos_export)
        print(f"  -> position export {exp_path} "
              f"({len(pos_export['xy_true'])} test UEs, arms: "
              f"{[k for k in pos_export if k.startswith('xy_pred')]})")

    print("\n=== Multi-gNB A/B (geographic split, 10k) ===")
    for _, tag in arms:
        r = results[tag]
        nm = f" | NMSE {r['nmse_db']:.1f}dB" if "nmse_db" in r else ""
        d = (f"  (vs 1gNB: MAE {deltas[tag]['loc_mae_m']:+.1f} "
             f"p90 {deltas[tag]['loc_p90_m']:+.1f}m)" if tag in deltas else "")
        print(f"  {tag}: MAE {r['loc_mae_m']:.1f}m | p50 {r['loc_p50_m']:.1f}m | "
              f"p90 {r['loc_p90_m']:.1f}m{nm}{d}")
    print(f"  -> {out_path}  (p90 is the key metric)")


if __name__ == "__main__":
    main()
