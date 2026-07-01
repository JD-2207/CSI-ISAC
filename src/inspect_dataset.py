"""Offline didactic inspector for a GENERATED RT dataset (no Sionna / GPU needed).

The live `sionna_rt_gen._didactic_dump` prints a worked example DURING ray tracing,
using objects that aren't persisted (the RT `paths`, the full frequency-domain CFR).
This tool is its offline counterpart: it loads the stored shards (delay-domain H, xy,
los, indoor) + meta.json and prints the sections that ARE reconstructable from disk —
UE/gNB geometry, the delay-domain channel matrix [2], and the 8x8 UPA response [3] —
plus a dataset-level summary. Useful to sanity-check any dataset after generation.

It also renders a figure with the 2D-FFT view of the channel: the angular-delay
domain image (the sparse representation CsiNet+ compresses) plus the azimuth-
elevation beamspace at the peak tap (a true 2D FFT of the 8x8 UPA = direction of
departure). Saved next to the dataset as inspect_ue{i}_fft.png.

Usage:
  python inspect_dataset.py --data_dir data/rt_munich_64ant_200ue
  python inspect_dataset.py --data_dir data/rt_munich_64ant_200ue --ue random --seed 1
  python inspect_dataset.py --data_dir data/rt_munich_64ant_200ue --ue 7 --show
  python inspect_dataset.py --data_dir data/rt_munich_64ant_200ue --compare
"""
import os
import glob
import json
import argparse

import numpy as np

C = 299_792_458.0


def load_meta(data_dir):
    with open(os.path.join(data_dir, "meta.json")) as f:
        return json.load(f)


def load_shard(data_dir, shard_idx):
    shards = sorted(glob.glob(os.path.join(data_dir, "shard_*.npz")))
    if not shards:
        raise FileNotFoundError(f"no shard_*.npz in {data_dir}")
    d = np.load(shards[shard_idx])
    return d["H"], d["xy"], d["los"], d["indoor"], len(shards)


def dataset_summary(data_dir, meta):
    shards = sorted(glob.glob(os.path.join(data_dir, "shard_*.npz")))
    n, n_los, n_indoor = 0, 0, 0
    for s in shards:
        d = np.load(s)
        n += len(d["xy"]); n_los += int(d["los"].sum()); n_indoor += int(d["indoor"].sum())
    H0 = np.load(shards[0])["H"]
    print("=" * 78)
    print(f"DATASET SUMMARY  -  {data_dir}")
    print("=" * 78)
    print(f"scene={meta.get('scene')}  fc={meta.get('fc',0)/1e9:.2f} GHz  "
          f"bandwidth={meta.get('bandwidth',0)/1e6:.0f} MHz  n_sub={meta.get('n_sub')}  "
          f"n_taps={meta.get('n_taps')}")
    print(f"gNB pos={meta.get('gnb_pos')}  array={meta.get('n_tx_rows')}x{meta.get('n_tx_cols')}"
          f"={meta.get('n_tx')} ports")
    print(f"shards={len(shards)}  UEs={n}  LOS={n_los} ({100*n_los/max(1,n):.1f}%)  "
          f"indoor={n_indoor} ({100*n_indoor/max(1,n):.1f}%)")
    print(f"H per UE: shape={H0.shape[1:]} dtype={H0.dtype}  "
          f"xy extent x[{meta.get('xy_min',['?'])[0]}, {meta.get('xy_max',['?'])[0]}]")
    print("=" * 78 + "\n")


def didactic_view(meta, H, xy, los, indoor, i):
    """Print the stored-data-reconstructable sections of the worked example for UE i."""
    gnb = np.asarray(meta["gnb_pos"], dtype=np.float64)
    ue_h = float(meta.get("ue_height", 1.5))
    n_rows, n_cols = int(meta["n_tx_rows"]), int(meta["n_tx_cols"])
    n_taps = int(meta.get("n_taps", H.shape[-1]))

    ue = np.array([xy[i, 0], xy[i, 1], ue_h], dtype=np.float64)
    dist = float(np.linalg.norm(gnb - ue))
    geo_delay = dist / C
    Hd = H[i]                                   # (64, n_taps) stored delay-domain CSI
    power = float(np.sum(np.abs(Hd) ** 2))

    opts = np.get_printoptions()
    # suppress=False -> keep scientific notation: absolute channel gains are ~1e-6
    # (path loss retained), which suppress=True would round to a misleading 0.000.
    np.set_printoptions(precision=3, suppress=False, linewidth=110)
    line = "-" * 78
    print("=" * 78)
    print(f"DIDACTIC VIEW (offline, from stored shard)  -  UE index {i}")
    print("=" * 78)
    print(f"UE position [X,Y,z]: {ue}  (m)")
    print(f"gNB position       : {gnb}  (m)")
    print(f"Euclid. distance   : {dist:8.2f} m     geometric delay = {geo_delay*1e9:7.2f} ns")
    print(f"LOS flag           : {bool(los[i])}     indoor flag = {bool(indoor[i])}")
    print(line)
    print("[1] CFR H_freq (frequency domain): NOT stored - only produced live during")
    print("    ray tracing. Run with cfg.didactic=True to see it during generation.")
    print(line)
    peak = float(np.abs(Hd).max())
    print(f"[2] H_delay (stored angle/delay CSI)   shape={Hd.shape}  dtype={Hd.dtype}")
    print(f"    absolute gains (path loss retained, normalize_cfr={meta.get('normalize_cfr')}); "
          f"peak |H| = {peak:.3e}")
    print(f"    H_delay[ant0, tap0:4]   = {Hd[0, :4]}")
    print(f"    |H_delay[ant0, tap0:4]| = {np.abs(Hd[0, :4])}")
    tap_e = np.sum(np.abs(Hd) ** 2, axis=0)     # energy per tap (summed over antennas)
    tap_e_db = 10 * np.log10(tap_e / (tap_e.max() + 1e-30) + 1e-12)
    print(f"    per-tap energy, first 12 (dB rel. peak): {tap_e_db[:12]}")
    print(f"    (energy-kept-% needs the full {meta.get('n_sub')}-sub response, not stored)")
    print(line)
    print(f"[3] Array response at tap 0 over the {n_rows}x{n_cols} UPA "
          f"(|H_delay[:,0]| reshaped, dB rel. peak):")
    g = np.abs(Hd[:, 0]).reshape(n_rows, n_cols)
    g_db = 20 * np.log10(g / (g.max() + 1e-30) + 1e-12)
    print(np.array2string(g_db, precision=1, floatmode="fixed"))
    print(f"    cols = azimuth, rows = elevation  -> the 3D-beamforming spatial signature.")
    print(f"total channel power ||H_delay||_F^2 = {power:.3e} (linear) = "
          f"{10 * np.log10(power + 1e-30):.1f} dB  [absolute path gain]")
    print("=" * 78 + "\n")
    np.set_printoptions(**opts)


def find_ue(data_dir, kind, rng):
    """Find a UE matching kind ('los' | 'nlos' | 'any') across ALL shards.

    LOS UEs are rare in Munich (~1%) and scattered, so we scan every shard's
    `los` flag (cheap boolean array) rather than just the selected shard.
    Returns (shard_idx, local_idx) or None if no UE matches.
    """
    shards = sorted(glob.glob(os.path.join(data_dir, "shard_*.npz")))
    matches = []
    for si, s in enumerate(shards):
        los = np.load(s)["los"].astype(bool)
        if kind == "los":
            sel = np.where(los)[0]
        elif kind == "nlos":
            sel = np.where(~los)[0]
        else:
            sel = np.arange(len(los))
        matches.extend((si, int(li)) for li in sel)
    if not matches:
        return None
    return matches[int(rng.integers(len(matches)))]


def _draw_fft(ax0, ax1, meta, Hd, pos, tag, pad=64):
    """Draw the angular-delay image [A] into ax0 and the az-el beamspace [B] into
    ax1 for one UE's channel matrix Hd (n_ant, n_taps). Returns (im0, im1, stats).

    [A] is the sparse CSI-feedback image: the stored H is already delay-domain
    (data-gen did the subcarrier->delay IFFT), so we apply the *remaining* spatial
    DFT over the 64 UPA ports. [B] is a genuine 2D FFT of the 8x8 UPA block at the
    peak-energy tap -> the dominant direction of departure (DoD).
    """
    n_rows, n_cols = int(meta["n_tx_rows"]), int(meta["n_tx_cols"])
    n_ant, n_taps = Hd.shape

    Ad = np.fft.fftshift(np.fft.fft(Hd, axis=0), axes=0)        # (beam, delay)
    Ad_mag = np.abs(Ad)
    Ad_db = 20 * np.log10(Ad_mag / (Ad_mag.max() + 1e-30) + 1e-12)

    tap_e = np.sum(np.abs(Hd) ** 2, axis=0)
    t_peak = int(np.argmax(tap_e))
    block = Hd[:, t_peak].reshape(n_rows, n_cols)               # (elevation, azimuth)
    B = np.fft.fftshift(np.fft.fft2(block, s=(pad, pad)))       # zero-padded -> smooth
    B_mag = np.abs(B)
    B_db = 20 * np.log10(B_mag / (B_mag.max() + 1e-30) + 1e-12)

    # directional-cosine axes (assume lambda/2 spacing): u = sin(angle) in [-1, 1]
    er, ec = np.unravel_index(int(np.argmax(B_mag)), B_mag.shape)
    u = np.linspace(-1, 1, pad, endpoint=False)
    u_el, u_az = float(u[er]), float(u[ec])

    im0 = ax0.imshow(Ad_db, aspect="auto", origin="lower", cmap="viridis",
                     vmin=-40, vmax=0, extent=[0, n_taps, -0.5, 0.5])
    ax0.set_title(f"[A] {tag}  angular-delay  |DFT_ant(H)|")
    ax0.set_xlabel("delay tap")
    ax0.set_ylabel("angular freq (cycles/port)")

    im1 = ax1.imshow(B_db, origin="lower", cmap="inferno", vmin=-40, vmax=0,
                     extent=[-1, 1, -1, 1])
    ax1.plot(u_az, u_el, "c+", ms=12, mew=2)
    ax1.set_title(f"[B] {tag}  beamspace @ tap {t_peak}  "
                  f"(DoD u_az={u_az:+.2f}, u_el={u_el:+.2f})")
    ax1.set_xlabel("azimuth  u = sin(theta)")
    ax1.set_ylabel("elevation  u = sin(phi)")

    # angular-delay sparsity: how many coeffs hold 90% of the energy
    e = np.sort(Ad_mag.ravel() ** 2)[::-1]
    cum = np.cumsum(e) / (e.sum() + 1e-30)
    k90 = int(np.searchsorted(cum, 0.90) + 1)
    stats = dict(k90=k90, ntot=e.size, t_peak=t_peak, u_az=u_az, u_el=u_el)
    return im0, im1, stats


def _print_fft_stats(tag, st):
    print(f"[fig:{tag}] angular-delay sparsity: {st['k90']}/{st['ntot']} coeffs "
          f"hold 90% energy ({100 * st['k90'] / st['ntot']:.1f}%);  peak tap={st['t_peak']}")
    print(f"[fig:{tag}] dominant DoD: u_az={st['u_az']:+.3f}, u_el={st['u_el']:+.3f}  -> "
          f"az={np.degrees(np.arcsin(np.clip(st['u_az'], -1, 1))):+.1f} deg, "
          f"el={np.degrees(np.arcsin(np.clip(st['u_el'], -1, 1))):+.1f} deg")


def _new_fig(show, *a, **k):
    import matplotlib
    if not show:
        matplotlib.use("Agg")                  # headless: just write the PNG
    import matplotlib.pyplot as plt
    return plt, plt.subplots(*a, **k)


def fft_images(meta, H, xy, i, out_path, show=False):
    """Single-UE 2D-FFT figure (angular-delay + beamspace) for UE i."""
    plt, (fig, ax) = _new_fig(show, 1, 2, figsize=(12, 5))
    im0, im1, st = _draw_fft(ax[0], ax[1], meta, H[i], xy[i], f"UE {i}")
    fig.colorbar(im0, ax=ax[0], label="dB rel. peak")
    fig.colorbar(im1, ax=ax[1], label="dB rel. peak")
    fig.suptitle(f"UE {i}   pos=[{xy[i, 0]:.1f}, {xy[i, 1]:.1f}] m   "
                 f"(beamspace assumes lambda/2 UPA spacing)")
    fig.tight_layout()
    fig.savefig(out_path, dpi=130)
    print(f"[fig] angular-delay + beamspace -> {out_path}")
    _print_fft_stats(f"UE{i}", st)
    if show:
        plt.show()
    plt.close(fig)
    return out_path


def fft_compare(meta, rows, out_path, show=False):
    """Stacked 2D-FFT figure, one row per UE. rows = [(tag, Hd, pos), ...].

    Built for a LOS-vs-NLOS comparison: the LOS row shows the easy, near-single
    -coefficient case; the NLOS row shows the rich-multipath case that motivates
    learned compression + scene-specific localization.
    """
    n = len(rows)
    plt, (fig, ax) = _new_fig(show, n, 2, figsize=(12, 5 * n), squeeze=False)
    im0 = im1 = None
    for r, (tag, Hd, pos) in enumerate(rows):
        im0, im1, st = _draw_fft(ax[r, 0], ax[r, 1], meta, Hd, pos, tag)
        _print_fft_stats(tag, st)
    fig.colorbar(im0, ax=ax[:, 0].tolist(), label="dB rel. peak")
    fig.colorbar(im1, ax=ax[:, 1].tolist(), label="dB rel. peak")
    fig.suptitle("LOS vs NLOS  -  angular-delay sparsity [A] and beamspace DoD [B]"
                 "   (beamspace assumes lambda/2 UPA spacing)")
    fig.savefig(out_path, dpi=130)
    print(f"[fig] LOS/NLOS comparison -> {out_path}")
    if show:
        plt.show()
    plt.close(fig)
    return out_path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="data/rt_munich_64ant_200ue")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--ue", default="first",
                    help="'first' | 'random' | 'los' | 'nlos' | integer index")
    ap.add_argument("--compare", action="store_true",
                    help="dump one LOS + one NLOS UE side by side (1 figure, 2 rows)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no_fig", action="store_true", help="skip the 2D-FFT figure")
    ap.add_argument("--show", action="store_true", help="also open the figure window")
    ap.add_argument("--fig_dir", default=None, help="figure output dir (default: data_dir)")
    args = ap.parse_args()

    meta = load_meta(args.data_dir)
    dataset_summary(args.data_dir, meta)
    fig_dir = args.fig_dir or args.data_dir
    rng = np.random.default_rng(args.seed)

    if args.compare:
        rows = []
        for kind in ("los", "nlos"):
            m = find_ue(args.data_dir, kind, rng)
            if m is None:
                print(f"[compare] no {kind.upper()} UE in dataset - skipping\n")
                continue
            si, li = m
            H, xy, los, indoor, _ = load_shard(args.data_dir, si)
            print(f"(selected {kind.upper()} UE: shard {si}, index {li})")
            didactic_view(meta, H, xy, los, indoor, li)
            rows.append((kind.upper(), H[li], xy[li]))
        if rows and not args.no_fig:
            os.makedirs(fig_dir, exist_ok=True)
            fft_compare(meta, rows, os.path.join(fig_dir, "inspect_compare_los_nlos.png"),
                        show=args.show)
        return

    # single-UE mode
    if args.ue in ("los", "nlos"):
        m = find_ue(args.data_dir, args.ue, rng)
        if m is None:
            print(f"no {args.ue.upper()} UE found; falling back to shard {args.shard} UE 0")
            si, i = args.shard, 0
        else:
            si, i = m
    else:
        si = args.shard
        i = None

    H, xy, los, indoor, _ = load_shard(args.data_dir, si)
    if args.ue == "first":
        i = 0
    elif args.ue == "random":
        i = int(rng.integers(len(xy)))
    elif args.ue not in ("los", "nlos"):
        i = int(args.ue)
    i = max(0, min(i, len(xy) - 1))
    didactic_view(meta, H, xy, los, indoor, i)

    if not args.no_fig:
        os.makedirs(fig_dir, exist_ok=True)
        fft_images(meta, H, xy, i, os.path.join(fig_dir, f"inspect_ue{i}_fft.png"),
                   show=args.show)


if __name__ == "__main__":
    main()
