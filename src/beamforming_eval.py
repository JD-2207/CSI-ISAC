"""Beamforming-gain evaluation: does DL-reconstructed CSI improve gNB beamforming?

THE HEADLINE DELIVERABLE. Single-UE conjugate (MRT) beamforming from the gNB UPA.
For a downlink channel h (gNB -> UE) and a beamformer w = hhat*/||hhat|| built from
the *reconstructed* CSI hhat, the beamforming gain relative to the perfect-CSI
matched filter is the squared cosine similarity

        rho = |h^H hhat|^2 / (||h||^2 ||hhat||^2)  in [0, 1],

i.e. imperfect CSI scales the effective post-beamforming SNR by rho. This is the
standard CSI-feedback fidelity metric (CsiNet et al.) and the quantity that turns
"better reconstruction" into "higher beamforming rate":

        SE(gamma) = log2(1 + gamma * rho),   SE_perfect = log2(1 + gamma).

We compare, at a given feedback SNR:
  * Perfect CSI         (rho = 1, upper bound)
  * DL reconstruction   (hhat = net(noisy feedback))           <-- thesis method
  * Raw noisy feedback  (hhat = noisy observation, no denoise)  <-- baseline

[eType-II / CS feedback baselines plug in via METHODS in beamforming_baselines.py (#2).]

rho is scale- and global-phase-invariant, matching the Frobenius+phase normalization
of the stored CSI. All pipeline transforms (UPA angular DFT, freq->delay FFT) are
unitary, so the wideband rho is exact; per-subcarrier rho is recovered by inverting
them (true OFDM per-subcarrier beamforming).

Usage:
  python beamforming_eval.py --ckpt checkpoint/recon_best_100k.pt \
      --data_dir data/rt_munich_64ant_100000ue --feedback_snr 10
"""
import os
import json
import argparse

import numpy as np
import torch
from torch.utils.data import DataLoader

from data_feed import build_multitask_feeds
from multitask_ae import MultiTaskAE
from multitask_train import add_awgn


# ----------------------------------------------------------------- CSI helpers
def to_complex(t):
    """(B,2,Nc,Nt) real/imag tensor -> (B,Nc,Nt) complex numpy."""
    a = t.detach().cpu().numpy()
    return a[:, 0] + 1j * a[:, 1]


def cosine_sim(h, hhat, eps=1e-12):
    """Squared cosine similarity over the full vectorized CSI. h,hhat: (B,Nc,Nt) complex.

    Equals the perfect-CSI-normalized wideband beamforming gain (rho in [0,1]).
    Unitary domain => identical to the antenna-frequency value.
    """
    B = h.shape[0]
    hv = h.reshape(B, -1); gv = hhat.reshape(B, -1)
    num = np.abs(np.sum(np.conj(hv) * gv, axis=1)) ** 2
    den = (np.sum(np.abs(hv) ** 2, axis=1) * np.sum(np.abs(gv) ** 2, axis=1)) + eps
    return (num / den).astype(np.float64)


def to_antenna_freq(Hc, angular_dft, n_rows, n_cols):
    """Angular/antenna-delay (B,Nc,Nt) complex -> antenna-frequency (B,n_ant,Nf).

    Inverts the unitary UPA angular DFT (if it was applied) then FFTs delay->freq.
    """
    B, Nc, Nt = Hc.shape
    if angular_dft:
        assert Nc == n_rows * n_cols, f"{Nc} != {n_rows}x{n_cols}"
        Hg = Hc.reshape(B, n_rows, n_cols, Nt)
        Hg = np.fft.ifft2(Hg, axes=(1, 2), norm="ortho")
        Hc = Hg.reshape(B, Nc, Nt)
    # delay -> frequency along the tap axis (unitary)
    Hf = np.fft.fft(Hc, axis=2, norm="ortho")          # (B, n_ant, Nf=Nt)
    return Hf


def cosine_sim_persc(h_af, g_af, eps=1e-12):
    """Per-subcarrier rho averaged over subcarriers. *_af: (B,n_ant,Nf) antenna-freq.

    The physically correct OFDM metric: one MRT beamformer per subcarrier.
    """
    num = np.abs(np.sum(np.conj(h_af) * g_af, axis=1)) ** 2          # (B,Nf)
    den = (np.sum(np.abs(h_af) ** 2, axis=1) *
           np.sum(np.abs(g_af) ** 2, axis=1)) + eps                  # (B,Nf)
    rho_sc = num / den                                              # (B,Nf)
    return rho_sc.mean(axis=1).astype(np.float64)                   # (B,)


def se_curve(rho, gammas_db):
    """Mean spectral efficiency E[log2(1+gamma*rho)] (bits/s/Hz) per operating SNR."""
    rho = np.asarray(rho)
    out = []
    for g_db in gammas_db:
        g = 10 ** (g_db / 10.0)
        out.append(float(np.mean(np.log2(1.0 + g * rho))))
    return np.array(out)


# ------------------------------------------------------------------- model I/O
def load_model(ckpt_path, device, backbone="csinet", n_refine_nets=5):
    ck = torch.load(ckpt_path, map_location=device)
    cfg = ck.get("cfg", {})
    net = MultiTaskAE(
        encoded_dim=cfg.get("encoded_dim", 256),
        Nc=cfg.get("Nc", 64), Nt=cfg.get("Nt", 64),
        backbone=cfg.get("backbone", backbone), n_refine_nets=n_refine_nets,
        use_magnitude=cfg.get("use_magnitude", True),
        loc_source=cfg.get("loc_source", "bottleneck"),
        code_bits=cfg.get("code_bits", None),
        # loc-head arch flags must match the trained head or state_dict load fails
        loc_fourier_features=cfg.get("loc_fourier_features", 0),
        loc_fourier_scale=cfg.get("loc_fourier_scale", 10.0),
        loc_prob=cfg.get("loc_prob", False),
        loc_sigma_detached=cfg.get("loc_sigma_detached", False),
        self_aided=cfg.get("self_aided", False),
        self_aided_gate_scale=cfg.get("self_aided_gate_scale", 0.15),
    ).to(device)
    net.load_state_dict(ck["model"])
    net.eval()
    return net, cfg


@torch.no_grad()
def collect_rho(net, feed, device, feedback_snr, use_magnitude,
                angular_dft, n_rows, n_cols, batch_size=256):
    """Return dict of per-sample rho arrays for DL recon and raw-noisy baseline.

    Both wideband and per-subcarrier rho are returned. The encoder sees CSI at
    `feedback_snr` dB; the *clean* CSI is the beamforming ground truth.
    """
    loader = DataLoader(feed, batch_size=batch_size)
    acc = {k: [] for k in ("dl_wb", "dl_sc", "raw_wb", "raw_sc")}
    for batch in loader:
        ch = batch[0].to(device)
        mag = batch[2].to(device) if use_magnitude else None
        noisy = add_awgn(ch, feedback_snr)
        recon = net(noisy, mag)["csi"]

        h_true = to_complex(ch)
        h_dl = to_complex(recon)
        h_raw = to_complex(noisy)

        acc["dl_wb"].append(cosine_sim(h_true, h_dl))
        acc["raw_wb"].append(cosine_sim(h_true, h_raw))

        af_t = to_antenna_freq(h_true, angular_dft, n_rows, n_cols)
        af_dl = to_antenna_freq(h_dl, angular_dft, n_rows, n_cols)
        af_raw = to_antenna_freq(h_raw, angular_dft, n_rows, n_cols)
        acc["dl_sc"].append(cosine_sim_persc(af_t, af_dl))
        acc["raw_sc"].append(cosine_sim_persc(af_t, af_raw))
    return {k: np.concatenate(v) for k, v in acc.items()}


# ------------------------------------------------------------------- reporting
def _read_meta_dims(data_dir):
    with open(os.path.join(data_dir, "meta.json")) as f:
        m = json.load(f)
    return int(m["n_tx_rows"]), int(m["n_tx_cols"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True, help="recon/joint MultiTaskAE checkpoint")
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--backbone", default="csinet")
    ap.add_argument("--feedback_snr", type=float, default=10.0,
                    help="SNR (dB) of the CSI feedback observation fed to the encoder")
    ap.add_argument("--snr_sweep", default="0,5,10,15,20",
                    help="feedback SNRs (dB) to sweep rho over")
    ap.add_argument("--se_gammas", default="-10,-5,0,5,10,15,20,25,30",
                    help="operating post-beamforming SNRs (dB) for the SE curve")
    ap.add_argument("--out_dir", default="results/beamforming")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.out_dir, exist_ok=True)

    net, cfg = load_model(args.ckpt, device, backbone=args.backbone)
    angular_dft = cfg.get("angular_dft", True)
    use_magnitude = cfg.get("use_magnitude", True)
    n_rows, n_cols = _read_meta_dims(args.data_dir)

    _, _, te = build_multitask_feeds(
        args.data_dir, angular_dft=angular_dft,
        use_magnitude=use_magnitude, seed=args.seed)
    print(f"device={device} backbone={args.backbone} eta=1/"
          f"{2*cfg.get('Nc',64)*cfg.get('Nt',64)//cfg.get('encoded_dim',256)} "
          f"| test UEs={len(te)} | angular_dft={angular_dft}")

    # --- primary: rho + SE at the reference feedback SNR --------------------
    r = collect_rho(net, te, device, args.feedback_snr, use_magnitude,
                    angular_dft, n_rows, n_cols)
    gammas = [float(x) for x in args.se_gammas.split(",")]
    methods = {
        "Perfect CSI": np.ones_like(r["dl_wb"]),
        "DL reconstruction": r["dl_sc"],
        "Raw noisy (no DL)": r["raw_sc"],
    }
    ref_g = args.feedback_snr
    print(f"\n=== Beamforming gain @ feedback SNR {args.feedback_snr:.0f} dB "
          f"(per-subcarrier MRT) ===")
    print(f"{'method':<22}{'mean rho':>10}{'rho (dB)':>10}{'p10 rho':>9}"
          f"{f'SE@{ref_g:.0f}dB':>11}")
    table = {}
    for name, rho in methods.items():
        se_ref = se_curve(rho, [ref_g])[0]
        row = dict(mean_rho=float(rho.mean()),
                   rho_db=float(10 * np.log10(rho.mean())),
                   p10_rho=float(np.percentile(rho, 10)),
                   se_ref=se_ref)
        table[name] = row
        print(f"{name:<22}{row['mean_rho']:>10.4f}{row['rho_db']:>10.2f}"
              f"{row['p10_rho']:>9.4f}{se_ref:>11.3f}")

    # DL value-add vs raw baseline, as % of the perfect-CSI rate retained
    se_perf = table["Perfect CSI"]["se_ref"]
    se_dl = table["DL reconstruction"]["se_ref"]
    se_raw = table["Raw noisy (no DL)"]["se_ref"]
    print(f"\nSE retained vs perfect:  DL {100*se_dl/se_perf:.1f}%  |  "
          f"raw {100*se_raw/se_perf:.1f}%   "
          f"(DL recovers +{se_dl-se_raw:.3f} bits/s/Hz over raw feedback)")

    # --- SE vs operating SNR curve ------------------------------------------
    se_curves = {name: se_curve(rho, gammas).tolist() for name, rho in methods.items()}

    # --- rho vs feedback SNR sweep (denoising benefit) ----------------------
    sweep_snr = [float(x) for x in args.snr_sweep.split(",")]
    sweep = {"snr_db": sweep_snr, "dl": [], "raw": []}
    print(f"\n=== rho vs feedback SNR (per-subcarrier) ===")
    print(f"{'SNR dB':>7}{'DL rho':>9}{'raw rho':>9}{'DL gain dB':>12}")
    for s in sweep_snr:
        rr = collect_rho(net, te, device, s, use_magnitude,
                         angular_dft, n_rows, n_cols)
        dl_m, raw_m = float(rr["dl_sc"].mean()), float(rr["raw_sc"].mean())
        sweep["dl"].append(dl_m); sweep["raw"].append(raw_m)
        print(f"{s:>7.0f}{dl_m:>9.4f}{raw_m:>9.4f}"
              f"{10*np.log10(dl_m/raw_m):>12.2f}")

    # --- persist numbers + figures ------------------------------------------
    out = dict(ckpt=args.ckpt, data_dir=args.data_dir, feedback_snr=args.feedback_snr,
               eta_denom=2*cfg.get('Nc',64)*cfg.get('Nt',64)//cfg.get('encoded_dim',256),
               n_test=len(te), table=table, se_gammas=gammas, se_curves=se_curves,
               sweep=sweep)
    with open(os.path.join(args.out_dir, "beamforming_results.json"), "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nsaved -> {os.path.join(args.out_dir, 'beamforming_results.json')}")

    _make_figures(args.out_dir, methods, gammas, se_curves, sweep, r,
                  args.feedback_snr)


def _make_figures(out_dir, methods, gammas, se_curves, sweep, rho_ref, fb_snr):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as e:
        print(f"(matplotlib unavailable, skipping figures: {e})")
        return

    # Fig 1: SE vs operating SNR
    plt.figure(figsize=(6, 4.2))
    styles = {"Perfect CSI": "k--", "DL reconstruction": "C0-o",
              "Raw noisy (no DL)": "C3-s"}
    for name in methods:
        plt.plot(gammas, se_curves[name], styles.get(name, "-"),
                 label=name, markersize=4)
    plt.xlabel("operating SNR $\\gamma$ (dB)")
    plt.ylabel("spectral efficiency (bits/s/Hz)")
    plt.title(f"MRT beamforming SE (feedback SNR {fb_snr:.0f} dB)")
    plt.legend(); plt.grid(True, alpha=0.3); plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "se_vs_snr.png"), dpi=150); plt.close()

    # Fig 2: CDF of per-subcarrier rho (DL vs raw)
    plt.figure(figsize=(6, 4.2))
    for key, name, c in [("dl_sc", "DL reconstruction", "C0"),
                         ("raw_sc", "Raw noisy (no DL)", "C3")]:
        x = np.sort(rho_ref[key]); y = np.linspace(0, 1, len(x))
        plt.plot(x, y, c, label=name)
    plt.xlabel("beamforming gain $\\rho$"); plt.ylabel("CDF")
    plt.title(f"Per-subcarrier beamforming gain (feedback SNR {fb_snr:.0f} dB)")
    plt.legend(); plt.grid(True, alpha=0.3); plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "rho_cdf.png"), dpi=150); plt.close()

    # Fig 3: rho vs feedback SNR
    plt.figure(figsize=(6, 4.2))
    plt.plot(sweep["snr_db"], sweep["dl"], "C0-o", label="DL reconstruction")
    plt.plot(sweep["snr_db"], sweep["raw"], "C3-s", label="Raw noisy (no DL)")
    plt.xlabel("feedback SNR (dB)"); plt.ylabel("mean beamforming gain $\\rho$")
    plt.title("Denoising benefit vs feedback SNR")
    plt.legend(); plt.grid(True, alpha=0.3); plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "rho_vs_feedback_snr.png"), dpi=150); plt.close()
    print(f"figures -> {out_dir}/se_vs_snr.png, rho_cdf.png, rho_vs_feedback_snr.png")


if __name__ == "__main__":
    main()
