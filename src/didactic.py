"""Shared didactic formatting for ONE fully worked UE (single source of truth).

Both didactic surfaces build their output from these string builders, so the
geometry / [2] delay-CSI / [3] array-response / [4] feed-processing sections are
formatted in exactly one place:
  * LIVE  : sionna_rt_gen._didactic_dump  (during ray tracing; adds [1] the
            frequency-domain CFR + true energy-kept-%, which need the un-persisted
            RT paths + full CFR).
  * OFFLINE: inspect_dataset.didactic_view (from stored shards; [1] unavailable).

Section [4] is NEW here: it applies the ACTUAL data_feed transforms
(angular_dft_upa + normalize_csi) to the stored channel and prints the unit-norm
check, the global-phase pin, and log_mag (the localization distance cue) — the
feed-side steps that were previously visualized nowhere.

`emit()` prints and, if a logfile is set, appends — so the live dump is recorded
to a file next to the dataset, alongside the offline inspection output.
"""
import numpy as np

C = 299_792_458.0
_LINE = "-" * 78
_BAR = "=" * 78
_LOGFILE = None


def set_logfile(path):
    """Set (and truncate) the file emit() appends to. None disables file logging."""
    global _LOGFILE
    _LOGFILE = path
    if path:
        open(path, "w", encoding="utf-8").close()


def emit(text, logfile=None):
    """Print text and, if a logfile is set (arg overrides module default), append it."""
    print(text, flush=True)
    lf = logfile if logfile is not None else _LOGFILE
    if lf:
        with open(lf, "a", encoding="utf-8") as f:
            f.write(text + "\n")


def format_geometry(title, ue, gnb, los_i, indoor_i, ue_label):
    """Top box + UE/gNB geometry + LOS/indoor flags."""
    ue = np.asarray(ue, np.float64); gnb = np.asarray(gnb, np.float64)
    dist = float(np.linalg.norm(gnb - ue))
    geo = dist / C
    return "\n".join([
        _BAR, title, _BAR,
        ue_label,
        f"UE position [X,Y,z]: {np.array2string(ue, precision=3)}  (m)",
        f"gNB position       : {np.array2string(gnb, precision=3)}  (m)",
        f"Euclid. distance   : {dist:8.2f} m     geometric delay = {geo * 1e9:7.2f} ns",
        f"LOS flag           : {bool(los_i)}     indoor flag = {bool(indoor_i)}",
    ])


def format_delay_section(Hd, intro, energy_note=None):
    """[2] the stored delay-domain channel matrix (peak, sample entries, per-tap energy).

    `intro` = the caller's first line(s) (shape/dtype + a one-line description).
    `energy_note` = optional trailing line (live: true energy-kept-%; offline: a caveat).
    """
    Hd = np.asarray(Hd)
    peak = float(np.abs(Hd).max())
    tap_e = np.sum(np.abs(Hd) ** 2, axis=0)
    tap_e_db = 10 * np.log10(tap_e / (tap_e.max() + 1e-30) + 1e-12)
    with np.printoptions(precision=3, suppress=False, linewidth=110):
        lines = [_LINE, intro,
                 f"    peak |H| = {peak:.3e}",
                 f"    H_delay[ant0, tap0:4]   = {np.array2string(Hd[0, :4])}",
                 f"    |H_delay[ant0, tap0:4]| = {np.array2string(np.abs(Hd[0, :4]))}",
                 f"    per-tap energy, first 12 (dB rel. peak): {np.array2string(tap_e_db[:12])}"]
        if energy_note:
            lines.append(energy_note)
    return "\n".join(lines)


def format_array_response(Hd, n_rows, n_cols):
    """[3] |H_delay[:, tap0]| reshaped over the physical UPA (the spatial signature) + total power."""
    Hd = np.asarray(Hd)
    g = np.abs(Hd[:, 0]).reshape(n_rows, n_cols)
    g_db = 20 * np.log10(g / (g.max() + 1e-30) + 1e-12)
    power = float(np.sum(np.abs(Hd) ** 2))
    return "\n".join([
        _LINE,
        f"[3] Array response at tap 0 over the {n_rows}x{n_cols} UPA "
        f"(|H_delay[:,0]| reshaped, dB rel. peak):",
        np.array2string(g_db, precision=1, floatmode="fixed"),
        "    cols = azimuth, rows = elevation  -> the 3D-beamforming spatial signature.",
        f"total channel power ||H_delay||_F^2 = {power:.3e} (linear) = "
        f"{10 * np.log10(power + 1e-30):.1f} dB  [absolute path gain]",
    ])


def format_feed_processed(Hd, n_rows, n_cols):
    """[4] NEW: run the actual data_feed transforms and show what the MODEL receives.

    angular_dft_upa (antenna -> angular/beamspace, unitary) then normalize_csi
    (unit Frobenius norm + global-phase pin + log_mag). Prints the unit-norm check,
    the pinned strongest bin (now real-positive), log_mag (the distance cue), and the
    angular-delay sparsity of the normalized image.
    """
    from data_feed import angular_dft_upa, normalize_csi     # lazy (pulls torch)
    Hd = np.asarray(Hd)
    Hang = angular_dft_upa(Hd[None], n_rows, n_cols)          # (1, n_ant, n_taps)
    Hn, log_mag = normalize_csi(Hang)
    Hn0 = Hn[0]
    fro_after = float(np.linalg.norm(Hn0))
    ref = Hn0.ravel()[int(np.argmax(np.abs(Hn0)))]           # pinned strongest bin
    e = np.sort((np.abs(Hn0) ** 2).ravel())[::-1]
    k90 = int(np.searchsorted(np.cumsum(e) / (e.sum() + 1e-30), 0.90) + 1)
    return "\n".join([
        _LINE,
        "[4] data_feed processing (angular DFT -> per-sample normalize + log_mag)"
        "  = what the model actually receives:",
        "    angular_dft_upa: antenna 8x8 -> angular (beamspace); unitary -> Frobenius norm preserved.",
        f"    normalize_csi -> unit Frobenius norm: ||Hn||_F = {fro_after:.4f}  (target 1.0000)",
        f"    global-phase pin: strongest angular-delay bin made real-positive -> "
        f"{ref.real:+.4f}{ref.imag:+.4f}j",
        f"    log_mag (loc distance cue = log10 ||H||_F BEFORE norm) = {float(log_mag[0]):.4f}",
        f"    angular-delay sparsity: {k90}/{Hn0.size} coeffs hold 90% of energy "
        f"({100 * k90 / Hn0.size:.1f}%) -> the compressible 2-channel image fed to the CNN.",
    ])
