0. The contract between the two files (read this first)

data_feed.py imports nothing from the project — only numpy, torch, os, glob, json. So its only coupling to the rest of the codebase is a file format, not a function call. That format is:

- shard_*.npz files, each holding arrays H, xy, los, indoor (and optionally toa).
- one meta.json sidecar holding scalars the feed needs: n_tx_rows, n_tx_cols, xy_min, xy_max, n_taps, etc.

sionna_rt_gen.py + rt_localization_data_gen.py write exactly that; data_feed.py reads exactly that. Everything below is just elaboration of this handshake. Keep this shape in your head:

H : complex64  (M, n_ant=64, n_taps=64)      delay-domain CSI, one gNB
xy: float32    (M, 2)                        UE [X,Y] meters (ground truth = the loc label)
los/indoor: bool (M,)                        per-UE flags
meta.json: dict                              array geometry + scene bounds
(Multi-gNB datasets carry a gNB axis: H is (M, G, 64, 64), los is (M, G).)

---
PART A — Upstream producer (sionna_rt_gen.py + runner)

You won't touch this for model work, so I'll keep it compact, but you need to know what produced your inputs and what physical choices are baked in, because some of those choices (path-loss kept, delay truncation) are the entire reason localization is even possible.

A1. The runner — rt_localization_data_gen.py (the entry point)

This is a #%% cell-style script, not a function library. Execution top-to-bottom:

1. Build cfg = RTSceneConfig(...) (lines 38–64). This is the single source of truth for the dataset: Munich scene, 3.5 GHz, 100 MHz / 1024 subcarriers, 64 delay taps kept, 8×8 UPA (= 64 ports), 1 UE antenna, sector boresight gnb_azimuth_deg=235°, 120° wedge, radius 30–300 m, scattering on, normalize_cfr=False, n_ue_total=100000.
  - The two settings that matter most for your thesis: normalize_cfr=False (keeps absolute path loss → the distance cue localization lives on) and n_taps=64 (delay truncation → compact sparse CSI).
2. out_dir (line 66) — names the folder data/rt_munich_64ant_100000ue. This naming convention is how you tell datasets apart on disk.
3. Optional scene preview (72–82) — renders PNGs of the scene/gNB/candidate UEs so you can eyeball the deployment before a multi-hour run. Pure diagnostics.
4. The generation loop (90–108): for shard_idx, (H, xy, los, indoor) in enumerate(generate_dataset(cfg)) — pulls one batch ("shard") at a time from the generator and immediately np.savez_compressed(... shard_{idx:03d}.npz, H=, xy=, los=, indoor=). It accumulates n_kept, n_los, n_indoor, and every xy into xy_all, printing a progress bar + writing progress.json (so you can check ETA from another process — the "guard vs silent death" the memory mentions).
5. meta.json (118–130): rebuilds the scene cheaply just to read bounds, calls meta_dict(cfg, scene), then overwrites xy_min/xy_max with the actual kept-UE extent (xy_all.min/max). This is critical: the feed later min-max-normalizes positions against these exact numbers, so the meta must reflect the real data, not the sampling config.

Why sharding? 100k UEs × 64 × 64 complex64 is large and the run is long; writing per-batch shards means a crash loses only the last batch, and the feed can stream-concatenate them.

A2. The engine — sionna_rt_gen.py

RTSceneConfig (dataclass, lines 33–122) — every knob

A frozen-style config object. Field groups (I'll gloss the obvious ones): OFDM (fc, bandwidth, n_sub=1024, n_taps=64, cfr_chunk); arrays (n_tx_rows/cols=8, n_rx=1, rx_polarization="V" → rank-1; "cross" → dual-pol rank-2 for Tier-4); gNB placement (gnb_pos, gnb_azimuth_deg, gnb_downtilt_deg, sector_span_deg, sector_r_min/max); multi-gNB (gnbs list — when set, overrides the single gNB); UE sampling (sampling="wedge"|"corridor"); scattering (enable_scattering, scattering_coefficient=0.5); solver (max_depth=10, synthetic_array, reflection/refraction flags); dataset (n_ue_total, batch_size, normalize_cfr=False, los_tol_ns=2.0, save_toa, seed).
- Useful derived @property: n_tx (=64), subcarrier_spacing (= bandwidth/n_sub), gnb_specs (normalizes single-vs-multi gNB into one list), n_gnb.

Scene-preset factory functions (124–303) — fewer tokens, just know they exist

canyon_with_cars_config, munich_2gnb_config, munich_3gnb_config, munich_3gnb_tri_config (non-collinear triangle — fixes the collinear-GDOP trap that made classical TDOA look unfairly bad), munich_dualpol_config (rank-2 Tier-4). Each returns a tweaked RTSceneConfig. The triangle and dual-pol presets are the ones tied to specific thesis experiments (multi-gNB positioning, rank-2).

build_scene(cfg) (331–361) — scene + array setup

Loads the named Sionna scene, sets carrier frequency, enables scattering (_set_scattering writes a non-zero scattering_coefficient onto every material — Sionna defaults it to 0, which would make the diffuse flag inert), creates the tx array (8×8 UPA, pattern="tr38901", pol V → 64 ports) and rx array (UE: 1 element, iso pattern), adds one Transmitter per gNB spec and aims each with look_at. Returns (scene, solver, freqs) where freqs is the contiguous 1024-subcarrier grid.

Position sampling + labels

- sample_positions (372–402): draws n UE [X,Y]. Wedge mode = azimuth uniform in boresight ± span/2, radius area-uniform (sqrt(uniform(r_min², r_max²)) — so density is uniform per m², not per radius). Corridor mode = rectangle. Clipped to scene bounds.
- indoor_flags (405–414): shoots a vertical ray up from each UE; True if it hits geometry within zmax. Geometric indoor label.
- _los_flags (417–438): per (UE,gNB), True iff the first-path delay ≈ geometric distance/c within los_tol_ns. Returns (n_ue,) for single gNB, (n_ue, n_gnb) for multi.
- _first_path_toa (441–459): earliest path delay per (UE,gNB), in seconds, keeping the NLOS positive bias on purpose — that bias is exactly what makes classical ToA/RTT degrade, which a baseline must demonstrate. Only emitted when save_toa=True.

The CSI computation — the heart of the generator

- _cfr_chunked (462–475): evaluates paths.cfr() over the subcarrier grid in chunks and concatenates. WHY: diffuse scattering produces huge path counts; doing all 1024 subcarriers at once overflows Dr.Jit's 2³² tensor-element limit. Chunking the frequency axis bounds the per-call tensor.
- cfr_to_delay (478–485): IFFT the wideband CFR over subcarriers → delay domain, keep first n_taps. Because normalize_delays=True, the first path sits at tap 0, so energy front-loads into the leading taps → truncation to 64 keeps ~93% energy and gives the sparse "angle-delay" representation CsiNet-style models want.
- _didactic_dump (488–577): when cfg.didactic=True, prints ONE fully worked UE (geometry → paths → CFR → delay IFFT → 8×8 array response, with energy-kept %). Teaching/debug only; guarded to run once. Worth running once yourself to see the pipeline on a single UE.

generate_batch (580–640) — one batch, ray-trace → stored CSI

WHAT/HOW: computes indoor; adds one Receiver per UE; calls the solver (max_depth, reflection/refraction/scattering flags); _cfr_chunked → h_freq → cfr_to_delay → h. Then squeezes structural singleton axes (the trickiest lines, 605–617): the raw h is 6-D (B, n_rx_ant, n_gnb, 64, n_time=1, n_sub); it drops the time axis, and — if n_rx_ant==1 (single-pol) and n_gnb==1 — drops those too, yielding the legacy (B, 64, n_taps). This branchy squeeze is why single-pol single-gNB datasets are byte-identical to the old code while dual-pol/multi-gNB keep extra axes. Computes los, optional toa, removes receivers, then drops zero-power UEs (keep = power > 0 — deeply blocked UEs with no path to any gNB). Returns (H, xy, los, indoor[, toa]) with M ≤ B rows.

generate_dataset (643–680) — the generator the runner loops over

Builds the scene once, then loops: sample batch_size UEs → generate_batch → optional nlos_only filter → accumulate → yield the shard. Oversamples (because blocked UEs are dropped) up to max_attempts_factor * n_ue_total attempts, warning if it can't reach the target. This yield is what the runner's for loop consumes.

meta_dict (683–728) — the sidecar schema

Returns the JSON-serializable dict of all geometry/radio params. The runner adds n_kept/n_los/n_indoor and the real xy_min/xy_max. This dict is the second half of the contract — data_feed reads n_tx_rows, n_tx_cols, xy_min, xy_max from it.

---
PART B — data_feed.py (the consumer — your actual focus)

The file has two eras stacked in one module:
- lines 1–89: the inherited create_samples + DataFeed (the original StochasticRTcomparison baseline path). Largely legacy.
- lines 92–569: the thesis multi-task path (load_rt_shards, the transforms, build_multitask_feeds, the multi-gNB variant). This is what you use.

B0. Legacy path (lines 14–89) — fewer tokens; know it's not your path

- create_samples (14–50): selects indices/subset from a raw array, np.squeeze, then normalizes: per-sample Frobenius norm + a phase reference using the [0,0] element. That [0,0] phase reference is exactly the thing the thesis path deliberately replaced (see normalize_csi below) because in NLOS the [0,0] tap is often ~0 → unstable.
- DataFeed(Dataset) (53–89): wraps create_samples; __getitem__ does view_as_real → permute to (2, Nc, Nt) for CsiNet+. The thesis MultiTaskDataFeed mirrors this tensor layout but adds the xy/mag/flags outputs. Treat this class as a historical reference for the tensor convention.

B1. load_rt_shards(data_dir) (103–127) — disk → RAM

WHAT: globs shard_*.npz (sorted), loads each, concatenates H, xy, los, indoor across shards, parses meta.json. Casts to complex64/float32/bool. Returns (H, xy, los, indoor, meta).
WHY sorted+concatenate: undoes the sharding from the generator transparently — the rest of the feed sees one big array. This is the inverse of the runner's save loop.

B2. The three pure transforms (the conceptual core)

These three functions are the representation decisions your entire thesis "Methods" chapter rests on. Understand these deeply.

angular_dft_upa(H, n_rows, n_cols) (130–141)

WHAT: unitary 2-D DFT over the antenna grid → angular (azimuth×elevation) domain. HOW: reshape the 64 antennas back into the physical 8×8 grid, np.fft.fft2(..., norm="ortho") over the two spatial axes, reshape back to (…, 64, n_taps). Delay axis untouched. WHY: a UPA's spatial response is a sum of a few plane waves → in the angular domain the energy collapses to a few bins (sparsity), giving the CNN a cleaner "angle-delay map" fingerprint. norm="ortho" (unitary) matters: it preserves Frobenius norm, so the later magnitude bookkeeping (and the multi-gNB reach mask computed on raw norm) stays valid.

normalize_csi(H, eps) (144–166) — the loc-critical one

WHAT: per-sample Frobenius normalization + global-phase removal, returning (H_norm, log_mag).
HOW:
1. fro = ||H||_F per sample; Hn = H / fro → unit-norm.
2. Find the strongest element (argmax |flat|), take its phase ref_phase, divide it out → removes the arbitrary common phase. WHY strongest-element and not [0,0]: robust in NLOS where the [0,0] tap is ~0 (the legacy create_samples bug). This is the explicit fix flagged in the docstring.
3. log_mag = log10(fro) — the magnitude you just normalized away, saved as side-info. WHY: per-sample normalization is great for CSI reconstruction (scale-invariant) but it destroys the path-loss/distance cue localization needs. So you keep it as a scalar feature (mag) fed to the loc head. This single line is why "free ISAC from one codeword" works at all — the distance information survives normalization as log_mag.

Precoding-target reps (169–214) — Option-1b, secondary

- precoding_matrix_repr (169–192): converts the explicit channel into the rank-1 per-subcarrier precoding matrix (TR 38.843 Option 1b target). FFT delay→subcarrier, unit-normalize the antenna vector per subcarrier (discards frequency-selective magnitude, a nuisance the precoder ignores), IFFT back to delay. The docstring's honest caveat: at n_rx=1 the precoder direction ≈ the channel direction, so V and H carry near-identical info — the explicit-vs-precoding gap is a rank>1 effect. This is why exp_csi_repr only moved cell-edge SE ~20 pp, not the mean.
- precoding_layers_repr (195–214): the rank-R generalization via per-subcarrier SVD (top-R right singular vectors). For dual-pol Tier-4. Returns (…, R, n_ant, n_taps).
- denorm_xy (217–221): inverse of the position min-max — maps normalized predictions back to meters for reporting MAE. Used everywhere loc error is reported.

B3. MultiTaskDataFeed(Dataset) (224–261) — the per-split view

Design principle (stated in the docstring): all heavy preprocessing is done once by build_multitask_feeds; this class is a thin index-into-shared-arrays view. So train/val/test are three instances sharing the same processed arrays, differing only in indices.
- __init__ stores processed channel (complex), normalized xy, standardized mag, flags, plus the inverse-transform constants (xy_min/max, pos_norm, mag_mean/std) for reporting.
- __getitem__(i) (251–261): map i → j = indices[i]; view_as_real(channel[j]).permute(2,0,1) → (2, Na, Nt) real/imag-as-channels tensor (the CsiNet+ input convention); append xy (2,); optionally mag (1,) and flags (2,). Returns a tuple whose length depends on the flags — the model/training code must unpack in this exact order, which is the coupling point to multitask_train.py.

B4. build_multitask_feeds(...) (264–341) — the orchestrator you'll call

This is the function nearly every exp_*.py calls. Its docstring states the preprocessing order explicitly; here it is with the why:

1. load_rt_shards → H, xy, los, indoor, meta.
2. Optional delay truncation H[..., :n_taps] (294).
3. Drop degenerate UEs min_norm_frac (294–302): drop UEs whose raw Frobenius norm < min_norm_frac × median. WHY: fully-blocked/no-path UEs have ~0 channel → normalized CSI is meaningless, NMSE divides by ~0 → divergence, and they can't be localized. This is the "recon NMSE zero-norm bug" fix from memory. Set 0 to disable.
4. Optional precoding rep (309–312): if csi_repr="precoding", stash orig_fro first (because the precoding rep is per-subcarrier unit-norm → its Frobenius is ~constant → useless for log_mag), then convert.
5. Angular DFT (313–314) using meta["n_tx_rows"/"n_tx_cols"].
6. normalize_csi → Hn, log_mag (315). If precoding mode, override log_mag from orig_fro (316–317) so the loc head still gets the real path-loss cue.
7. Position normalization (319–323): min-max xy to meta scene bounds, then scale into pos_norm range (default [0,1]).
8. Split (325–328): geographic → _split_indices_geo, else random _split_indices.
9. Standardize log_mag on the TRAIN split only (330–333): mag_mean/std from tr indices, applied to all — no leakage (test stats never touch training normalization). Small but it's exactly the rigor that makes the numbers defensible.
10. Pack everything into a shared common dict and return three MultiTaskDataFeeds differing only by indices.

B5. The split functions (344–391) — the rigor pivot

- _split_indices (344–350): plain reproducible random permutation split. The leaky one for dense grids.
- _min_dist_to (353–360): chunked nearest-neighbor distance (no scipy), used as the guard band.
- _split_indices_geo (363–391) — the honest split, the methodological heart of the loc story. Floors xy / block_m into grid cells, assigns whole cells to train/val/test by a per-cell random score, so a test UE never shares a cell with a train UE. Then margin_m drops test UEs within margin of any train UE to kill cross-cell boundary leakage. WHY it matters: with ~1 m UE spacing, a random split puts ~8 training neighbors within 1–2 m of every test UE → the model interpolates and you get an optimistic ~5 m that doesn't generalize. The geo-split (~16–20 m p50) is the number you put in the thesis. This function is the code behind your "use geo-split for all loc headline numbers" rule.

B6. Multi-gNB path (394–569) — the cooperative-localization extension

Parallel to the single-gNB path, for the multi-gNB positive lever.
- MultiAnchorDataFeed (404–449): like MultiTaskDataFeed but channel is (G,2,Na,Nt), mag is (G,), plus a reach mask (G,) marking which gNBs the UE actually sees. __getitem__ permutes to (G,2,Na,Nt) and always returns the mask.
- build_multignb_feeds (452–569): the multi-anchor orchestrator. Key extra ideas vs the single path:
  - n_gnb_use selects 1 (control) vs 2/3 (cooperative) anchors; G = n_gnb_use.
  - keep_population (478, 504–514): "primary" keeps UEs reaching gNB0 so the 1-vs-2-vs-3 A/B compares the same UEs/split (only gNB1/2's observation varies) — the controlled comparison. "any" is for coverage studies only.
  - Reach mask from raw Frobenius (497–502): per anchor, fro ≥ min_norm_frac × median(reached). Computed on raw energy before the unitary DFT.
  - Per-anchor processing loop (520–536): DFT + normalize_csi + log_mag per gNB, then force unreached anchors to finite 0 (their raw channel is ~0 → normalize_csi's phase ref is 0/0 = NaN; the model later does z * mask, and NaN*0 = NaN, so they must be zeroed explicitly). This NaN-safety detail is easy to miss and would silently poison training.
  - Per-anchor log_mag standardization on train-reached UEs only (550–561), unreached → neutral 0.

B7. __main__ (572–583) — smoke test only

Random complex data through the legacy DataFeed + DataLoader, prints "done". Just proves the legacy path imports/runs.

---
The one-screen mental model

RTSceneConfig ─ build_scene ─ sample_positions ─┐
                                                 ├─ generate_batch (raytrace→CFR→IFFT→trunc 64 taps, keep path loss)
generate_dataset ── yields shards ──────────────┘
        │  rt_localization_data_gen.py writes:  shard_*.npz {H,xy,los,indoor} + meta.json {geometry, xy_min/max}
        ▼
load_rt_shards ─ [drop zero-norm] ─ angular_dft_upa ─ normalize_csi→(Hn, log_mag) ─ pos min-max ─ split(geo|random) ─ standardize mag (train-only)
        │  build_multitask_feeds
        ▼
(train,val,test) MultiTaskDataFeed.__getitem__ → ( (2,Na,Nt)CSI , xy(2,) , mag(1,) [, flags] )  →  DataLoader → MultiTaskAE

The three decisions to carry into the writeup: (1) normalize_cfr=False + log_mag side-info = localization is possible despite per-sample normalization; (2) angular DFT + 64-tap truncation = the sparse angle-delay representation; (3) geographic split = the honest evaluation that turns a leaky 5 m into a defensible ~16–20 m.