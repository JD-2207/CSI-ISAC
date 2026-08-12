# Multi-Task CSI Feedback + UE Localization (ISAC) — Architecture & Data-Pipeline Proposal

## Context

**Thesis goal.** Build a multi-task deep model for a 5G **FDD massive MU‑MIMO** system in an **urban NLOS** scene that, from a single compressed CSI feedback codeword, simultaneously (a) lets the gNB reconstruct denoised downlink CSI for 3D beamforming, and (b) predicts each UE's geographic position `[X, Y]` (ISAC). Many UEs must coexist in the scene.

**Why this plan / what prompted it.** The cloned baseline `StochasticRTcomparison` already has a clean CSI‑compression training stack, but it does **not** fit the thesis as‑is. Concretely, exploration of the repo found three gaps:

1. **No Sionna RT.** "Ray tracing" in the repo means **DeepMIMO** precomputed scenarios (`data_gen.py` → `dm.load(...)`). The Sionna code (`sionna_ch_gen.py::SionnaChannelGenerator`) only wraps **stochastic 3GPP** models (UMa/UMi/CDL/TDL). There is no `sionna.rt` scene loading anywhere. Objective 2 explicitly requires Sionna RT so that multipath fingerprints are deterministically tied to ground‑truth `[X, Y]`.
2. **Positions are discarded.** `rx_pos` is and read during generation but never persisted; the saved artifact is `{model_name: channel_tensor}` only (`thtt_data_gen.py`). Localization needs CSI paired with `[X, Y]`.
3. **Models are single‑task.** `CsinetPlus` and `TransformerAE` both return `(codeword, reconstruction)` — there is no localization head and the trainer (`csinet_train_test.py::train_model`) optimizes a single MSE/NMSE objective.

**Locked decisions (from user + literature search).**
- **Sionna 2.0.1 RT** (newer API: `PathSolver`, `paths.cfr()`). This is an *upgrade* from the pinned `0.19.1`; see env note in §0.
- **gNB array: 64‑element 8×8 UPA** (azimuth+elevation → true 3D beamforming, adds an elevation cue that helps localization).
- **Backbone & loss balancing:** grounded in literature (§Literature). Recommendation: **Transformer/attention autoencoder backbone** with a **codeword‑direct localization head**, balanced primarily by **homoscedastic uncertainty weighting**. A CNN (`CsinetPlus`) path is kept as a fast baseline.

**Outcome.** A reproducible Sionna‑RT dataset of (CSI, `[X,Y]`) pairs for an arbitrary scene, a multi‑task autoencoder (UE encoder → bottleneck → gNB dual‑head decoder), and a training recipe that prevents either task from dominating — with NMSE(dB) and localization error (m) reported jointly, and **benchmarked against the 3GPP Rel‑16 Type‑II codebook (industry standard) and/or classical compressive‑sensing methods** (§4).

---

## Literature grounding (why these choices)

- **Codeword‑direct localization is validated prior art.** *Learning‑based Integrated CSI Feedback and Localization in Massive MIMO* uses the **feedback codeword directly** for localization (no reconstruction needed) and jointly trains to minimize feedback + localization error on **ray‑tracing datasets**, reporting the two tasks **mutually benefit**. This is exactly the Head‑B‑from‑bottleneck design requested.
- **Transformer/attention AEs are SOTA for CSI feedback, especially outdoors.** *SwinCFNet* (Swin‑Transformer AE) captures long‑range dependence and "significantly outperforms… especially for the outdoor scenario"; *AiANet* (attention‑infused AE) reports large NMSE gains via global+local attention. Long‑range attention over the angle‑delay map is also what makes the bottleneck a good **position fingerprint**. → Use a Transformer AE as the primary backbone; CNN as baseline.
- **Loss balancing.** Homoscedastic **Uncertainty Weighting** (Kendall et al.) learns per‑task weights with negligible overhead and is the standard principled default; **GradNorm**/**PCGrad** address gradient‑magnitude conflict / conflicting gradient directions; **DWA** is a cheap dynamic alternative. → Uncertainty weighting primary; fixed‑λ sweep as interpretable baseline; PCGrad/GradNorm as fallback if tasks conflict.

- **Baselines for a credible thesis comparison.** The pioneering DL‑CSI paper *CsiNet* (Wen et al., 2017) benchmarks against classical **compressive sensing** (LASSO, TVAL3, BM3D‑AMP) and shows DL beats them while CS is slow/iterative and sparsity‑dependent. The **3GPP Rel‑16 enhanced Type‑II codebook** compresses CSI **jointly in spatial + delay domains** and is the realistic *industry* reference for FDD feedback. Both are included in §4.

Sources are listed at the end.

---

## §0 — Environment note (Sionna 2.0.1 upgrade)

Sionna 2.0 splits into `sionna.rt`, `sionna.phy`, `sionna.sys`. **RT is decoupled from TensorFlow** (Mitsuba/Dr.Jit backend) and `paths.cfr()/cir()` accept `out_type="numpy"|"torch"|...`, so RT data generation can emit NumPy/Torch directly.

---

## §1 — Data Generation (Sionna RT → paired (CSI, [X,Y]))

### 1.1 New module `src/sionna_rt_gen.py` (replaces the stochastic path for the thesis)

Mirror the structure/role of `sionna_ch_gen.py` but use the RT API. Core skeleton (Sionna 2.0.1):

```python
import numpy as np, sionna
from sionna.rt import (load_scene, PlanarArray, Transmitter, Receiver,
                       PathSolver, subcarrier_frequencies)

scene = load_scene(sionna.rt.scene.munich, merge_shapes=True)
scene.frequency = 3.5e9  # FDD DL carrier (matches repo fc)

# gNB = transmitter (downlink). 8x8 UPA, single-pol V -> exactly 64 ports.
scene.tx_array = PlanarArray(num_rows=8, num_cols=8,
                             vertical_spacing=0.5, horizontal_spacing=0.5,
                             pattern="tr38901", polarization="V")
# UE = receiver, single omni antenna (n_rx = 1, matches repo).
scene.rx_array = PlanarArray(num_rows=1, num_cols=1,
                             vertical_spacing=0.5, horizontal_spacing=0.5,
                             pattern="iso", polarization="V")

gnb = Transmitter("gnb", position=[8.5, 21, 27])   # rooftop -> macro NLOS
scene.add(gnb)

solver = PathSolver()
freqs = subcarrier_frequencies(num_subcarriers=N_SUB, subcarrier_spacing=30e3)
```

**Multi‑UE generation (tens/hundreds simultaneously).** In RT each UE is a `Receiver`; one `PathSolver` call handles all receivers at once. To scale to thousands of positions without OOM, loop in batches:

```python
def generate_batch(scene, solver, freqs, ue_xy, ue_height=1.5):
    rx_names = []
    for i,(x,y) in enumerate(ue_xy):
        scene.add(Receiver(f"rx{i}", position=[float(x),float(y),ue_height]))
        rx_names.append(f"rx{i}")
    paths = solver(scene, max_depth=5, los=True, specular_reflection=True,
                   diffuse_reflection=True, refraction=True,
                   synthetic_array=True, seed=SEED)   # synthetic_array=True: fast far-field array response (recommended for 64 ant)
    h = paths.cfr(frequencies=freqs, normalize=True,
                  normalize_delays=True, out_type="numpy")
    # h: [num_rx, num_rx_ant=1, num_tx=1, num_tx_ant=64, num_time=1, N_SUB]
    h = h[:, 0, 0, :, 0, :]                 # -> (num_rx, 64, N_SUB)
    pos = np.array([scene.get(n).position.numpy()[:2] for n in rx_names])  # (num_rx, 2) = [X,Y]
    for n in rx_names: scene.remove(n)      # free for next batch
    return h.astype(np.complex64), pos.astype(np.float32)
```

**UE position sampling (urban NLOS).** Sample `[X,Y]` uniformly within the scene XY bounds (from `scene` mesh extents) at fixed UE height (≈1.5 m), batch‑raytrace, and **keep only UEs with ≥1 valid path** (non‑zero CFR power). Positions inside buildings produce empty/zero CFR and are dropped — reuse the zero‑norm filter already in `data_gen.py::normalize_data` (`ch_norms > 0`). This naturally yields the NLOS‑dominant macro set. Optionally **label LOS/NLOS** per UE from `paths` interaction info and either filter to NLOS‑only or keep the flag as metadata.

Hyperparameters to expose (new dataclass `RTSceneConfig`, analogous to `DataConfig`): `scene_name`, `fc=3.5e9`, `n_tx_rows=8`, `n_tx_cols=8`, `n_rx=1`, `n_sub`/`n_prbs`, `subcarrier_spacing=30e3`, `gnb_pos`, `ue_height`, `n_ue_total`, `batch_size`, `max_depth`, `synthetic_array`, `seed`, `nlos_only`.

### 1.2 CSI tensor → real/imag, paired with [X,Y]

- **Subcarrier selection** matching the repo convention: request `N_SUB` directly, or compute on `n_prbs*12` and keep one per PRB (reuse `DataConfig.freq_selection`).
- **Domain transform (sparsification).** Reuse `thtt_utils.convert_channel_angle_delay` (FFT over subcarriers → delay) and truncate to `n_taps`. Because the array is an 8×8 **UPA**, also support an **angular DFT over the 64 antennas** (2D‑DFT angle‑delay, as in AiANet) — recommended for sparsity and a cleaner localization fingerprint. Make the transform a config switch.
- **Real/imag split.** The model‑side `DataFeed` already converts complex→`(2, Nc, Nt)` via `torch.view_as_real` (`data_feed.py:83`). Keep storage **complex64** and split at load time (simplest, preserves precision), OR store stacked float32 `H_real`/`H_imag` (mirrors `process_and_save_channel`, `thtt_ch_pred_utils.py:474`). Recommended: **store complex64**, split in the Dataset.
- **Pairing guarantee.** `H[i]` ↔ `positions[i]` ↔ `los_flag[i]` by construction (same receiver order). Persist all three arrays together so a shuffle/split can never desync them.

⚠️ **Localization‑critical normalization caveat.** The repo's per‑sample Frobenius normalization (`data_feed.py:46`) and the dataset‑level options in `normalize_data` **remove absolute path‑loss magnitude**, which is a strong distance cue for localization. Decision in §3.3: keep a **per‑sample magnitude scalar** as side information (fed only to Head B) or use a magnitude‑preserving normalization, rather than discarding it. The global‑phase fix (`H/(H[0,0]/|H[0,0]|)`) is fine to keep.

### 1.3 Save format for PyTorch

Recommended: **sharded compressed `.npz`** (or HDF5 if a single dataset exceeds RAM), one shard per generation batch, plus a small JSON metadata sidecar.

```
data/rt_scene_64x8x8/
  shard_000.npz   # H:complex64 (N,64,N_sub); xy:float32 (N,2); los:bool (N,)
  shard_001.npz
  ...
  meta.json       # scene, fc, gnb_pos, n_tx geometry, n_sub, spacing, units, xy_min/xy_max, seed, sionna_version
```

Conventions: SI units (meters, Hz); store `xy_min/xy_max` for position normalization; record `sionna==2.0.1` + scene hash for reproducibility. A thin `MultiTaskDataFeed` (Dataset) memory‑maps/loads shards and returns `(channel:(2,Nc,Nt) float32, xy:(2,) float32[, mag])`. HDF5 is the upgrade path if shard count gets unwieldy.

### 1.4 New runner `src/rt_localization_data_gen.py`

Mirrors `thtt_data_gen.py` (cell‑style `#%%`): build `RTSceneConfig`, sample positions, loop `generate_batch`, filter zero‑norm, save shards + meta.

---

## §2 — Multi-Task Architecture (PyTorch)

### 2.1 Shape (UE encoder → shared bottleneck → gNB dual‑head decoder)

```
            UE side  |                         gNB side
 H (2,Nc,Nt) --Encoder--> z (bottleneck, R-dim) --+--> Decoder (Head A) --> Ĥ (2,Nc,Nt)   [comms / 3D beamforming]
   feedback bits          (quantizable codeword)  |
                                                  +--> LocHead (Head B, MLP) --> [X,Y]      [ISAC localization]
```

- **Head B reads the bottleneck `z` directly** (not an intermediate decoder feature). This is the key thesis claim — *the compressed feedback itself carries position information* — and matches the integrated‑feedback‑and‑localization prior work. (Ablation: also try branching Head B from the first decoder feature map; report both.)
- **Shared vs separate trunk:** encoder + bottleneck are **shared**; the two heads are **separate**. Sharing forces the codeword to be informative for both tasks (the desired coupling); separate heads keep each objective's last‑mile specialization.

### 2.2 Backbone recommendation

- **Primary: Transformer AE** = extend the repo's `TransformerAE` (`src/unused models/compression/transformerAE.py`; `einops` already in env2). Global attention over subcarriers/antennas yields SOTA reconstruction (SwinCFNet/AiANet evidence) **and** a richer position fingerprint. Optional upgrade: window/Swin‑style attention for the 8×8 UPA + delay grid.
- **Baseline: `CsinetPlus`** (CNN) — ~10× faster per the repo README; use it to debug the multi‑task plumbing and loss balancing before final Transformer runs.
- Both already expose `encoder`/`decoder` and a `(codeword, reconstruction)` interface, so the wrapper below is backbone‑agnostic.

### 2.3 Bottleneck dimensionality

Tie `R = encoded_dim` to the **compression ratio** η = R / (2·Nc·Nt). Sweep η ∈ {1/4, 1/16, 1/32, 1/64} (literature‑standard). Localization typically tolerates aggressive compression (prior work: positioning survives >97% compression). Report NMSE(dB) **and** localization error vs η to expose the comms↔sensing trade‑off — a core thesis result. Optionally add the existing `QuantizeLayer` (transformerAE) to study feedback‑bit budgets.

### 2.4 Files

- **New `src/multitask_ae.py`** — `LocalizationHead(nn.Module)` (2–3 layer MLP `R→128→64→2`, ReLU/LayerNorm, dropout) and `MultiTaskAE(backbone, loc_head)` returning `(z, x_recon, xy_hat)`. Compose existing `Encoder`/`Decoder` from either backbone; **do not fork** the model files.
- **Extend `src/data_feed.py`** — add `MultiTaskDataFeed` returning `(channel, xy[, mag])` (reuse `create_samples` normalization, but see §1.2 caveat).

---

## §3 — Training Strategy (math)

### 3.1 Per‑task losses
- **Reconstruction:** scale‑invariant **NMSE** via existing `cal_nmse` (`csinet_train_test.py:67`):
  `L_rec = mean_b ||H_b − Ĥ_b||_F² / ||H_b||_F²`  (report `10·log10` dB).
- **Localization:** MSE on **normalized** coordinates, reported back in meters:
  `L_loc = mean_b ||ĉ_b − c_b||²`, with `c = (xy − xy_min)/(xy_max − xy_min)` ∈ [0,1]² (or z‑score). Eval metric = Euclidean error in meters (median / 90th‑percentile / CDF).

### 3.2 Combined objective + balancing
- **Baseline (interpretable):** `L = λ·L_rec + (1−λ)·L_loc`, sweep `λ ∈ {0.1…0.9}`.
- **Primary (auto‑balancing): homoscedastic uncertainty weighting** (learnable log‑variances `s_rec, s_loc`):
  `L = exp(−s_rec)·L_rec + exp(−s_loc)·L_loc + s_rec + s_loc`.
  Removes manual λ tuning and adapts to the (different) scales of NMSE vs position MSE. Implement as two `nn.Parameter`s in the trainer.
- **Fallback if tasks conflict:** **PCGrad** (project away conflicting gradient components) or **GradNorm** (equalize task gradient magnitudes). Report only if uncertainty weighting shows one task collapsing.

### 3.3 Normalization / curriculum / gradient hygiene
- **Position normalization:** min‑max to scene bounds (stored in `meta.json`) so `L_loc`∈O(1), comparable to NMSE.
- **Magnitude cue (from §1.2):** feed the per‑sample channel magnitude scalar to Head B (or use magnitude‑preserving channel normalization) so distance information survives — expected to materially cut localization error in NLOS.
- **Curriculum:** stage‑1 reconstruction‑only warm‑up (λ=1) for K epochs so the bottleneck is meaningful, then enable Head B (anneal its weight up). Mirrors the repo's pretrain→finetune ethos; avoids early localization noise corrupting the encoder.
- **Optimizer/schedule:** reuse `AdamW` + `MultiStepLR` from `train_model`; keep `set_random_state` for reproducibility.
- **Metrics logged jointly per epoch:** NMSE(dB), median & 90th‑pct localization error (m), plus learned `exp(−s)` weights to visualize balancing.

### 3.4 Files
- **New `src/multitask_train.py`** (or extend `train_model`) — dual‑loss loop, uncertainty‑weight params, curriculum schedule, joint metrics; reuse `create_dataloader`, `cal_nmse`, `train_val_test_split`.
- **Extend `src/model_config.py`** — add `loc_weighting ∈ {uncertainty, fixed, pcgrad, gradnorm}`, `lambda_rec`, `warmup_epochs`, `use_magnitude`, `pos_norm`, `loc_head_dims`.

---

## §4 — Baselines & benchmarking (industry standard + classical)

A thesis‑grade evaluation must place the DL model against (a) the **industry‑standard** feedback scheme and (b) the **classical CS** baselines used by the foundational DL‑CSI papers. All baselines run on the **same held‑out RT test split** and metrics, so curves are directly comparable.

### 4.1 Reconstruction task (Head A) — primary comparison
- **Industry standard — 3GPP Rel‑16 enhanced Type‑II codebook (eType‑II).** The realistic FDD reference: spatial compression via `L` oversampled 2D‑DFT beams (well‑matched to the 8×8 UPA) **plus** Rel‑16 delay‑domain compression, with quantized wideband/subband amplitudes & phases. (Rel‑15 Type‑II = spatial only; Rel‑16 adds frequency/delay sparsity — use Rel‑16.)
- **Classical — Compressive Sensing.** Reproduce the CsiNet comparison set: **LASSO**, **TVAL3**, **BM3D‑AMP** (optionally **OMP**) recovering the angle‑delay CSI from random projections. Establishes the pre‑DL lower bound and the "needs sparsity + slow iterative recovery" narrative.

**Fair‑comparison protocol (rate–distortion).** Plot **NMSE(dB) vs feedback overhead (bits)** for {AE (ours), eType‑II, CS}:
- Quantize the AE codeword to target bit budgets with the existing `QuantizeLayer` (`transformerAE.py`); sweep budgets.
- Configure eType‑II params (`L`, amplitude/phase quantization, subband size) to hit the **same** budgets.
- Give CS methods an equal measurement/bit budget.
Also report **GCS / squared generalized cosine similarity** (3GPP‑relevant; captures beamforming alignment), a **downstream Objective‑1 metric** (beamforming gain / achievable rate using reconstructed vs true CSI), and **inference latency** (CS is iterative/slow; eType‑II and the AE are fast) — an axis the foundational papers stress.

### 4.2 Localization task (Head B) — sanity baselines
Compare codeword‑based Head B against **classical CSI fingerprinting** (k‑NN / weighted k‑NN on the codeword or raw angle‑delay CSI) and a **geometry‑based AoA/ToA** estimate from the RT strongest‑path angle/delay. Metric: Euclidean‑error CDF (median / 90th‑pct, m). Shows whether the *learned compressed* representation localizes better than classical CSI features at equal overhead.

### 4.3 Tooling & repo placement
- New `src/baselines/typeii_codebook.py` + `src/baselines/cs_baselines.py` and an eval harness reusing `cal_nmse` and the shared test loader (same split as the DL model).
- eType‑II is non‑trivial from scratch — pragmatic options: **MATLAB 5G Toolbox** (its CSI‑feedback example already benchmarks Type‑II) exported to `.mat`; an existing open‑source Python eType‑II; or a **simplified DFT‑beam + delay‑domain** implementation, documented as a simplification. CS baselines: `scikit‑learn` LASSO + a TVAL3/BM3D‑AMP port (cite `Python_CsiNet`).

---

## Implementation order

1. venv with `sionna==2.0.1` (done); smoke‑test with simple scene + a 4‑UE `PathSolver`/`cfr` call; assert shapes.
2. `sionna_rt_gen.py` + `rt_localization_data_gen.py`; generate a **small** dataset (≈200 UEs), verify (CSI,[X,Y]) pairing + zero‑norm filtering + saved shards/meta.
3. `MultiTaskDataFeed`; confirm `(2,Nc,Nt)` + `(2,)` tensors and that a known position round‑trips through min‑max norm.
4. `multitask_ae.py` on the **CsinetPlus** backbone; overfit a tiny batch (NMSE↓, loc‑error↓) to validate plumbing.
5. `multitask_train.py` with uncertainty weighting + curriculum; full small‑set run; log joint metrics.
6. Scale dataset (tens–hundreds of UEs per batch, thousands total); η sweep; swap to **TransformerAE** backbone for final numbers; ablate Head‑B‑from‑bottleneck vs from‑decoder, and single‑task vs multi‑task.
7. Implement §4 baselines (eType‑II + CS for reconstruction; fingerprinting/AoA‑ToA for localization); produce the NMSE‑vs‑overhead rate–distortion curves and localization‑error CDFs comparing the AE against all baselines on the shared test split.

## Verification

- **Data integrity:** for a handful of UEs, confirm CFR power decreases with distance / vanishes inside buildings; LOS/NLOS labels are sane; `H[i]`↔`xy[i]` never desync across shuffle/split.
- **Sionna sanity:** compare a LOS UE's `paths.cir` delay of the first path against `‖gnb−ue‖/c`.
- **Model:** overfit 1 batch → NMSE → −∞ dB and loc‑error → 0 (proves both heads can learn).
- **End‑to‑end:** report test NMSE(dB) and localization‑error CDF (median/90th‑pct, meters) on a held‑out split; sweep η; show multi‑task vs single‑task deltas (does sharing help or hurt each task — the integrated‑paper hypothesis).
- **Baselines (§4):** confirm the AE sits on or above the eType‑II operating point and clearly beats CS at matched overhead on the NMSE‑vs‑bits curve; confirm Head B beats classical fingerprinting at equal overhead. Sanity‑check that the eType‑II implementation reproduces a known operating point before trusting comparisons.
- **Balancing:** plot learned `exp(−s_rec)`, `exp(−s_loc)` to confirm neither task is starved.

## Open considerations
- **synthetic_array True vs False** for 64 antennas: `True` (far‑field array steering) is much faster and standard for dataset generation; `False` is more accurate but slow — quantify the NMSE/loc difference on a small set and pick.
- **Single‑pol V (64 ports) vs dual‑pol VH (128 ports):** keep single‑pol to match the 64‑antenna target and `n_rx=1` UE.
- **Diffuse reflection / refraction** materially affect NLOS richness and RT runtime — expose as flags and document the setting used.
- **Generalization:** optionally generate a second scene (e.g., `etoile`) to test cross‑scene transfer, echoing the repo's existing cross‑testing methodology.

## Sources
- [Introduction to Sionna RT — Sionna 2.0.1](https://nvlabs.github.io/sionna/rt/tutorials/Introduction.html)
- [Ray Tracing (RT) — Sionna 2.0.1](https://nvlabs.github.io/sionna/rt/index.html)
- [Paths API — Sionna RT](https://nvlabs.github.io/sionna/rt/api/paths.html)
- [Learning-based Integrated CSI Feedback and Localization in Massive MIMO](https://www.researchgate.net/publication/382236161_Learning-based_Integrated_CSI_Feedback_and_Localization_in_Massive_MIMO)
- [Swin Transformer-Based CSI Feedback for Massive MIMO (SwinCFNet)](https://arxiv.org/abs/2401.06435)
- [Attention-Infused Autoencoder for Massive MIMO CSI Compression (AiANet)](https://arxiv.org/html/2504.12440v1)
- [MAP-CSI: Single-site Map-Assisted Localization Using Massive MIMO CSI](https://arxiv.org/pdf/2110.00654)
- [Multi-Task Learning for Multi-User CSI Feedback](https://arxiv.org/pdf/2211.08173)
- [Kendall et al. — Multi-Task Learning Using Uncertainty to Weigh Losses](https://openaccess.thecvf.com/content_cvpr_2018/papers/Kendall_Multi-Task_Learning_Using_CVPR_2018_paper.pdf)
- [GradNorm: Gradient Normalization for Adaptive Loss Balancing](https://arxiv.org/pdf/1711.02257)
- [Overview of Deep Learning-based CSI Feedback in Massive MIMO](https://arxiv.org/pdf/2206.14383)
- [Wen et al. — Deep Learning for Massive MIMO CSI Feedback (CsiNet; CS baselines LASSO/TVAL3/BM3D-AMP)](https://ar5iv.labs.arxiv.org/html/1712.08919)
- [Python_CsiNet — reference implementation & CS baselines](https://github.com/sydney222/Python_CsiNet)
- [Deep Learning Empowered Type-II Codebook: New Paradigm for Enhancing CSI Feedback](https://arxiv.org/pdf/2305.08081)
- [AI for CSI Feedback Enhancement in 5G-Advanced (Type-II context, metrics)](https://ar5iv.labs.arxiv.org/html/2206.15132)
