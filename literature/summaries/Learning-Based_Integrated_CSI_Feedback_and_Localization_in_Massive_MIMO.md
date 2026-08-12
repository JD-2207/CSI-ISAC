# Learning-Based Integrated CSI Feedback and Localization in Massive MIMO (FLnet)

- **Authors:** Jiajia Guo, Yan Lv, Chao-Kai Wen, Xiao Li, Shi Jin (Southeast University / National Sun Yat-sen University)
- **Venue / date:** *IEEE Transactions on Wireless Communications*, Vol. 23, No. 10, pp. 14988–15001, October 2024. Manuscript received 29 Feb 2024; accepted 25 Jun 2024.
- **DOI:** 10.1109/TWC.2024.3422399
- **File:** `Learning-Based_Integrated_CSI_Feedback_and_Localization_in_Massive_MIMO.pdf`
- **Status:** journal extension of the ICC 2023 precursor (`Integrated_CSI_Feedback_and_Localization_Using_Deep_Learning.pdf`, DOI 10.1109/ICC45041.2023.10278681).

## Scope & purpose
Introduces **FLnet**, a unified deep-learning framework that jointly performs (a) CSI feedback (compression/reconstruction via an autoencoder) and (b) **downlink CSI-based UE localization** in FDD massive MIMO. The central thesis: feedback and localization mutually reinforce — adding a localization objective regularizes the feedback encoder toward physically meaningful features, improving *both*. It also proposes a "coarse position-aided" variant that injects GPS-grade position into the feedback/localization loops. **This is the single closest prior work to this thesis** (CSI-feedback + localization from the same codeword); the key architectural difference is that FLnet localizes from the *reconstructed* CSI (S-FLnet) or from the *codeword* (FLnet), whereas this thesis adds the ISAC framing, Sionna-RT dense-urban data, and the eType-II/classical baselines.

## Section-by-section walkthrough

**§I Introduction.** Motivates FDD CSI compression (no UL/DL reciprocity → UE must estimate and feed back DL CSI; full feedback impractical). Notes DL-CSI-based localization is generally more accurate than UL-CSI-based (UL/DL TX-power gap can exceed 20 dB). Argues MSE-only feedback "disregards the physical meaning of the signal" and is suboptimal for downstream tasks (precoding, localization) — explicitly citing Wang & Bovik "MSE: love it or leave it" [43]. Frames CSI and UE position as **dual indicators of the propagation environment**. Notes CSI feedback is a key 3GPP Rel-18/19 AI use case [15],[16].

**§II Signal & channel models.** Single-cell massive MIMO, BS with **uniform linear array (ULA), `N_t` antennas; UE single RX antenna (`n_rx=1`)**, OFDM with `N_c` subcarriers. Received signal `y_n = h_n^H v_n x_n + w_n`. Geometric channel with `L` paths: `h_n = Σ_l α_l e^{j(v_l + 2πn τ_l B / N_c)} a(φ_az,l, φ_el,l)`. Feedback bits `N_bit = γ·N·B` where `N = 2 N_t N_c`, `γ` = compression ratio, `B` = quantization bits. Encoder `s = Q(f_en(H))`, decoder `Ĥ = f_de(D(s))`. Feedback loss = MSE (Eq. 7). Localization: NN maps `f_Loc: {H_i} → {p_i}`, loss = MSE of position (Eq. 10).

**§III Proposed framework.**
- **S-FLnet** (baseline, "sequential/separate"): autoencoder reconstructs Ĥ, then a *separate* localization NN maps **reconstructed CSI Ĥ → position** (Eq. 11). Modules trained independently.
- **FLnet** (proposed): localization NN takes the **compressed codeword `s` directly → position** (Eq. 12), trained *jointly* with the autoencoder. Loss `L_FLnet = ρ·L_CSI + L_Loc` (Eq. 13); `ρ→0` = pure localization, `ρ→∞` = pure reconstruction; `ρ` tuned manually. Because loc runs from the low-dim codeword and in parallel with the decoder, it has **lower latency and far lower complexity** than S-FLnet (which needs a big NN over high-dim Ĥ).
- **Backbone:** QuanCsiNet [44] — encoder = 1 conv + 1 FC (deliberately lightweight on UE side); decoder = FC + reshape + 2 RefineNet units + conv. Localization head = **6 FC layers, ReLU**, hidden width `2 N_t N_c` (FLnet) vs `3 N_c N_t` (S-FLnet); output = 2-D `[X,Y]`. Uniform `B=4`-bit quantization.
- **Three-step training:** (1) train autoencoder with MSE; (2) freeze encoder, train loc NN with high LR; (3) fine-tune both jointly with low LR.
- **Coarse-position-aided variants (§III-B):** GPS coarse position `p̃_i` (error ~3–5 m) fused via **hybrid fusion** — concatenated into encoder *and* decoder (improves feedback) and into the loc NN (refines position). Coarse pos refined by CSI: 4 serial FC extract CSI features, concatenated with `p̃_i`, → 2 FC → refined position (Eq. 16); dropout against overfitting.

**§IV Results.** Data = **DeepMIMO** [39] (Wireless InSite ray tracing), 3 outdoor scenarios: **O1** (LOS street), **O1_Blockage** (NLOS-dominant), **O2_Dynamic** (time-varying, moving vehicles). 3.5 GHz, **100 MHz**, 1024 OFDM subcarriers, 5 paths, **BS 32 antennas (ULA), UE 1 antenna**, λ/2 spacing. 181k samples (O1/O1B), 500k (O2). 70/20/10 train/val/test.

**§V Conclusion.** Joint design mutually benefits feedback & localization; coarse position further boosts both; localization loss acts as a physically-meaningful regularizer on feedback.

## Key numbers / tables (citable)
- **Table III (O1 LOS):** At `N_bit=64`, S-FLnet: NMSE −7.73 dB, loc MAE **0.82 m**; FLnet (`ρ=600`): NMSE −7.65 dB, loc MAE **0.55 m** → **~30% localization improvement at negligible NMSE cost (0.04 dB).** At `N_bit=128`: FLnet NMSE ≈ −10.0 dB, MAE ~0.30 m vs S-FLnet 0.47 m.
- Perfect-CSI loc upper bound = **0.15 m** (O1).
- **Table V (O1_Blockage, NLOS, `N_bit=256`):** FLnet MAE **0.62 m** vs S-FLnet 0.81 m (~20% better); NMSE −5.48 vs −4.61 dB. NLOS NMSE much worse than LOS (−5.48 vs −7.73 dB) → "feedback bits must scale with propagation complexity."
- **Table VI (O2_Dynamic, `N_bit=288/256`):** FLnet ~40% lower loc error than S-FLnet; ~11.5% feedback-overhead reduction at matched NMSE.
- **Table VII:** OMP (compressive sensing) reconstruction in dynamic scene needs **2048 bits to reach −7.42 dB** — DL reaches −10.5 dB at 256 bits (DL ≫ classical CS for reconstruction).
- KNN fingerprinting on perfect CSI: MAE **3.81 m**; FLnet at 256 bits: **<1.5 m** → DL loc beats KNN ~2.5×.
- **Table VIII (coarse-pos-aided feedback):** at `N_bit=256`, no-aid NMSE −10.55 dB → perfect-pos-aid −11.78 dB; `p_e=3 m` → −11.69 dB (+1.14 dB); gain larger at lower `N_bit` (`p_e=3 m, N_bit=128` → +1.39 dB).
- **Fig 10:** CSI-refined coarse position — `p_e=3 m` coarse → 1.5 m (loc-NN) → **0.8 m** after CSI refinement; baseline without aid = 2.3 m.
- **Table IV (latency):** FLnet total inference **0.87 ms** vs S-FLnet 1.05 ms (loc and decoder run in parallel).

## Relevance to this thesis
- **Direct predecessor / primary benchmark.** Establishes the joint-feedback+localization premise this thesis builds on. The thesis should cite FLnet as the origin of "localize from the codeword" and the "loc-loss-as-regularizer" claim (§III, Eq. 13).
- **Shared setup:** single-cell, `n_rx=1` UE, FDD, 100 MHz, ray-traced data, MSE feedback + MSE loc, codeword-based positioning. The thesis's `MultiTaskAE`/`LocalizationHead` is structurally FLnet's FLnet variant with a CsiNet+ backbone.
- **Key contrasts to draw in the thesis:** (1) FLnet uses **ULA 32-ant**; this thesis uses an **8×8 UPA / 64-element** array → genuine 2-D angular structure. (2) FLnet's DeepMIMO/Wireless-InSite scenes are simpler (O1 mostly LOS); this thesis uses **dense-urban Munich Sionna-RT (1.4% LOS, heavy NLOS)** → harder, explaining larger meter-level errors. (3) FLnet reports **sub-meter** loc in LOS — but on near-LOS streets; this thesis's NLOS-heavy regime is the honest hard case (consistent with 38.843/38.857 NLOS findings). (4) FLnet evaluates only NMSE/MAE; this thesis adds **MU-MIMO sum-rate, eType-II/CS-OMP baselines, σ-uncertainty head, multi-gNB** — extending FLnet's scope. (5) FLnet's coarse-position-aid = the "self-aided ISAC" idea this thesis tested and found **negative** (self-derived prior redundant) — a point of direct, citable divergence.

## Directly citable one-liners
- "FLnet's joint design yields ~30% localization-accuracy improvement over the sequential S-FLnet at negligible feedback cost (Table III, `N_bit=64`: MAE 0.55 m vs 0.82 m, NMSE within 0.04 dB)."
- "Localization MAE worsens from 0.55 m (LOS, O1) to 0.62 m (NLOS, O1_Blockage) and ~1.4 m (dynamic), confirming propagation complexity dominates achievable accuracy (Tables III, V, VI)."
- "MSE feedback 'disregards the physical meaning of the signal' and is suboptimal for downstream tasks; a localization objective regularizes the encoder toward physically meaningful features (§III-A; [43])."
- "OMP compressive-sensing reconstruction needs 2048 feedback bits to reach −7.42 dB, vs −10.5 dB for the DL autoencoder at 256 bits (Table VII)."
- "FLnet uses a 32-antenna ULA BS and single-antenna UE over Wireless-InSite ray-traced scenes at 3.5 GHz / 100 MHz (§IV-A)."
