# HANDOFF — `src/exp/` experiment walkthrough (next session)

Paste this whole file as the opening prompt of a fresh session.

---

## Who I am / what we're doing
I'm a master's student reconnecting to my own large thesis codebase (CSI-ISAC: multi-task deep
autoencoder for 5G FDD massive MU-MIMO — from ONE compressed CSI codeword, jointly reconstruct downlink
CSI for beamforming AND predict UE position [X,Y]; Sionna 2.0.1 RT, Munich, 8x8 UPA / 64-port gNB,
single-antenna UE). Over several prior sessions a "student explaining to my tutor" walkthrough covered the
CORE code files. Now I want to walk the **`src/exp/` folder** the same way.

## What already exists (READ THESE FIRST, don't redo)
- **`C:\Users\javid\Documents\Javier\CSI\thesis_code_walkthrough_QA.md`** — the running Q&A walkthrough doc,
  Topics 1-33, covering: `sionna_rt_gen.py`, `data_feed.py`, `multitask_ae.py`, `CsinetPlus.py`,
  `multitask_train.py`, `multignb_ae.py`, `beamforming_baselines.py`, `beamforming_eval.py`,
  `mu_mimo_eval.py`, `phy_abstraction.py`, `phy_upt.py`, plus the didactic tooling. **Append new exp topics
  here, continuing the Topic numbering (next is Topic 34).**
- **Memory files** at `C:\Users\javid\.claude\projects\c--Users-javid-Documents-Javier-CSI\memory\`
  (index = `MEMORY.md`). The experiment RESULTS + which are positive/negative/null are already recorded
  there (e.g. `thesis-roadmap.md`, `matched-overhead-classical-vs-dl.md`, `localization-analysis.md`,
  `self-aided-probabilistic-pareto.md`, `identifiability-diagnostic.md`, `classical-loc-baseline.md`,
  `deepmimo-cross-simulator.md`, `cross-scene-generalization.md`, `beam-management-eval.md`,
  `temporal-tracking-lever.md`). Read the relevant memory BEFORE reading each exp script — it tells you the
  conclusion so you explain the code with the answer in hand.
- `CLAUDE.md` (project instructions) + `.claude/context-project.md` (master design doc).

## The task
Walk `src/exp/` (65 scripts). For EACH: **trivial ones -> one short paragraph** (what it runs + its
result); **substantial ones -> detailed** (logic, math, the WHY, the finding, artifact path). Follow the
established doc style: plain-text math (no LaTeX `$$` — it doesn't render in the terminal), append to the QA
doc as new Topics, keep a short chat pointer per topic (token discipline — one destination + pointer, not
double). Record numbers + result sign (POSITIVE/NEGATIVE/NULL) + the memory cross-ref for each.

## Working method (that worked well before)
1. Read the matching memory file for the experiment's THEME first (the ledger in QA-doc Topic 5 / the
   orientation plan `C:\Users\javid\.claude\plans\csi-isac-thesis-session-composed-key.md` maps
   experiments -> results).
2. Read the exp script with `offset`/`limit` (don't slurp whole files unless small).
3. Verify any memory `file:line` claim against current code before quoting it (notes are point-in-time).
4. Write the topic to the QA doc; give a 3-5 line chat recap.
5. Env note: single conda env `venv`; run scripts as `mamba run -n venv python exp/<script>.py`. Most
   accept `--smoke`. GPU driver must be 560.94 for Sionna RT. DON'T actually run long experiments unless
   asked — this is a code-understanding pass, not a re-run.

## Proposed triage scaffold (a STARTING map — refine as you go)
Grouped by theme; [D]=detailed, [T]=trivial-ish (short paragraph). This is my first-pass guess; override
per what the code actually shows.

**A. Localization scaling / levers**
- [T] thin `train_multitask` runners: `exp_100k`, `exp_joint_100k`, `exp_final_loc`, `exp_backbone_data`,
  `exp_eta_sweep`, `exp_regularization`, `exp_bandwidth_loc`, `exp_geographic_split`, `exp_loc_weight_sweep`,
  `rt_bandwidth_sweep`, `knn_localization`
- [D] `exp_loc_dedicated` (full-CIR upper bound), `exp_contrastive_loc` + `exp_charting_faithful` (charting,
  null at scale), `exp_external_prior` + `exp_prior_recon_budget` (external GPS prior, positive)

**B. CSI feedback / comms**  [mostly D]
- [D] `overhead_matched_pareto` (the sec-4c driver), `exp_overhead_pareto`, `exp_csi_repr` (Option-1b),
  `sumrate_vs_k`, `exp_beam_loss`, `exp_csi_rank2` (Tier-4 rank-2)

**C. Joint / multitask / schedule**
- [D] `exp_staged_compare` (FLnet staged vs joint), `ablation_multitask`

**D. Generative flow decoder**  [all D, NEGATIVE result cluster]
- [D] `exp_flow_decoder`, `exp_flow_narrowband`, `eval_flow_samples`; [T] helpers `_diag_flow_cond`,
  `_eval_flow_nsteps`

**E. Positioning / classical / multi-gNB / frontier (the big deliverables)**  [D]
- [D] `classical_loc_baseline` (685 lines — UL-AoA/Multi-RTT/DL-TDOA/CRLB), `positioning_matrix`
  (consolidated loc table), `exp_multignb`, `beam_mgmt_eval`, `isac_frontier` (THE headline joint-axis),
  `latency_pareto`, `csi_matrix` (consolidated CSI table)

**F. Cross-scene / cross-simulator**
- [D] `cross_scene_eval` (Munich->Paris), `exp_los_compare`, `dm_scout_bs` (DeepMIMO BS ranking);
  [T] `dm_smoke_test`

**G. Temporal / tracking**  [D]
- [D] `temporal_tracking` (Kalman/RTS), `diag_error_autocorr` (error-field variogram)

**H. Diagnostics**
- [D] `diag_identifiability` (DECISIVE: loc floor = representation-generalization, not info floor),
  `diag_self_aided`, `diag_error_breakdown`, `diag_los_coverage`, `diag_rank2_feasibility`,
  `diag_sparsity_stats`, `diag_los_confound`
- [T] `diag_delay_coverage`, `diag_localization`

**I. Baseline validation / math tests**  [mostly T]
- [D-ish] `validate_etype2_capture`, `validate_cs_sparsity`; [T] `test_beamforming_math`, `test_mu_mimo_rzf`,
  `rt_smoke_test`, `_verify_linkbudget`, `_verify_data_choices`

**J. Plumbing / launchers**  [T, can batch-summarize in ONE paragraph]
- `_launch_staged_when_free`, `_run_chain`, `_smoke_beam_loss`, `_train_joint_geo`, `_train_joint_geo_qat`,
  `train_front_end`

## Suggested order
E (the headline deliverables) -> B (CSI/sec-4c) -> A+D+G (loc levers, flow, temporal) -> H (diagnostics)
-> F (generalization) -> C -> I+J (batch the trivial ones). Or ask me. Start by confirming the scaffold
against a quick `ls src/exp` + the QA-doc Topic 5 ledger, then propose the first batch.
