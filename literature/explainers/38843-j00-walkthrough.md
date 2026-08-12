# TR 38.843 — In-depth clause-by-clause walkthrough (plain English)

> Companion deep-dive to `literature/summaries/38843-j00.md`. The summary is the
> compressed reference; this file is the "explain it for dummies" narrative built
> in conversation, section by section. Spec: **3GPP TR 38.843 V19.0.0 (2025-09),
> Release 19** — a non-normative RAN1 study. Page offset = 0 (PDF page = printed page).

---

## §1 Scope — explained for dummies

**Orientation first:**
- **TR = Technical Report = a *study*** (non-normative, binds nobody). Contrast **TS =
  Technical Specification = the rulebook** vendors must obey. So §1 is a mission
  statement, not requirements.
- Written by **TSG RAN, led by RAN1** (the physical-layer group). The whole document is
  RAN1's homework on AI/ML.
- **Thesis relevance:** §1 is where 3GPP *names the exact two things this thesis does* —
  two-sided CSI compression and direct AI/ML positioning — as in-scope study items. Best
  "this work is standards-relevant" citation.

### Part A — The opening narrative (why this study exists)

**¶1 — "AI/ML has only been used informally so far."** Up to now anyone could put ML
inside their gear *privately/invisibly* ("implementation-based" = hidden inside one
company's box; the standard says nothing). Name-drops prior work: **FS_NR_ENDC_data_collect**
(a study about *collecting data* over the air interface — the oxygen ML needs) and
**NWDAF** (an AI/analytics box that already exists but lives up in the *core* network,
SA2's turf). The contrast: analytics in the core = solved (NWDAF since Rel-15); AI down at
the *radio air interface* = new, hidden/proprietary, and what THIS study tackles. The air
interface is where CSI feedback and positioning live → where this thesis lives.

**¶2 — The one-sentence thesis of the whole document.** Burn in the **three evaluation
axes** the entire 303 pages are organized around:
1. **Performance** — does AI beat the old non-AI method? (SGCS/throughput for CSI; CDF
   accuracy for positioning.)
2. **Complexity** — what does it cost? params, FLOPs, memory, latency. (The
   "enc 2.10M / dec 2.13M / loc 0.10M params" line exists *because* 38.843 demands it.)
3. **Potential specification impact** — what new signalling/procedures would standardizing
   it require?
Every later section = some use-case × one-of-these-three-axes. §6 = performance, §6.1 =
complexity, §7 = spec impact.

**¶3 — "Groundwork, not a final decision."** They picked only **a few** use cases (3) as
representative test beds; the goal is a **reusable framework + vocabulary**, not finishing
those three. "Not building three houses, writing the building code."

**¶4 — "We need a *common* framework."** Studying three diverse use cases (CSI/beams/
positioning) forces out the **common skeleton** (training, inference, monitoring,
collaboration) — which becomes §4.

**¶5 — "Shared language for describing models."** Engineers from rival vendors need agreed
words/notation for "what is a model, who trained it, who runs it, who tells whom what." Key
phrase **"levels of collaboration between the gNB and UE"** seeds the **Level x/y/z**
taxonomy (x = none; y = signalling, no model transfer; z = model transfer). Critical for
the **two-sided CSI model** (encoder in phone, decoder in base station — two halves trained
to match → forces cross-vendor collaboration; the exact friction that kills CSI in §8).

**¶6 — "Evaluate actual gains with KPIs."** They run real sims, so they must first agree on
KPIs (yardsticks). "Attainable gains" = honesty signal (realistic gain net of cost) → why
the doc later reports gains with **negative lower bounds** (the §4c corroboration).

**¶7 — "What we'd have to change in the spec."** Even great AI can't deploy multi-vendor
unless the standard defines how phones/base stations signal models, configure them, fall
back, test them. Still hypothetical ("what *would* be required") because it's a study →
becomes §7.

### Part B — Central objective + the use-case menu

**Restated mission** repeats ¶2: **performance / complexity / spec impact.** When a 3GPP
scope says the same sentence twice, that sentence *is* the document.

**The three use cases (heart of §1 for the thesis):**
- **CSI feedback enhancement**
  - *Spatial-frequency domain CSI compression using two-sided AI model* ← **verbatim the
    CsiNet+ angular-delay autoencoder.** "Spatial-frequency" = antenna×subcarrier rep;
    "two-sided" = encoder-in-UE / decoder-in-gNB. License to say "my CSI work is study-item
    #1 of TR 38.843."
  - *Time domain CSI prediction using UE sided model* ← the Phase-3 temporal axis.
- **Beam management** (both sub-cases predict which beam to use) ← **out of thesis scope**
  (experiment #2 used position *to help* beams, a different angle). Skim §5.2/§6.3/§7.1.3.
- **Positioning accuracy enhancements**
  - *Direct AI/ML positioning* ← **verbatim the localization head.** "Direct" (defined in
    §5.3) = model output **is the location**, vs "assisted" (model outputs an intermediate
    angle/delay a classical solver then converts). Loc head emits `[X,Y]` directly → the
    **direct** branch.
  - *AI/ML assisted positioning* ← the classical-baseline-style branch we compare against.
- **Of six named sub-use-cases, two are verbatim this thesis; a third (CSI prediction) is
  the planned extension.** The headline.

**The protective Note:** *"selection … does not intend to provide any indication of the
prospects of any future normative project."* = legal/political firewall ("studying it ≠
promising to standardize it"). Foreshadows §8, where they study CSI thoroughly then decline
to standardize it (no consensus) while recommending positioning. The split lands exactly on
this thesis's CSI-vs-positioning divide.

### Part C — Terminology / deliverables checklist
3GPP promising which vocabulary it will define:
- **Defining stages + complexity** → **model generation** (training/validation/testing,
  pre/post-proc, online/offline) and **inference operation** → seeds §4.1 stages + **LCM**.
- **Levels of collaboration UE↔gNB** → incl. **"No collaboration … for comparison
  purposes"** (the baseline/control) + "various levels of collaboration" (the x/y/z ladder).
- **LCM = train → deploy → infer → monitor → update** (monitoring + updating are what catch
  & fix the **cross-scene generalization collapse**).
- **Datasets for train/validation/test/inference** (four-way split; who owns/shares data is
  a real multi-vendor fight → §5.1.2).
- **Common notation/terminology**; **Note:** reuse FS_NR_ENDC_data_collect where relevant.

### Part D — Two work-streams: gains, then spec impact

**1) Performance benefits (how they measure gains):**
- **"Methodology based on statistical models (TR 38.901 and TR 38.857 [positioning])."** ←
  3GPP's official methodology is **statistical** channel models (38.901 general, 38.857
  positioning). **This thesis deliberately departs** → uses **Sionna ray-tracing on the
  real Munich scene** (site-specific deterministic). Defensible upgrade but must
  acknowledge the deviation. ("Link and system level" → **SLS** is the heavier baseline.)
- **"Whether field data are optionally needed … real-world environments should be
  discussed."** ← 3GPP itself flags synthetic data may be insufficient = the **sim-to-real
  caveat**, blessed. Answered by the real-measurement-dataset pointer (arXiv 2211.05527).
- **Common dataset assumptions; training strategy; calibration base model; model
  description for cross-checking** → reproducibility (spirit behind reporting params/FLOPs).
- **KPIs vs a strong baseline:**
  - *"Performance, inference latency and computational complexity … compared to a
    state-of-the-art baseline."* ← **exactly the §4c crusade**: faithful Rel-16 eType-II is
    the SOTA baseline; beating a weak DFT-codebook strawman doesn't count. The standard
    *demands* the fair fight.
  - *"Overhead, power consumption … memory storage … generalization capability."* ← the
    cost side, and **"generalization" is named** → geo-split/cross-scene evals are
    3GPP-mandated, not extra credit.

**2) Potential specification impact (who changes what), in dependency order:**
- **PHY (RAN1)** — LCM spec, dataset construction, "new signalling, training/validation
  data assistance, measurement, feedback" → §7.1.
- **Protocol (RAN2)** — *"RAN2 only starts after sufficient progress in RAN1"*; capability
  indication, config/control procedures, data + model management → §7.2.
- **Interop & testability (RAN4)** — *"RAN4 only starts after RAN1 and RAN2"*; testing
  frameworks ensuring AI-equipped UE/gNB **meet or exceed existing minimum requirements** +
  AI/ML processing-capabilities definition → §7.3.
- **Dependency chain RAN1 → RAN2 → RAN4** → why a study can be "complete in RAN1" (§8) yet
  never reach RAN4 testing — it died at the RAN1 consensus gate.

**The two closing guardrail Notes:**
- **Note 1: *"Specific AI/ML models are not expected to be specified and are left to
  implementation. User data privacy needs to be preserved."*** ← **Huge.** 3GPP **never
  standardizes the actual neural network** — only the interfaces/signalling/data-formats
  around it. So the specific CsiNet+/loc-head design is, by 3GPP's own rule, *never* "the
  standard model" and **doesn't need to be**: the contribution lives in the implementation
  slot the standard intentionally leaves open, while staying compatible with the
  standardized codeword format / angular-delay rep (Option 1b, §7.1.2). "+ privacy" → why
  federated/on-device/no-raw-sharing keeps coming up.
- **Note 2: *"based on the current RAN architecture and new interfaces shall not be
  introduced."*** ← Hard constraint: **no new boxes, no new interfaces.** Aligns perfectly
  with this thesis's framing — *localize from the CSI codeword the UE already sends, on
  existing CSI-RS, zero new positioning reference signals* = no new interface, no new
  signal. A strong standards-grounded selling point.

### One-paragraph takeaway
§1 establishes TR 38.843 as a **non-normative RAN1 study** evaluating AI/ML on the NR air
interface along **performance / complexity / spec impact**, across **three use cases** (CSI
feedback, beam management, positioning), with explicit promises that (a) the *model itself
is never standardized, only the framework* (Note 1), (b) *no new interfaces* (Note 2), (c)
gains must beat a *strong SOTA baseline with complexity + generalization counted*, and (d)
selecting a use case *implies no commitment to standardize it*. **Two of six named
sub-use-cases are verbatim this thesis** ("two-sided CSI compression," "direct AI/ML
positioning"), and the §1 framing maps onto choices already made.

### §2 References (captured, trivial)
Five cited docs: **[1] TR 21.905** (vocabulary), **[2] RP-213599** (the SI that launched
this), **[3] TR 38.901** (channel model 0.5–100 GHz), **[4] TR 38.857** (NR positioning),
**[5] TR 38.802** (NR PHY-layer study).

---

## §4 General AI/ML framework — explained for dummies

**What this clause is.** §1 promised "common notation and terminology." §4 delivers it. It
defines **nothing about radio** — it's the shared *vocabulary and plumbing diagram* for
talking about any AI model on the air interface (CSI, beams, positioning all reuse it). If
§1 is the mission statement, §4 is the **glossary + org chart**. Pure framework; the actual
use cases start in §5.

> Tiny but real footnote on p.13: **FLOPs** (plural of FLOP = floating-point *operations*, a
> count = model complexity) ≠ **FLOPS** (operations *per second* = device speed). The spec
> reports the count.

### §4.1 — Description of AI/ML stages
Two stages every model has:
- **Model generation** = everything *before* deployment: training, validation, testing
  (incl. pre/post-processing, online vs offline).
- **Inference operation** = *running* the trained model to produce outputs (incl.
  pre/post-processing).
- Plus the **four-way dataset** split: training / validation / testing / inference.

Plain English: "build the model" vs "use the model." Your CsiNet+ training run = model
generation; the forward pass that emits a codeword + `[X,Y]` = inference.

### §4.2 — Life Cycle Management (LCM): the spine of the document
A deployed model isn't fire-and-forget; it has a **life cycle** the network must manage. The
clause lists the LCM aspects: **data collection · model training · functionality/model
identification · model delivery/transfer · inference · selection/activation/deactivation/
switching/fallback · monitoring · model update · UE capability.**

The **selection/activation/switching/fallback** bullet is the operationally important one —
who gets to turn a model on/off or swap it: **network-decided** (NW-initiated, or UE-asks-
NW) or **UE-decided** (event-triggered per NW config; reported or autonomous). **Fallback**
= drop back to the legacy non-AI method when the AI misbehaves. (For the thesis: monitoring
+ fallback are the safety net for the **cross-scene generalization collapse** — when the
Munich model is taken somewhere unseen, monitoring should catch the degradation and fall
back/update.)

#### §4.2.1 — LCM Flavours: the central fork (functionality-based vs model-ID-based)
The single most important distinction in §4. There are **two ways the network can manage AI**:
- **Functionality-based LCM** — the network manages an *AI-enabled feature* via ordinary
  3GPP signalling (RRC/MAC-CE/DCI) and **doesn't necessarily know there's a specific model
  inside.** Coarse-grained: "turn the AI-CSI feature on for this config." The model is the
  UE's private business.
- **Model-ID-based LCM** — each model carries a **model ID**; the network can
  activate/deactivate/switch *individual models* by ID. Fine-grained, but requires the
  network to know about specific models.

Key sub-concept: **logical vs physical model.** A *logical* model = the thing with an ID (an
abstraction); a *physical* model = the actual implementation behind it. One ID can map to
several implementations — RAN1's way of not forcing vendors to expose internals.

Then the **MI-Options (model-identification options) 1–5** — *how* a model gets identified:
- **MI-Opt 1** — identification via **data-collection config/indications** (NW signals "use
  dataset-config X," UE trains a model tied to that ID). *AI-Example1* walks the steps A→D
  (NW signals data-collection config + ID → UE collects → UE trains → UE reports model with
  ID; sub-alternatives Alt.1–4 = who assigns the ID).
- **MI-Opt 2** — identification via **dataset transfer** (NW ships a dataset to the UE; an
  ID-X pairs the UE-part and NW-part of a two-sided model). *AI-Example2-1* steps A→C.
- **MI-Opt 3** — identification **inside model transfer** NW→UE.
- **MI-Opt 4** — identification by **standardizing reference models** (only for CSI;
  = inter-vendor collaboration Option 1).
- **MI-Opt 5** — identification **via model monitoring.**

Most of this is two-sided-CSI machinery. The thesis takeaway: this thesis is **functionality-
based / implementation-defined** territory — you don't need a standardized model ID; Note 1
of §1 already said the model itself is never specified. These options matter only if/when a
*deployed multi-vendor* two-sided model needs the UE-encoder and NW-decoder to be paired.

#### §4.2.2 — Model identification: Type A / B1 / B2 (memorize these)
*How* identification happens, by who starts it and whether it's over-the-air:
- **Type A** — identified **offline, no over-the-air signalling** (e.g. agreed in
  spec/engineering ahead of time; an ID may still be assigned for later reference).
- **Type B1** — **over-the-air, UE-initiated** (UE starts; NW assists).
- **Type B2** — **over-the-air, NW-initiated** (NW starts; UE responds).
- Crucial **Note: "This study does not imply that model identification is necessary."** =
  you can run AI with *no* model ID at all (functionality-based). Don't think every AI needs
  an ID.

(Model IDs need not be globally unique; one model can carry several IDs for different LCM
purposes.)

#### §4.2.3 — Additional conditions: the train/inference-consistency problem
**"Additional conditions"** = assumptions baked into the model at *training* time that aren't
part of the formal UE-capability/feature definition (e.g. the specific scenario, site,
channel statistics, or NW-side processing the model was trained under). Split into
**NW-side** and **UE-side** additional conditions.

Why it matters: if a UE-side model was trained assuming some **NW-side** behaviour, and the
real network does something different, the model silently underperforms. The clause lists
ways to keep training and inference **consistent**: model identification to align the
condition, train-at-NW-then-transfer, signal the condition to the UE, or **monitoring** to
pick the right model. The "associated ID" (from §4.2.1) tags a consistent NW-side condition,
assumed consistent **at least within a cell.**

**Thesis tie:** this is the formal name for your **site-specific / generalization** problem.
Your Munich model's "additional condition" *is* the Munich scene. Move to Paris/étoile and
the additional condition changes → the documented failure mode. 3GPP gives it a name and
sanctions monitoring + fine-tuning as the cure.

#### §4.2.4 — Scenario/configuration-specific Models: **the clause that blesses this thesis**
Verbatim concept: *"Scenario/configuration specific (including **site-specific**
configuration/channel conditions) models may provide performance benefits … when a single
model cannot generalize well to multiple scenarios/sites."* Three named strategies to cope:
1. **Model generalization** — one model meant to work everywhere.
2. **Model switching** — keep a *group* of models, switch to the one matching the current
   site/config (models may share structure or differ).
3. **Model update** — keep one model and **flexibly update its parameters** as the
   site/config changes; **"Fine-tuning is one example."**

**Thesis tie (direct):** your whole site-specific-Munich-plus-cross-scene-few-shot story is
exactly strategy 3 (**model update / fine-tuning**), with 1 (generalization) as the baseline
you measure the collapse against. The standard explicitly says site-specific models are
*legitimate and beneficial*, and names fine-tuning — so your cross-scene experiments aren't a
quirk, they're 3GPP's recommended coping mechanism. Caveat the spec also flags: model
*transfer/delivery* to the UE costs overhead/latency and raises proprietary concerns →
on-device fine-tuning is the alternative.

#### §4.2.5 — Data collection: the oxygen, and its constraints
Data collection feeds training, inference, **and** monitoring — each with different needs.
Key points:
- **Latency:** offline training = *no* latency requirement; inference and **real-time
  monitoring** that pull data from other entities *do* have latency requirements.
- **RRC state:** focus on **RRC_CONNECTED** (for both generating data and reporting it);
  note existing spec already supports DL-PRS measurement + positioning in CONNECTED *and*
  INACTIVE.
- **What's collected:** model-input data, **ground-truth data**, **quality of the data**,
  other info + assistance signalling to categorize it — *"consider the feasibility of
  disclosure of proprietary information."*

**Thesis tie:** "ground-truth data + quality of the data" is exactly your **label-error /
noisy-label** axis (§6.4.2.5 later: training on noisy NR-RAT labels). The quality indicator
is the standard's hook for your σ-head / label-confidence thinking.

### §4.3 — Collaboration levels x / y / z (+ the z1–z5 delivery cases)
*How much* the UE and network cooperate. Three rungs:
- **Level x — No collaboration.** Implementation-based AI, no AI-specific signalling. This
  is the **baseline/control** ("for comparison purposes").
- **Level y — Signalling-based collaboration, NO model transfer.** They exchange LCM
  signalling but the model never crosses the air interface.
- **Level z — Signalling-based collaboration WITH model transfer.** The model itself is
  delivered over the air.

Boundaries: **x/y** = whether there's any dedicated AI-specific signalling/RS collaboration;
**y/z** = whether a model is *delivered over the air* (in a manner non-transparent to 3GPP
signalling).

**Table 4.3-1 — model delivery/transfer cases** (refines Level z by *format* + *where stored*
+ *where trained*):
| Case | Delivery format | Stored | Trained |
|---|---|---|---|
| **y** | over-the-top (not via 3GPP signalling) | outside 3GPP NW | UE / NW / neutral |
| **z1** | proprietary format | 3GPP NW | UE / neutral |
| **z2** | proprietary format | 3GPP NW | NW |
| **z3** | open format | 3GPP NW | UE / neutral |
| **z4** | open format, **known model structure** (structure already identified, UE explicitly supports it) | 3GPP NW | NW |
| **z5** | open format, **unknown model structure** (any other / only partially known) | 3GPP NW | NW |

**z4 (known structure) gets the most study** — because if the network is going to ship
parameters for a model, the UE must already know the *structure* to run them. RAN1 details
what "known structure" must pin down: **model type/backbone (Transformer, CNN, …), #layers,
layer types/sizes, connections, I/O info.** Two signalling sub-flows (Alt.A / Alt.B) and an
ID scheme (model ID = first-indication[structure] + second-indication[parameters], Opt.1–3).

**Thesis tie:** your **CsiNet+ is a "known structure" CNN** — precisely the z4 archetype
(named backbone, fixed layers). But your thesis runs *offline/single-vendor*, so you live at
**Level y (or Level x as the non-AI baseline)** — signalling-level cooperation, no over-the-
air model transfer. You don't need z-level machinery; it's the deployment story, not your
experiments. Good framing line: "the two-sided CsiNet+ is a Level-y/z, z4-style known-
structure CNN; this thesis evaluates it offline (Level-y-equivalent)."

### §4.4 — Functional framework details (Figure 4.4-1): the org chart
One diagram ties it together — **five functional blocks** and the data/instruction arrows
between them. This is the reference architecture §7 later analyses for spec impact.

- **Data Collection** — feeds three streams: **Training Data** → Model Training;
  **Monitoring Data** → Management; **Inference Data** → Inference.
- **Model Training** — trains/validates/tests; also does data prep (pre-processing,
  cleaning, formatting). Emits **Trained/Updated Model** → Model Storage.
- **Management** — the *brain*: oversees **selection/activation/deactivation/switching/
  fallback** + monitoring. Emits **Management Instruction** → Inference, **Model Transfer/
  Delivery Request** → Storage, **Performance Feedback / Retraining Request** → Training.
- **Inference** — runs the model on Inference Data; emits **Inference Output** → Management
  (so Management can monitor performance).
- **Model Storage** — stores models for inference. **Note:** it's only a *reference point*,
  **not** a mandate about where models physically live.

Mental model: **Data Collection = the well; Training = the factory; Storage = the warehouse;
Inference = the worker on the line; Management = the foreman** who watches the worker,
decides which model to run, and orders retraining when quality drops. The spec stresses the
arrows may not all apply to every LCM flavour (e.g. a network doing only functionality-based
LCM may treat Model Training/Storage as "not its concern").

**Thesis mapping:** your Sionna RT pipeline = **Data Collection**; your training scripts =
**Model Training**; the checkpoints = **Model Storage**; the forward pass = **Inference**.
The **Management** block is what your work *doesn't* build (it's the deployment-time LCM
controller) — but it's exactly where a **σ-head / monitoring** signal would plug in
(Inference Output → Management → Performance Feedback/Retraining), which is your natural
"how would this be operated for real" paragraph.

### §4 one-paragraph takeaway
§4 is pure framework: it defines the **stages** (generation vs inference), the **life cycle**
(LCM) and its two **flavours** (functionality-based vs model-ID-based), **model
identification** (Type A / B1 / B2), the train/inference **additional-conditions** consistency
problem, the **scenario/site-specific** model strategies (generalization / switching /
**update=fine-tuning**), **data collection** (incl. ground-truth + quality), the **x/y/z
collaboration levels** with the z1–z5 delivery cases (z4 = known structure), and a five-block
**functional framework** (Data Collection → Training → Management → Inference → Storage). For
the thesis, the load-bearing parts are **§4.2.4** (site-specific models + fine-tuning =
blesses Munich + cross-scene), **§4.3** (your two-sided CsiNet+ = a Level-y/z, z4 known-
structure CNN; evaluated offline), and **§4.4 Management** (where a monitoring/σ-head signal
would live in deployment).

---

## §5 Use cases — explained for dummies

**What this clause is.** §4 gave the generic framework; §5 finally says *what the AI is for*.
It picks the **three representative use cases** and, for each, freezes the **sub-use-cases**,
the model input/output, and the open design questions. No performance numbers yet (those are
§6) — this is the **"what problem, what shape of model"** clause. The §5 intro restates the
three (CSI feedback / beam management / positioning, all **RAN1**) and repeats the §1
firewall Note ("selecting a use case ≠ promising to standardize it").

### §5.1 — CSI feedback enhancement
Two representative sub-use cases are finalized:
1. **Spatial-frequency domain CSI compression using a two-sided AI model** — Note: *all
   pre/post-processing and quant/de-quant are in scope.* = **your CsiNet+ angular-delay AE.**
   Study must be **"based on the legacy CSI feedback signalling framework"** (don't invent a
   new feedback channel — Note 2 of §1 again).
2. **Time-domain CSI prediction using a UE-side model** — = your Phase-3 temporal axis.

#### The training-collaboration types (Type 1 / 2 / 3) — important vocabulary
A two-sided model has an **encoder in the UE** and a **decoder in the gNB**, trained to match.
*Who trains them, and together or apart?*
- **Type 1 — Joint training at a *single* entity** (everything trained in one place, either
  UE-side or NW-side, then the other half is handed over). **← this thesis: you train the
  whole autoencoder yourself in one place = Type 1.**
- **Type 2 — Joint training at NW *and* UE simultaneously** (gradients exchanged across the
  air between the two companies' halves in one training loop). **OTA Type-2 deprioritized in
  Rel-18** (too heavy over the air).
- **Type 3 — Separate training** (UE-side trains the encoder, NW-side trains the decoder,
  *sequentially*; NW-first or UE-first). The most deployment-flexible.

**Tables 5.1-1 / 5.1-2** grade each type on ~12 characteristics. The ones worth knowing:
- **"Whether model can be kept proprietary":** Type 1 = **No** (whoever trains both halves
  sees both); **Type 3 = Yes** (each vendor trains only its half). This is *the* tension that
  later sinks CSI standardization — vendors don't want to expose models, but joint training
  needs exposure.
- **"Flexibility for site/scenario-specific model":** generally flexible *except* for
  scenarios the *other* side defines — ties back to §4.2.4 site-specific.
- **"Model update flexibility after deployment":** measured by how much **offline cross-
  vendor co-engineering** is needed (Note 4: flexible = minimal; semi-flexible = some).
- All "Model performance" cells just point to §6.2.2 (numbers come later).
- Note 1 (recurring): **the precoding matrix is assumed *not* privacy-sensitive** — important
  because the whole two-sided scheme feeds back precoding matrices.

**Thesis framing line:** "this thesis is a **Type-1** two-sided model (single-entity joint
training), evaluated offline — the cleanest setting, which also explains why our model is not
'proprietary-separable' (Type 1 = No) the way a deployed Type-3 split would be."

#### §5.1.1 — Additional sub-use cases: the temporal Cases 0–5 (Table 5.1-3)
Adds a *time* axis to CSI compression. Each Case = (which slot is the target?) × (does the UE
use past CSI?) × (does the NW use past CSI?):

| Case | Target slot | UE uses past | NW uses past |
|---|---|---|---|
| **0** | present | No | No |
| 1 | present | Yes | No |
| 2 | present | Yes | Yes |
| **3** | **future** | Yes | No |
| 4 | **future** | Yes | Yes |
| 5 | present | No | Yes |

- **Case 0 = plain compression = this thesis** (compress *this* slot, no memory).
- **Cases 3/4 = prediction** (target a *future* slot → combat FDD feedback delay = your
  Phase-3 extension).
- NW-only prediction (Case 5-ish) deprioritized; **Cases 0, 2, 3 studied at higher priority**
  than 1, 4, 5. "Past CSI" can include past model inputs / derived info.

#### §5.1.2 — Inter-vendor collaboration (Rel-19): *why CSI standardization is hard*
This whole subsection (pages 27–35) exists because of one brutal fact: a two-sided model only
works if the UE-vendor's encoder and the gNB-vendor's decoder were trained to be *compatible*
— and rival vendors don't want to share models, datasets, or training data. **This thesis
sidesteps all of it (single vendor, offline), but you should understand it because it's the
reason §8 says "no consensus" on CSI.**

Five **options** to resolve the collaboration: **Opt 1** fully standardized reference model
(structure+params); **Opt 2** standardized dataset; **Opt 3** standardized structure +
parameter exchange; **Opt 4** standardized data format + dataset exchange; **Opt 5**
standardized model format + reference-model exchange. **RAN1 deprioritized Option 2.**

Grouped into three **Directions** (this is the cleaner way to remember it):
- **Direction A** — NW shares **params/model/dataset** so the UE does **offline engineering**
  (re-train/test its encoder). = options 3a/5a/4, with sub-options 3a-1/-2/-3 (generation
  part / reconstruction part / both). The most-studied, most-flexible. Issues 1–4 (what extra
  info to share, proprietary disclosure, overhead, data-distribution mismatch).
- **Direction B** — NW ships the **encoder parameters straight to the UE for direct on-device
  inference** (no offline engineering). = option 3b, over-the-air via delivery **Case z4**
  (the "known structure" case from §4.3!). RAN1 notes **"lack of study"** here.
- **Direction C** — a **fully standardized reference model** (option 1): the spec *defines*
  the encoder and/or decoder; vendors train compatible parts. Eliminates bilateral
  collaboration **but** "may require high specification effort," and the reference model must
  be trained on **synthetic data** (issue 8). Ensures a *minimum* performance floor.

The **RAN2 over-the-air (OTA) feasibility tables (5.1-4 / 5.1-5)** are a parade of problems:
shipping a model/dataset over RRC means **45 kB RRC buffers, new segmentation protocol
stacks, control-plane overload, E2E-reliability and proprietary-exposure risks across gNB/CN/
OAM hops** — and **"RAN2 has no consensus on feasibility."** That sentence is the smoking gun
behind §8's no-consensus conclusion: even the *plumbing* to deliver these models isn't agreed.

#### §5.1.2.5 — Model feasibility & scalability: the **Transformer** encoder example
RAN1 studied a concrete **scalable Transformer-backbone encoder** (Figure 5.1.2-1, Table
5.1-6): *embedding → positional encoding → N transformer blocks (multi-head attention + MLP) →
output linear → quantization (scalar `N_bit·Z_dim` or vector by `N_seg` segments)*; decoder
mirrors it. Input = **spatial-frequency precoding matrix at subband granularity, per-layer
processing common across ranks/layers**; with steps to derive an **angular/delay/Doppler
basis (eType-II W2-like)**. Scalability alternatives over the **token dimension** (subbands vs
Tx ports vs sub-blocks, Alt 1/2/3), **feature dimension** (per-size embedding vs padding), and
**payload** (per-config output layer vs truncation/masking vs varying quant params). **RAN1
concludes a scalable model-structure spec is feasible.**

**Thesis tie (sharp):** the spec's *named* example backbone is a **Transformer**; your
**CsiNet+ is the CNN counterpart** doing the same job (spatial-freq precoding in, angular-
delay rep, quantized codeword out). Worth a thesis sentence: *the standard's reference
structure is Transformer-based, but RAN1 explicitly allows any backbone (model = implementation,
§1 Note 1); we use a CNN (CsiNet+) — and note that our own Swin/Transformer attempt failed to
train, so the CNN is the pragmatic instantiation of this spec-named structure.* For temporal
Cases 2/3 the spec adapts Case 0 with **Conv-LSTM / LSTM** input-output layers or latent
adaptation — directly relevant to a Phase-3 prediction head.

### §5.2 — Beam management (NOT skipped — here's the whole picture)
**The problem beam management solves.** A massive-MIMO gNB forms narrow **beams**. To serve a
UE it must pick the *right* beam out of many. The brute-force way ("beam sweeping") measures
**every** beam — slow and overhead-heavy. The AI idea: **measure only a small subset of beams
and predict the best of the full set.** That subset-vs-full framing is the heart of it:
- **Set A** = the **full** set of beams you ultimately care about (the candidates to choose
  the best beam from).
- **Set B** = the **small measured** subset you actually sound.
- The model maps **Set-B measurements → best beam(s) in Set A.** Either Set B ⊂ Set A (a
  sub-sample) or Set B different from Set A (e.g. wide beams measured → narrow beams predicted).

Two representative sub-use cases:
- **BM-Case1 — Spatial-domain prediction:** from Set-B measurements *now*, predict the best
  Set-A beam *now* (saves the spatial sweep). Input alternatives: L1-RSRP of Set B (± assistance
  info), or **CIR** of Set B, or L1-RSRP + Tx/Rx beam IDs.
- **BM-Case2 — Temporal prediction:** from the **history** of Set-B measurements (K latest
  instances), predict the best beam(s) for **F future** time instances (F ≥ 1) — saves sweeps
  *over time* and tracks a moving UE.

Common knobs: predict **DL Tx beam** (Alt.1, main), DL Rx beam (Alt.2, deprioritized), or a
**Tx–Rx beam pair** (Alt.3). Model output = **Tx/Rx beam ID(s)** and/or predicted **L1-RSRP**
of the **Top-N** predicted beams (N is up to the vendor); or beam *angles* + L1-RSRP.
Training/inference at NW side or UE side. Performance/monitoring/data-collection/assistance/
Set-A-vs-Set-B-config are the spec-impact aspects.

**How this relates to your thesis (and why "don't skip it" still leaves it out of scope):**
- 38.843's beam management is **predicting beams from beam measurements** (Set B → Set A). Your
  thesis does **not** do this — you have no Set-A/Set-B beam-prediction model.
- Your **experiment #2 (position-aided beam management)** is a *different, complementary* idea:
  you use the **localization output** (the UE's predicted `[X,Y]`) to **pre-select beams near
  the geometric AoD**, then sweep a small top-k. That's the **sensing→comms payback** — using
  *position* to shrink the beam search — not the standardized "predict-beam-from-beam-RSRP"
  task. So you *touch* beam management as a downstream consumer of your ISAC position, but you
  don't implement BM-Case1/2. Clean thesis sentence: *"We do not address the 38.843 beam-
  management use case (Set-B→Set-A beam prediction) directly; instead our ISAC position output
  feeds a position-aided beam pre-selection — a sensing-to-comms payback orthogonal to, and
  composable with, the standardized beam-prediction models."*
- Useful nuance you already found: beam selection is **beamwidth-forgiving** (~13° beams ≫
  few-metre loc error), which is *why* in §6.3 the beam-management gains are modest and your
  multi-gNB accuracy gain doesn't translate to beam gain. The standard treating beams as a
  coarse Top-N selection problem is consistent with that.

### §5.3 — Positioning accuracy enhancements (your other core use case)
Two representative sub-use cases, defined by **what the model outputs**:
- **Direct AI/ML positioning** — *model output = the UE location*; "e.g., **fingerprinting**
  based on channel observation as the input." = **verbatim your localization head** (codeword/
  channel obs in → `[X,Y]` out).
- **AI/ML assisted positioning** — *model output = a new/enhanced measurement* (LOS/NLOS flag,
  timing, angle, likelihood) that a **classical positioning engine** then turns into a fix.
  = the classical-style branch you benchmark against.

**The five Cases** (memorize — the whole positioning literature is indexed by these), defined
by **where the model lives** × **direct vs assisted**:
- **Case 1** — **UE-based**, UE-side model (UE computes its own position). Direct or assisted.
- **Case 2a** — UE-assisted / **LMF-based**, **UE-side** model, **assisted** (UE runs a model
  that outputs a measurement; the LMF computes the fix).
- **Case 2b** — UE-assisted / **LMF-based**, **LMF-side** model, **direct**.
- **Case 3a** — **NG-RAN (gNB)-side** model, **assisted** (gNB runs a model outputting a
  measurement).
- **Case 3b** — **LMF-side** model, **direct** (network computes location directly).
  *(LMF = Location Management Function, the core-network positioning brain.)*

One-sided models (inference entirely at UE *or* network) were prioritized in Rel-18; RAN1 did
**not** prioritize among the five.

**Where this thesis sits (precise):** your model runs **network-side** and outputs the
**location directly** from the **comms CSI feedback codeword**. That's a **direct** method
(like Case 3b's output) running on the **gNB/network side** (like Case 3a's location) — so it
sits **between Case 3a and Case 3b**. The novelty that none of the five cleanly captures: the
**input is the comms feedback codeword, not a dedicated positioning measurement (CIR/PRS)**.
Your σ-head (#5) maps onto the framework's label-quality / reporting hooks. Note also the
training-data sources the spec allows: **UE / PRU (Positioning Reference Unit) / gNB / LMF** —
the PRU is the standard's "known-location anchor for generating ground-truth labels," relevant
to your label-generation story.

### §5 one-paragraph takeaway
§5 freezes the **what**: CSI compression (two-sided, spatial-freq→angular-delay, legacy
signalling) + CSI prediction (temporal Cases 0–5, Case 0 = this thesis, 3/4 = Phase 3), with
training-collaboration **Type 1/2/3** (this thesis = Type 1) and a long Rel-19 **inter-vendor
collaboration** study (Directions A/B/C; RAN2 *no consensus* on OTA model delivery = the root
of §8's CSI no-consensus); **beam management** as Set-B→Set-A spatial (BM-Case1) and temporal
(BM-Case2) beam prediction (this thesis only *consumes* position for beam pre-selection,
experiment #2 — not the standardized task); and **positioning** as **direct** (output = location,
= your loc head) vs **assisted**, across the five Cases 1/2a/2b/3a/3b (this thesis = network-
side direct, between 3a and 3b, novelty = input is the comms codeword). The spec's named CSI
backbone is a **Transformer**; your CsiNet+ is the CNN instantiation of that allowed-by-Note-1
implementation slot.

---

## §6 Evaluations — explained for dummies
*(Methodology + summary clauses dissected in depth. Per-source numeric dumps are pointed to by
clause, per your instruction — open the named clause / the attached CSI_/BM_/POS_ spreadsheets
for those tables.)*

**What this clause is.** §5 froze *what* the AI does; §6 is *how well it does it and under what
test conditions.* The longest clause in the doc (pp.37–243). Structure mirrors the use cases:
common methodology (§6.1) → CSI (§6.2) → beam (§6.3) → positioning (§6.4); each use case = a
**methodology/KPI sub-clause** + a **performance-results sub-clause** ending in a **summary**.
The methodology + summaries carry the meaning; the per-source tables are raw data.

### §6.1 — Common evaluation methodology and KPIs
- **Baseline channel = TR 38.901** (statistical); other datasets allowed. *(This thesis uses
  Sionna-RT Munich = an "other dataset" — permitted but a deviation to state.)*
- **Common KPI families:** Performance (intermediate KPIs, link/system-level, generalization);
  **Over-the-air Overhead** (assistance / data-collection / model-delivery / other signalling);
  **Inference complexity** — load-bearing rule (verbatim): *"Complexity shall be reported in
  terms of 'number of real-value model parameters' and 'number of real-value operations'
  regardless of underlying model arithmetic"* (+ FLOPs/TOPs/MACs, model size Mbyte); **Training
  complexity**; **LCM/storage overhead.** Honest caveat: *"there may be a disconnect between the
  actual complexity and the complexity evaluated … due to platform-dependency."*
- **Model-monitoring KPIs:** accuracy/relevance, overhead, complexity, latency (failure→action).

### §6.2.1 — CSI evaluation assumptions, methodology, KPIs (the deepest methodology clause)
- **Method:** **SLS = baseline**, LLS optional.
- **Intermediate KPI = "SGCS and/or NMSE"** (co-equal — the NMSE↛sum-rate critique is academic
  [2605.08628], NOT a 38.843 de-emphasis). **rank>1 → SGCS per-layer** (K layers → K values).
- **Monitoring mechanism:** `KPI_Diff = f(KPI_Actual, KPI_Genie)`. **Case 1 = NW-side** (ground-
  truth = 8-bit scalar / R16-eType-II-like / SRS; Float32 = 100% reference); **Case 2-1/2-2 =
  UE-side** proxy. Gap-threshold {0.02, 0.05, 0.1}. (Genie KPI = eval-only.)
- **Eventual KPI (verbatim) = "Throughput including: average UPT, 5%-ile UE throughput, and CDF
  of UPT"** + overhead reduction. *(mean + cell-edge + distribution = your sum-rate reporting.)*
- **Generalization Cases:** **1** same scenario#B; **2** train#A test#B (mismatch); **3** mixed
  incl. #B. + optional **fine-tuning** + **localized models**. *(= your geo-split / cross-scene.)*
- **★ Table 6.2.1-1 Baseline SLS (THE reference deployment):** FDD/OFDM; **Dense Urban (Macro
  only); FR1 2 GHz; ISD 200 m; TR 38.901 channel; gNB 32 ports (8,8,2,1,1;2,8) or 16 ports;
  UE 4RX or 2RX; BS Tx 41/44/47 dBm; BS 25 m; UE NF 9 dB; 256QAM; LDPC; 15 kHz SCS; 10 MHz
  baseline BW (emulate 40/100 MHz); MMSE-IRC; FTP model 1, 0.5 MB; RU 20/50/70%; 80% indoor
  (3 km/h) + 20% outdoor (30 km/h); CSI periodicity 5 ms; scheduling delay 4 ms; realistic
  channel estimation; phase discontinuity φ_max=40°/20 ms.** Benchmark = **Rel-16 Type II CB**.
  - **★ Thesis deviations to state:** spec = statistical 38.901, 32-port **dual-pol** gNB,
    4RX/2RX UE, 2 GHz; this thesis = Sionna-RT Munich, **64-element single-pol-V** gNB, **n_rx=1**
    UE. Your **n_rx=1 = rank-1**, the low end of the spec's rank-1/2/4 sweep — exactly why §4c
    lands where it does (see §6.2.2.19). Legitimate scope choices; name them.
- **Model I/O + quant:** raw channel (freq/delay) OR precoding matrix (eigenvectors / eType-II-
  like angular-delay). Quant **Case 1** non-aware / **2-1** fixed-aware / **2-2** jointly-updated.
  Rank>1: Option 1-1/1-2/2/3. CQI: 1a/1b/1c vs 2a/2b. + temporal Case 2/3/4/5 setups (UCI-loss
  Scenarios A/B/C, 10% loss), localized-model + perf-complexity setups.

### §6.2.2 — CSI Performance results
Per-source tables = **CSI_Table 1–8** spreadsheets + **§6.2.2.1–18**. **→ Refer to the document**
(per-company dumps): §6.2.2.1 1-on-1 joint · .2 generalization · .3 scalability · .4 multi-vendor
· .5 separate training · .6/6A basic prediction · .7/7A prediction generalization · .8–.12 temporal
Cases 1–5 · .13 separate-training temporal · .14 localized · .15 NW/UE mismatch · .16 Direction C
· .17 model-scalability · .18(.1–.4) perf-complexity tradeoff.

#### §6.2.2.19 — Summary, CSI feedback (KEY — corroborates your §4c firsthand)
Benchmark Rel-16 eType-II; metrics SGCS + mean UPT + 5% UPT + overhead reduction. Headline:
**"AI/ML CSI compression outperforms Rel-16 eType-II in general (1-on-1 joint, generalization
Case 1)"** — but gains modest/variable with negative lower bounds. **Mean-UPT gain, rank 1/2/4:**
- **RU≤39%:** **0.2%~2% / −0.3%~6% / −4%~6%**
- **RU40–69%:** **0.1%~4% / −0.5%~10% / −1.8%~12.22%**
- **RU≥70%:** **0.23%~9% / −0.2%~15% / −1%~17%**
⇒ smallest at **rank 1 + low load** (0.2–2%, some negative), grow with load+rank. **Overhead
reduction = 10.24%~60% / 10%~58.33% / 8%~79%** (rank 1/2/4). Complexity: enc 10M–800M FLOPs (25
sources), dec 10M–1100M (26). **Precoding matrix > explicit channel**; **QAT (2-1/2-2) avoids
degradation, 2-2>2-1 under VQ, VQ≈SQ**; high-res eType-II ground-truth helps; Case 3 (mixing)
generalizes, Case 2 partial; multi-vendor/separate training minor–moderate loss (minor if
backbones aligned).
- **★ Thesis tie:** n_rx=1 = **rank 1**, where 3GPP's own range is **0.2–2% incl. negative**. So
  your "**faithful eType-II ≥ matched-overhead MSE-DL on sum-rate**" is the **low end of 3GPP's
  own study, not an outlier**. Big AI gains need rank 2/4 + high load. Cite this clause.

#### §6.2.2.20 — Summary, Rel-19 *additional* CSI compression
**10% UCI loss** drops temporal Case 2; **signalling to mitigate preserves Case 2's gain over
Case 0.** Data-distribution mismatch addressable. **Direction-C reference model on synthetic data
(± field fine-tune) gives a minimum floor.** Model-structure scalability (Transformer) feasible.
Perf-complexity: **Case 0 — most SGCS gain with <10M-FLOP, <1M-param encoder** (bigger marginal);
Case 2 > Case 0; **Case 3 > Rel-18 Doppler eType-II.** *(Firsthand source for §8's "bigger models
marginal".)*

#### §6.2.2.21 — Summary, Rel-19 CSI prediction
Over non-AI prediction: **0%~7.8% mean UPT / 3.8%~20.7% 5%-UPT (7 sources)**; over nearest-
historical up to ~10.6%. Complexity 0.05M–3000M FLOPs (19) vs non-AI 0.14M–107M. **10 sources see
higher AI gain under channel-est error / phase discontinuity** (robust to impairments).
Generalization Case 2 partial / Case 3 (mixed speeds) general. *(= your Phase-3 axis.)*

### §6.3 — Beam management (not skipped)

#### §6.3.1 — BM evaluation assumptions, methodology, KPIs
- **Inference (Fig 6.3.1-1):** Set-B measurements (now/historic) → model → **Top-1/N of Set A**
  (+ predicted L1-RSRP). NW- or UE-side.
- **Accuracy KPIs:** **Top-1 genie-aided** (largest L1-RSRP over all beams); **Top-1 %**,
  **Top-K/1 %** (genie Top-1 ∈ predicted Top-K), **Top-1/K %**; **CDF of L1-RSRP diff**;
  **accuracy with 1 dB margin** (predicted within 1 dB of genie). *(The "1 dB margin" KPI = the
  spec's own admission beam choice is forgiving — why multi-gNB accuracy doesn't help beams.)*
- **System KPIs:** UE throughput (CDF/avg/5%-ile); **RS overhead reduction = 1 − N/M** (BM-Case1
  Opt 1/2; BM-Case2 Cases A/B/B+, Figs 6.3.1-2/3/4); UCI/latency/power reductions.
- **★ Table 6.3.1-1 Baseline SLS — note FR2:** **FR2 @ 30 GHz; 120 kHz; 200 m ISD, 7-site
  3-sector; 80 MHz; gNB 32/64 Tx beams, array (4,8,2,1,1); UE 4/8 Rx beams, 2 panels; BS 40 dBm;
  UE 23 dBm; Dense-Urban macro.** Spatial 3 km/h; temporal 30/60/90/120 km/h with **UE trajectory
  models** (linear / smooth / random straight-line). LLS Table 6.3.1-2: CDL-D / A/B/C. *(Beam mgmt
  is FR2 mmWave — different band from your FR1 Munich; another reason it's out of scope.)*

#### §6.3.2 — BM Performance results
Per-source = **BM_Table 1–5** + **§6.3.2.1–4**. **→ Refer to the document.**

#### §6.3.2.5 — Summary, Beam management
- **BM-Case1 (spatial):** with **1/4 or 1/8 measurement/RS overhead**, AI reaches **96%~99% / 
  85%~98% of exhaustive avg throughput** and **95%~97% / 70%~84% of 5%-ile** (ideal measurements).
  Realistic: L1-RSRP quantization minor; measurement errors degrade AI *and* non-AI; quasi-optimal
  Rx beam some loss, random Rx large; variable Set B degrades (Opt 2C random = 20%–50% Top-1 loss).
- **BM-Case2 (temporal):** AI matches/beats non-AI; **longer prediction time → higher AI gain**;
  with rotation can gain (Tables 6.3.2.5-1/-2).
- **Generalization:** **NW-side** OK (gNB ~fixed); **UE-side** degrades on unseen gNB/Set-A/Set-B
  → fixed by mixed-data / fine-tune / **model switching.**
- **★ Thesis tie:** the **1/4–1/8 RS overhead for near-exhaustive throughput** + **1 dB margin
  forgiveness** corroborate experiment #2: position-aided pre-selection captures most of the LOS
  beam ceiling; beam choice is beamwidth-forgiving, so finer (multi-gNB) position ≠ more beam gain.

### §6.4 — Positioning accuracy enhancements (your other core use case)

#### §6.4.1 — Positioning evaluation assumptions, methodology, KPIs
- **No common AI/ML baseline model.** Methods: **(1) Direct (Fig 6.4.1-1):** measurements
  TRP0..N-1 → model → **UE location** *(= verbatim your loc head)*; **(2) Assisted** — multi-TRP
  (Fig -2) / single-TRP one-model (Fig -3) / single-TRP N-models (Fig -4) → intermediate
  measurement (ToA/RSTD/AoD/AoA/LOS-NLOS).
- **★ KPI = CDF percentiles of horizontal accuracy: 90% baseline + {50,67,80}% optional;**
  vertical optional. **"Target positioning requirements … are NOT defined for AI/ML-based
  positioning evaluation"** ⇒ **38.843 imposes NO target**; the <1m@90% / <10m@80% numbers are
  **TR 38.857 (conventional)** → cite as *context*. Complexity = **#params (×2 if complex) + FLOPs.**
- **Generalization:** different drops, clutter, sync error, Rx/Tx timing error, different InF
  scenarios, **SNR mismatch**, time-varying clutter, channel-est error. *(= your geo/cross-scene.)*
- **★ Table 6.4.1-1 — InF-DH (prioritized; reuses TR 38.857):** **18 BSs square lattice; hall
  120×60 m (baseline)/300×150 m; height 10 m; gNB 24 dBm, array (4,4,2,1,1) single-sector FR1;
  penetration 0 dB; UE 1.5 m, 3 km/h; gNB 8 m; clutter high {60%,6m,2m}, optional {40%,2m,2m}.**
  Baseline = Rel-16/17 (DL-TDOA, Multi-RTT). **⚠ Scope flag: 38.843 positioning is INDOOR FACTORY
  (InF-DH), not outdoor dense-urban.** This thesis is **outdoor Munich** → the *<1m@90%* numbers
  are an indoor-factory result; your outdoor errors compare to **38.857 <10m@80% OUTDOOR / TS
  22.261 Service Level 1**, not InF's sub-metre. State this so the committee doesn't expect <1 m.
- **Model input:** **CIR** (delay+power+phase, largest) / **PDP** (delay+power) / **DP** (delay,
  smallest); dim **N_TRP × N_port × N_t**; sub-sample N'_t by strongest power; sampling 1/(N_f·Δf)
  = **8.14 ns** (FR1). Approach 1 (fixed N_TRP=18) / 2 (active TRPs); Table 6.4.1-2 complexity scaling.
- **Labels:** truncated Gaussian, zero-mean, std **L m**, truncated [−2L, 2L] (direct); LOS/NLOS
  = m% FN / n% FP. Training data synthetic per TR 38.901; UE grid (0.25/0.5/1.0 m) or uniform.
  **Fine-tuning** + label-free/label-based **monitoring** specified.

#### §6.4.2 — Positioning Performance results
Per-source = **POS_Table 1–5** + **§6.4.2.1–5**. **→ Refer to the document:** .1 data density · .2
generalization · .3 fine-tuning · .4 model-input-size · .5 non-ideal labels.

#### §6.4.2.6 — Summary, Positioning (KEY — corroborates your loc pillar firsthand)
- **★ Direct AI ≫ RAT-dependent:** InF-DH {60%,6m,2m} = **<1 m @90% vs >15 m conventional.**
  Direct ≈ assisted: **E_direct = (0.57~1.14) × E_assisted.** Assisted {40%,2m,2m} **<0.4 m vs
  >9 m**; {60%,6m,2m} **<1 m vs >15 m.** *(= your "DL beats classical, which breaks in NLOS".)*
- **Data-density → accuracy until saturation** *(= your data-scaling lever).*
- **Complexity:** lower-complexity model still hits <1 m (degraded) *(= your tiny 0.10M loc head).*
- **Generalization:** mixed-dataset, fine-tuning/re-training, model switching, label-free/-based
  monitoring *(= your cross-scene few-shot).* §6.4.2.3: error = multiplier × E_0 vs fine-tune size
  x% (x=1.3–2.5% → 3–11×; x=100% → 1.0–1.2×).
- **Non-ideal labels (§6.4.2.5 firsthand):** noisy NR-RAT labels help — **Src1 InF-DH{40%,2,2}:
  3.73→1.72 m @90%** (5k ideal + 20k noisy); **Src2 InF-DH{60%,6,2}: 13.76→8.72 m** (1k clean +
  350 NR-RAT, err ≤3.5 m); **Src3 InF-DH{40%,2,2}: 0.39→2.10 m** degradation (50% ideal + 50%
  DL-TDOA). **Semi-supervised** helps with scarce labels; robust for **L ∈ (0,5) m**, error ∝ L.
  *(= your label-efficiency / σ-head angle.)*

### §6 one-paragraph takeaway
§6 sets the **how-tested**: SLS on **statistical TR 38.901** (this thesis substitutes Sionna-RT
Munich), complexity = **real-value params + operations**, three KPI families — **CSI** (SGCS/NMSE
per-layer + throughput mean/5%-ile/CDF, baseline Rel-16 eType-II, Table 6.2.1-1 Dense-Urban-Macro
32-port FR1), **beam** (Top-1/Top-K genie accuracy + RS-overhead-reduction, Table 6.3.1-1 **FR2**
mmWave), **positioning** (horizontal CDF p90 + optional p50/67/80, **no AI/ML target**, Table
6.4.1-1 **InF-DH indoor factory**). The three **summaries** corroborate this thesis firsthand:
**§6.2.2.19** AI-CSI beats eType-II only **0.2–2% and sometimes negative at rank 1** (= your §4c is
the low end, not an outlier); **§6.3.2.5** beam choice is overhead-cheap + 1-dB-forgiving (= your
position-aided payback + accuracy-doesn't-translate-to-beams); **§6.4.2.6** direct AI positioning
**<1 m@90% vs >15 m in NLOS, data scales to saturation, fine-tuning fixes cross-scene, noisy
NR-RAT labels still help** (= every pillar of your loc story). Scope flags: rank-1 single-antenna
UE and outdoor Munich differ from the spec's rank-2/4 and indoor-factory positioning baseline.

---

## §7 Potential specification impact assessment — explained for dummies

**What this clause is.** §6 showed the AI *works*; §7 asks *"if we standardized it, what would we
have to add to the spec?"* — split by working group: **§7.1 PHY (RAN1)**, **§7.2 protocol
(RAN2)**, **§7.3 interoperability/testability (RAN4)**. Still hypothetical ("potential"), still a
study. No new numbers — an inventory of signalling/procedures each use case would need.

### §7.1 — Physical layer aspects (RAN1)

**§7.1.1 Common framework.** Performance-monitoring methods (inference-accuracy / system-
performance / **data-distribution = out-of-distribution + drift detection** / applicable-
condition), incl. monitoring an **inactive** model to decide whether to activate/switch to it.

**§7.1.2 CSI feedback (the key PHY clause — spec-aligned with this thesis).** Inventory:
- *Performance monitoring* — assistance signalling + metrics (intermediate SGCS, eventual
  throughput/hypothetical-BLER/NACK-ACK, legacy-CSI-based, data-drift); NW-side vs UE-side proxy.
- *Fallback* — co-existence/fallback between AI-CSI and legacy non-AI CSI mode.
- *NW/UE alignment* — quant/dequant + feedback message-size alignment (VQ format/segmentation; SQ
  granularity) via model pairing or standardized quantization.
- **★ Model input/output — Output-CSI-UE & input-CSI-NW, at least for the Precoding matrix:**
  **Option 1a** (spatial-frequency); **Option 1b** (**angular-delay domain projection**) **= THIS
  THESIS'S EXACT REPRESENTATION**, a *named candidate spec option*; Option 2a/2b = explicit channel
  matrix. **CSI Part 1 = CQI(1st codeword) + RI + Part-2-size; CSI Part 2 = generation-part
  output.** *(Your angular-delay codeword is Option 1b — the mainstream spec design. Strong cite.)*
- *Data collection* — UE-side (CSI-RS enhancement, assistance/data-category ID); NW-side (SRS/CSI-RS
  enhancement; ground-truth CSI = precoding/channel matrix; **format = scalar OR codebook-based
  eType-II-like**; RRC/L1). Type-3 sequential dataset delivery (UE→NW reconstruction; NW→UE generation).
- *CSI config/report* — NW configures payload size / rank restriction; UCI = Part1 (fixed) + Part2
  (dynamic); **CQI determination 1a/1b/1c (target/legacy) vs 2a/2b (reconstruction)**; CBSR beam
  restriction on the angular-delay basis.
- *Model pairing (Rel-19)* — Options 1–6 (reconstruction-ID / generation-ID / paired-ID / dataset-ID
  / training-session-ID / offline-transparent) + the Rel-19 inter-vendor spec-impact list.

**§7.1.3 Beam management.** Monitoring (Alt.1 beam-accuracy / Alt.2 link-quality / Alt.3 data-dist /
Alt.4 RSRP-diff; Table 7.2.3-1 compares), data collection (M1/M2/M3 RSRP+IDs; overhead reduction),
inference (Set-A indication, beam indication, predicted L1-RSRP). **★ Notable: RAN1 has NO consensus
to support UE location / moving direction / Rx-beam-shape as explicit assistance info** for a NW-side
beam model — i.e. the standard did *not* adopt "feed position into beam mgmt," exactly the
sensing→comms idea your experiment #2 explores outside the standardized path.

**§7.1.4 Positioning (your other core PHY clause).**
- *Functionality/model ID* — validity conditions (area/zone/scenario/time), capability (accuracy +
  latency), conditions/requirements (assistance signalling, RS configs, dataset).
- *Training-data generation* — ground-truth-label entity = **UE (known location) / PRU (Positioning
  Reference Unit) / network (gNB/LMF)**; label methods non-NR / NR-RAT-dependent / RAT-independent;
  + quality indicator + time stamp; **"User data privacy needs to be preserved."**
- *Data collection* — label + measurement + quality + RS configs + time stamps, per case (1/2a/2b/3a/3b).
- *Model monitoring* — **label-based** (output-vs-label stats) and **label-free** (measurement /
  output vs training-data stats); entity = UE (1/2a), gNB (3a), LMF (2b/3b). *"No consensus on
  whether monitoring metric will have spec impact."*
- *Model inference* — direct (2b/3b) input = **CIR/PDP (new) or RSRP/RSRPP/RSTD (existing)**;
  assisted (2a/3a) report = ToA/path-phase (new) or RSTD/LOS-NLOS/RSRPP; LMF reports carry
  **timing(+power)(+phase) of the channel response.**
- **★ Thesis tie:** your **network-side direct positioning from the comms codeword** sits between
  Case 3a/3b; novelty = input is the codeword not the spec's dedicated CIR/PRS. **σ-head (#5) → the
  label-quality / label-free monitoring / protection-level reporting hooks here.**

### §7.2 — Protocol aspects (RAN2) — *signalling mechanics, lighter touch*
- **§7.2.1.1 LCM signalling (Figs 7.2.1.1-1..4):** the §4.2 decisions made concrete — **NW-decision
  NW-initiated / NW-decision UE-initiated / UE-decision event-triggered / UE-autonomous**; the box
  is the §4.4 **Management** function.
- **§7.2.1.3 Data collection — Table 7.2.1.3-1:** existing NR methods + limits — **Logged/Immediate
  MDT, L3 meas, L1 CSI (≤1706 b PUCCH / ≤3840 b PUSCH), UE Assistance Info, Early meas, LPP**
  (RRC_CONNECTED, ~9 kB cap). **CP vs UP** transfer analysis: one RRC msg ≈ **9 kB** (≤16 UL segs →
  ~144 kB max) → datasets/models need more; OTT/CN/OAM termination + privacy weighed.
- **§7.2.1.4 Model transfer/delivery:** Solutions 1a/2a/3a (RRC/NAS/LPP) + 1b/2b/3b (user plane) +
  4a/4b (OTT/OAM); Tables 7.3.1.4-1..6 — recurring finding: **>45 kB models exceed current RRC
  segmentation → new SRB/segmentation + Xn/NGAP enhancements** (the concrete cost behind §8's "no
  consensus on model delivery").
- **§7.2.1.5–7** UE capability / applicability (reactive vs proactive) / NW→UE dataset-param sharing
  (non-OTA vs OTA, "tens of KB to hundreds of MB"). **§7.2.2/2.3/2.4** = per-use-case function-to-
  entity mapping.

### §7.3 — Interoperability & testability (RAN4) — the two-sided-model crux
**Goal:** tests proving an AI UE/gNB **meets/exceeds existing minimum requirements** — *"avoid that
a UE can pass the test but perform poorly in the field."*
- **§7.3.2.3 Reference block diagrams** for **1-sided** (Fig 7.3.2.3-1) and **2-sided** (Fig
  7.3.2.3-2): a TE (signal gen + AI functions + verification) drives a DUT.
- **★ §7.3.2.4 Test encoder/decoder for the 2-sided model (the hard problem):** to test a UE's
  *encoder* the TE needs a matching *decoder* (and vice-versa) — but the real decoder is the gNB-
  vendor's proprietary model. Four options: **Opt 1** DUT provides decoder; **Opt 2** infra-vendor;
  **Opt 3** fully specify decoder in standard; **Opt 4** TE vendor builds from a RAN4 spec (Table
  7.3.2.4-1 compares spec effort / IP / complexity / forward-compatibility). Feasibility study
  (pp.288–294): used **ONNX v1.16+** / PyTorch for models, **NumPy `.npy`** for datasets (layout
  **N × 2(I/Q) × n_subbands × n_ports × n_layers**). **Key finding:** encoders *can* train against
  another vendor's frozen decoder, **but SGCS swings 30–50% by dataset alignment** → a common/mixed
  dataset is needed. **A high-complexity decoder is compatible with CNN & Transformer encoders**; two
  low-complexity encoders tested — **Transformer @ 3.63 MFLOPs, CNN @ 4.14 MFLOPs** — converged
  ±1–3.5% on the mixed dataset.
  - **★ Thesis tie:** your **CsiNet+ is a CNN encoder in exactly this low-MFLOP regime** — the spec's
    own study says CNN/Transformer encoders interoperate with a common decoder *if the dataset is
    aligned*. It also crystallizes why two-sided models are hard to *certify* (the test-decoder
    problem), a deployment obstacle separate from whether the model works — another firsthand strand
    behind §8's CSI no-consensus.
- **§7.3.2.5–9:** test-data generation (synthetic 38.901 baseline, field optional), generalization
  tests (one per UE capability, static baseline), AI/ML processing-capability, post-deployment
  handling (Option 2 post-activation monitoring prioritized). **§7.3.3/3.4/3.5** per-use-case test
  metrics (CSI throughput vs SGCS/NMSE; beam RSRP/Top-1/Top-K; positioning ground-truth-vs-reported,
  CIR/PDP, ToA/RSTD).

### §7 one-paragraph takeaway
§7 inventories the cost of standardizing each use case. **§7.1.2** names your exact CSI output —
**Option 1b angular-delay precoding matrix**, CSI Part 1 (CQI+RI) + Part 2 — as a mainstream spec
option. **§7.1.4** places your network-side direct loc between Case 3a/3b, with PRU-generated labels
and label-free monitoring (your σ-head's home). **§7.2** shows the signalling reality (≈9 kB RRC cap;
>45 kB models break segmentation). **§7.3** exposes the **test-encoder/decoder problem** unique to
two-sided models, whose feasibility study finds CNN/Transformer encoders at **3.6–4.1 MFLOPs**
interoperate with a common decoder given an aligned dataset — the regime your CsiNet+ lives in, and
another concrete reason two-sided CSI stalls at certification.

---

## §8 Conclusions — the capstone, explained for dummies

The whole 303-page study distilled. Read this clause first if you ever re-open the doc.

**General framework (studied, uncontested):** collaboration **Levels x/y/z**, **functionality- vs
model-ID-based LCM**, selection/activation/deactivation/switching/fallback, functionality + model
identification, data collection, performance monitoring, model-ID **Types**, applicability
reporting, **additional-conditions consistency**, model-delivery **Cases**. Rel-19: **MI-Option 2
and MI-Option 5 NOT pursued**; **model-delivery Cases z2, z3, z5 deprioritized** (verbatim: **risk
of proprietary design disclosure, burden of offline cross-vendor collaboration, no benefit vs Case
y, extra 3GPP-network storage**) — the *deliver-a-model-over-the-air* options were mostly dropped.

**★ The three use-case verdicts (the asymmetry that mirrors your thesis exactly):**

1. **CSI compression — NO RAN1 CONSENSUS for normative work.** Verbatim reasons: **"Trade-off
   between performance and complexity/overhead"** + **"Issues related to inter-vendor training
   collaboration."** Rel-19: **study COMPLETE from RAN1 perspective**; most SGCS gain with **<10M-
   FLOP, <1M-param encoder**; **recommend Case 0** (Cases 2/3 as enhancements); inter-vendor
   **Direction A (sub-options 4-1, 3a-1) and Direction C feasible**; *if pursued*, spec impacts =
   model-pairing + inference aspects (target-CSI type, CQI/RI, payload, quant codebook, UCI mapping)
   + NW/UE data collection. *(Firsthand source for "AI-CSI gain doesn't justify two-sided
   complexity" — now fully verified, incl. Rel-19.)*

2. **CSI prediction — NO consensus** (verbatim: **"Lack of results on the performance gain over
   non-AI/ML based approach and associated complexity"**); Rel-19 study complete, improvement **"with
   increased complexity."**

3. **Beam management — RECOMMENDED for normative work** (BM-Case1 spatial + BM-Case2 temporal, DL Tx
   beam, UE- and NW-side; + data-collection/inference/monitoring/LCM signalling).

4. **Positioning — RECOMMENDED for normative work.** Verbatim: both direct and assisted **"can
   significantly improve the positioning accuracy compared to existing RAT-dependent positioning
   methods"** (InF-DH). Specify signalling for data collection, measurement enhancements, monitoring.

**★ The capstone for your thesis (cite §8 as authoritative):** 3GPP's bottom line splits **exactly
along your thesis's axis** — AI/ML is **standardization-worthy for POSITIONING (and beam management)
but NOT for matched CSI COMPRESSION** (gain-vs-complexity + inter-vendor collaboration). Strongest
possible external validation of experiment #1: **DL wins on the positioning/ISAC axis; competitive-
but-not-dominant on pure CSI sum-rate.** Pair §8 (verdict) with §6.2.2.19 (rank-1 0.2–2%/negative =
*why* CSI got no consensus) and §6.4.2.6 (<1 m vs >15 m NLOS = *why* positioning got recommended).

**Document close — Annex A (change history):** V0.0.0 skeleton (2022-05) → **V18.0.0 = Rel-18 study
output (2023-12)** → **V19.0.0 (2025-09) = this file**, a CR ("FS_NR_AIML_air_Ph2") adding the Rel-19
CSI-prediction subsections, inter-vendor study, temporal Cases, model-structure feasibility, refreshed
§7/§8. *(Confirms the lineage in [[3gpp-kpi-targets]]: j00 = Rel-19, supersedes i00/Rel-18.)*

### Whole-document one-liner
TR 38.843 is a **non-normative RAN1 study** that built a **common AI/ML framework** (LCM,
collaboration levels, functional architecture) and tested it on **three use cases** — and its
**final verdict (§8) recommends AI/ML positioning and beam management for standardization but
reaches no consensus on two-sided CSI compression** (gain-vs-complexity + inter-vendor collaboration
+ the test-decoder problem). **This thesis instantiates two of those use cases** (Option-1b angular-
delay two-sided CSI compression + network-side direct positioning from the comms codeword); the
standard's own evaluations corroborate every empirical pillar of the work, and its §8 split mirrors
the thesis's headline message.
