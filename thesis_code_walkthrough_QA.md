# CSI-ISAC Thesis — Code Walkthrough Q&A Log

A running log of the questions I (Fernando) asked while reconnecting to the codebase,
with the answers, so I can re-read them anytime while writing the thesis. Organized by
the file/topic being discussed. Newest topics appended at the bottom.

Companion documents:
- Orientation map (top-down project state): `C:\Users\javid\.claude\plans\csi-isac-thesis-session-composed-key.md`
- This file: the detailed per-question walkthrough log.

Passages marked **📐 THEORY BOX** are standard background — signal-processing, linear-algebra or
information-theory material that is prerequisite to the discussion but not specific to this thesis. They are
set apart so that the main line of the text carries only what concerns the project's own design decisions,
code and results; a reader who already knows the background can skip every box without losing the thread.

Reading order we're following through the pipeline:
`sionna_rt_gen.py` (+ runner `rt_localization_data_gen.py`) → `data_feed.py` → `multitask_ae.py` → `multitask_train.py`.

---

## Topic 1 — `rt_localization_data_gen.py` cfg: why `n_taps = 64`?

**Q:** Why is `n_taps = 64`? What's the math reasoning?

**A — the delay-domain math.** The channel is measured as a wideband CFR: `n_sub = 1024`
complex samples across `bandwidth = 100 MHz`. An IFFT over subcarriers (`cfr_to_delay`)
turns it into the delay domain ("taps"). Two numbers govern the tap grid:

- **Tap spacing (delay resolution):** $\Delta\tau = 1/B = 1/(100\times 10^6) = 10\text{ ns} \;\Leftrightarrow\; \Delta d = c\,\Delta\tau = 3.0\text{ m}$ of path length per tap.
- **Total window (all 1024 taps):** $\tau_{\max} = N_{\text{sub}}/B = 1024/(100\times 10^6) = 10.24\ \mu\text{s} \;\Leftrightarrow\; \sim 3070\text{ m}$ of excess path (huge overkill).

The key move is **`normalize_delays=True`** (in `_cfr_chunked`/`cfr_to_delay`): it shifts the
first arriving path to **tap 0**, so we don't spend taps on the absolute propagation delay
(a UE 300 m away = 1 µs = 100 taps of pure delay we don't care about). We only need to cover
the **delay spread** (excess delay of the multipath relative to the first arrival). Keeping 64 taps:

$$64 \times 10\text{ ns} = 640\text{ ns} \;\Leftrightarrow\; 192\text{ m of excess path beyond the first arrival.}$$

Why 640 ns / 192 m is right for this scene: urban macro/micro RMS delay spreads are ~tens to
low-hundreds of ns; UEs are within `sector_r_max = 300 m`, so reflections can't add much more
than ~200 m of excess path before decaying to noise. The generator's docstring reports the
measured result: **~93% of channel energy sits in the first 64 taps** at 100 MHz urban.
Truncating past that discards noise-floor tails, not signal.

Two bonus reasons it's *exactly* 64:
1. **Square image.** `n_ant = 64` (8×8 UPA) and `n_taps = 64` → after `angular_dft_upa` the CSI
   is a **64×64 angle-delay map**, a clean 2-channel (real/imag) square "image" for the CsiNet+ CNN
   (CsiNet lineage used 32×32 at lower BW; scaled to 64 for 100 MHz).
2. **Free 16× pre-compression, near-lossless.** Raw CFR is 1024×64 complex; truncating to 64×64 is a
   16× size cut keeping ~93% energy — the AE then compresses *that* further. So `n_taps` is the first,
   physics-based compression stage before any learning.

**One-liner for the thesis:** *At 100 MHz the delay resolution is 10 ns (3 m/tap); with first-path
delay normalization, 64 taps span 640 ns / 192 m of excess delay, capturing ~93% of the urban
multipath energy for UEs within the 300 m cell — and 64 makes the angle-delay CSI a square 64×64 image.*

---

## Topic 2 — Aerial figure of the gNB azimuth + illuminated wedge(s)

**Q:** Give me an aerial-view figure of the scene highlighting the azimuth and wedge covered by the
single/multiple gNBs, with colors. (Follow-up: do it on the *rendered scene with buildings*.)

**A — what was built.** New tool `src/scene_wedge_map.py` (matplotlib; Sionna optional):
- Reads `meta.json` (real gNB geometry: `gnb_pos`, `gnb_azimuth_deg`, `sector_span_deg`,
  `sector_r_min/max`, or the multi-gNB `gnbs` list) + a sample of the REAL kept-UE `xy` from the shards.
- Draws each gNB as a colored triangle, its boresight arrow, and a translucent coverage **wedge**
  (azimuth ± span/2, radius r_min..r_max) in the same color; multi-gNB adds gNB–gNB baselines.
- Secondary gNBs (aimed via `look_at`) get their boresight from the `pos → look_at` bearing.
- `--buildings` overlays the scene building footprint (grey), rastered by the same `indoor_flags`
  roof-above test used to label UEs indoor/outdoor — true world (meter) coordinates, so wedges align exactly.

Run:
```
mamba run -n venv python scene_wedge_map.py --data_dir data/<folder>              # fast, no GPU
mamba run -n venv python scene_wedge_map.py --data_dir data/<folder> --buildings  # with buildings (needs venv/Sionna)
```
Outputs in `src/results/figures/`: `wedge_map_<dataset>.png` and `wedge_map_<dataset>_buildings.png`.

**What the figures show / confirm.**
- **Single gNB (100k):** 120° sector at az=235°, r_min=30 m inner notch, r_max=300 m outer arc; the real
  UE cloud fills exactly the wedge and, with buildings, **threads between the blocks** (UEs sit on
  streets/open ground — the "drop blocked UEs" logic in action). gNB is on a rooftop at the built-area edge,
  boresight into the dense interior → the NLOS geometry the thesis exploits.
- **3-gNB triangle (`munich_3gnb_tri_config`):** three colored wedges overlapping a common patch, arrows
  converging on the UE centroid, dashed baselines forming a genuine **non-collinear triangle** straddling
  the cloud. Visual proof of the GDOP fix (the old `munich_3gnb_config` was collinear → rank-deficient
  multilateration → unfair classical TDOA/RTT).

**Caveat:** the grey layer is a building-occupancy raster (roof-above test on a 360×360 grid), not a
photorealistic Mitsuba render — a clean footprint map, not a textured 3D view. An oblique photo-render was
avoided because overlaying world-coordinate wedges through a perspective camera is inexact.

---

### Topic 2b — GDOP proof: why the non-collinear triangle gNB layout fixes classical localization

**Q:** There are UEs inside buildings, right? We place 3 gNBs in a non-collinear triangle "for the GDOP
fix." Is there a mathematical proof that this configuration helps localization methods? Fully develop it,
and tie it to the code. *(Math throughout the doc is written in LaTeX — render in a markdown/LaTeX viewer.)*

**Indoor UEs.** Yes — Munich datasets include UEs *inside* building volumes (each UE carries an
indoor/outdoor label; see `rt-datagen-progress.md`). Those deep-NLOS/indoor UEs are the hardest cases —
worst single-anchor error (~44 m) and exactly where a 2nd/3rd anchor helps most.

> **🟢 The whole idea in one breath (read this first).** To locate a phone we measure things like *how
> far* it is from each antenna (range) and/or *in what direction* it lies (angle). Each measurement carves
> the map into a "the phone is somewhere on this line/ring" band. Where the bands **cross** is the
> estimate. If the bands cross at a nice wide angle (like a `+`), the crossing is a tight little dot →
> accurate. If they cross at a shallow, glancing angle (like `╳` almost flattened into `=`), the crossing
> smears into a long streak → inaccurate. **GDOP is just a number that measures "how good is the crossing
> angle of my measurement bands."** Antennas in a straight line all give bands that are nearly parallel →
> terrible crossing → huge error. Antennas arranged in a fat triangle around the phone give bands crossing
> at healthy angles → tight error. That is the entire proof; everything below is making that precise.

#### Setup

UE at unknown position $\mathbf{p}=(x,y)$. Anchors (gNBs) at known $\mathbf{a}_k=(x_k,y_k)$,
$k=1,\dots,M$. Unit line-of-sight vector from anchor $k$ to the UE:

$$
\mathbf{u}_k \;=\; \frac{\mathbf{p}-\mathbf{a}_k}{\lVert \mathbf{p}-\mathbf{a}_k\rVert}
\;=\;(\cos\theta_k,\ \sin\theta_k),
$$

with $\theta_k$ the bearing from anchor $k$ to the UE.

> **🟢 In plain words.** $\mathbf p$ is the phone's unknown $(x,y)$. $\mathbf a_k$ is antenna $k$'s known
> spot. $\mathbf u_k$ is just **an arrow of length 1 pointing from the antenna straight at the phone**.
> "Bearing $\theta_k$" = the compass direction of that arrow. $(\cos\theta,\sin\theta)$ is the standard way
> to write a unit arrow using its angle. Nothing deep here — we're just naming the geometry.

#### Range (ToA/RTT) measurement model

Each anchor measures range $r_k=\lVert\mathbf{p}-\mathbf{a}_k\rVert+n_k$, noise
$n_k\sim\mathcal N(0,\sigma^2)$ i.i.d. The gradient of the measurement w.r.t. position is exactly the
unit LoS vector:

$$
\frac{\partial r_k}{\partial \mathbf{p}}
=\frac{\mathbf{p}-\mathbf{a}_k}{\lVert\mathbf{p}-\mathbf{a}_k\rVert}
=\mathbf{u}_k=(\cos\theta_k,\ \sin\theta_k).
$$

Key geometric fact: **each range measurement's sensitivity to position is a unit vector pointing along
that anchor's bearing.**

> **🟢 In plain words.** "Range" = distance from antenna to phone, which we get from time-of-flight
> ($\text{distance}=c\times\text{time}$). It's noisy, so we write measured range = true range + a random
> wiggle $n_k$ ($\mathcal N(0,\sigma^2)$ just means "bell-curve noise of typical size $\sigma$";
> "i.i.d." = each antenna's noise is independent and same-sized).
> The "**gradient**" $\partial r_k/\partial\mathbf p$ answers: *if the phone moves 1 cm, how much does the
> measured distance change, and in which direction of motion does it change fastest?* Answer: distance
> changes fastest when the phone moves **directly toward or away** from the antenna, and doesn't change at
> all when it moves **sideways** (tangentially). That "fastest-change direction" is exactly the arrow
> $\mathbf u_k$. So a range measurement only "sees" motion along its own arrow — remember this, it's the
> reason a straight line of antennas fails.

#### Jacobian, Fisher information, and GDOP

Stack the $M$ measurements into the geometry matrix

$$
H=\begin{bmatrix}
\cos\theta_1 & \sin\theta_1\\
\cos\theta_2 & \sin\theta_2\\
\vdots & \vdots\\
\cos\theta_M & \sin\theta_M
\end{bmatrix}\in\mathbb R^{M\times 2}.
$$

For Gaussian noise $\sigma^2 I$, the Fisher Information Matrix and the Cramér–Rao bound are

$$
J=\frac{1}{\sigma^2}H^\top H,
\qquad
\operatorname{Cov}(\hat{\mathbf p})\ \succeq\ J^{-1}=\sigma^2\,(H^\top H)^{-1}.
$$

**GDOP** — RMS position error per unit ranging error:

$$
\mathrm{GDOP}=\sqrt{\operatorname{tr}\!\big((H^\top H)^{-1}\big)},
\qquad
\text{RMS position error}=\sigma\cdot\mathrm{GDOP}.
$$

> **🟢 In plain words — the jargon, decoded.**
> - **$H$ (the "geometry matrix" / Jacobian):** just a table. One row per antenna, and each row is that
>   antenna's arrow $\mathbf u_k$. So $H$ is literally "the list of directions my antennas look at the
>   phone from." All the geometry of the layout lives in this table.
> - **Fisher Information $J$:** a measure of *how much the measurements tell you*. More information = tighter
>   estimate. Think of it as the "sharpness" of the knowledge. It's built as $H^\top H$ (the table times
>   itself), scaled by how clean the measurements are ($1/\sigma^2$: less noise → more info).
> - **Cramér–Rao bound (the $\succeq$ line):** a law of statistics saying *no honest estimator can beat
>   this accuracy* — the best possible error covariance is the **inverse** of the information,
>   $J^{-1}$. Lots of info ⇒ small inverse ⇒ small error. It's the theoretical "speed limit" for accuracy.
> - **GDOP (Geometric Dilution of Precision):** boils that whole error matrix down to **one number** =
>   "how many meters of position error do I get per meter of ranging error, purely because of antenna
>   geometry." GDOP = 1 is ideal; GDOP = 10 means a 1 m timing error blows up into 10 m of position error.
>   `tr(...)` ("trace" = sum of the diagonal) and the square root are just the bookkeeping to turn the 2×2
>   error matrix into that single RMS number.
>
> So the punchline of this block: **position error = (measurement noise) × (GDOP)**, and GDOP depends
> *only* on the table of antenna directions $H$. Now we just ask: what layouts make GDOP small vs huge?

#### Evaluate $H^\top H$ and its determinant

$$
H^\top H=
\begin{bmatrix}
\sum_k\cos^2\theta_k & \sum_k\cos\theta_k\sin\theta_k\\[2pt]
\sum_k\cos\theta_k\sin\theta_k & \sum_k\sin^2\theta_k
\end{bmatrix}.
$$

By Lagrange's identity,

$$
\det(H^\top H)
=\Big(\sum_k\cos^2\theta_k\Big)\Big(\sum_k\sin^2\theta_k\Big)-\Big(\sum_k\cos\theta_k\sin\theta_k\Big)^2
=\sum_{k<l}\sin^2(\theta_k-\theta_l).
$$

Since $\operatorname{tr}(H^\top H)=\sum_k(\cos^2\theta_k+\sin^2\theta_k)=M$ and
$(H^\top H)^{-1}=\operatorname{adj}(H^\top H)/\det(H^\top H)$,

$$
\boxed{\;\mathrm{GDOP}^2=\operatorname{tr}\!\big((H^\top H)^{-1}\big)
=\frac{\operatorname{tr}(H^\top H)}{\det(H^\top H)}
=\frac{M}{\displaystyle\sum_{k<l}\sin^2(\theta_k-\theta_l)}\;}
$$

The entire geometry dependence is the sum over anchor *pairs* of the squared sines of their
**bearing separations** as seen from the UE.

> **🟢 In plain words.** Don't panic at the algebra — only the final boxed result matters, and it's
> beautiful and simple:
> $$\mathrm{GDOP}^2=\frac{M}{\sum_{k<l}\sin^2(\theta_k-\theta_l)}.$$
> - $M$ = number of antennas (top: more antennas → smaller GDOP → better; makes sense).
> - The bottom sum runs over every **pair** of antennas ("$k<l$" just means "count each pair once").
>   For each pair it takes $\sin^2(\text{angle between the two arrows})$.
> - **$\sin$ of the angle between the arrows is the key.** Two arrows $90^\circ$ apart: $\sin90^\circ=1$,
>   maximum — a perfect `+` crossing. Two arrows pointing the same way (or exactly opposite),
>   $0^\circ$ or $180^\circ$: $\sin=0$ — no crossing, useless. So the bottom of the fraction is literally a
>   score of *"how spread out are my viewing angles."* Big spread → big denominator → **small GDOP** →
>   accurate. No spread → denominator near zero → **GDOP explodes** → hopeless.
>
> ("Determinant" and "trace" and "Lagrange's identity" are just the machinery that turns the 2×2 matrix
> into this one clean fraction — you can trust the boxed result without following every step.)

#### Collinear vs. triangle — the result

**Collinear anchors.** If UE + all anchors lie on one line, every $\theta_k$ is equal (or $\pi$ apart),
so $\sin^2(\theta_k-\theta_l)=0$ for all pairs:

$$
\det(H^\top H)\to 0
\quad\Longrightarrow\quad
\mathrm{GDOP}\to\infty .
$$

$H^\top H$ is rank-1: all sensitivity vectors $\mathbf u_k$ share one axis, giving **zero information
transverse to the line**. The error ellipse is infinitely elongated perpendicular to the anchor line —
the "collinear, area $\to 0$, range error $\sim 230$ m" regime in memory.

> **🟢 In plain words.** "Collinear" = all the antennas sit on one straight line (that's what the old
> `munich_3gnb_config` did — gNB1 and gNB2 were mirror images of gNB0, so all three fell on a line). Then
> every antenna's arrow points along roughly the same axis, so every angle-between-arrows is $\approx0$,
> so the denominator collapses to $0$ and **GDOP → ∞**. Intuitively: the antennas can all tell you *how far
> along the line* the phone is, but **none of them can tell you which side of the line** it's on — you have
> no leverage in the sideways direction. The "error ellipse" (the cloud of plausible positions) becomes an
> infinitely long cigar pointing across the line. "Rank-1 / unobservable / singular" are all just fancy
> ways of saying "one whole direction of the map is invisible to these measurements."

**Non-collinear (equilateral) triangle.** $\mathrm{GDOP}^2$ is minimized when bearing separations are
near $90^\circ$; for $M=3$ the optimum is bearings $120^\circ$ apart:

$$
\sum_{k<l}\sin^2(\theta_k-\theta_l)=3\sin^2(120^\circ)=3\cdot\tfrac34=\tfrac94,
\qquad
\mathrm{GDOP}=\sqrt{\tfrac{3}{9/4}}=\frac{2}{\sqrt3}\approx1.155 .
$$

The isotropic (circular) floor: position error $\approx1.155\times$ ranging error. Going from
$\det\to0$ to a fat triangle ($\det\propto$ triangle area $0\to35366$) moves GDOP from $\infty$ down
toward $1.155$ — why the measured range/TDOA error collapsed $\sim 230$ m $\to$ $\sim 23$ m.

> **🟢 In plain words.** Now spread three antennas evenly *around* the phone, $120^\circ$ apart (a fat
> equilateral triangle with the phone in the middle — exactly what `munich_3gnb_tri_config` builds). Every
> pair of arrows is now $120^\circ$ apart, $\sin120^\circ$ is near its max, the denominator is as big as it
> gets, and GDOP drops to its **best-possible value $\approx1.155$** — meaning position error is only ~1.15×
> the ranging error, and it's the *same in every direction* ("isotropic" = a round error blob, not a cigar).
> "$\det \propto$ triangle area" is the neat geometric fact: a flat/collinear triangle has area $\approx0$
> (bad), a fat triangle has large area (good) — so **triangle area is basically a visual proxy for GDOP
> quality.** That's why the memory note tracks "area $0\to35366$": it's watching the geometry go from
> degenerate to healthy, and the range error falls from ~230 m to ~23 m as a direct consequence.

#### Two refinements

- **TDOA vs ToA.** DL/UL-TDOA use range *differences*, so rows become
  $\mathbf u_k-\mathbf u_{\text{ref}}$; collinearity still kills $\det$, but TDOA is worse-conditioned
  than two-way ToA/RTT (fewer independent rows; reference-anchor noise in every equation). Consistent
  with Multi-RTT/ToA beating TDOA in the §6.4.1 matrix.
- **Bounds classical, not the learned net.** GDOP/CRB governs geometry-based estimators (AoA/ToA/TDOA
  trilateration). The learned fingerprinting net maps CSI $\to$ xy through a learned multipath prior, so it
  is not bounded by $H^\top H$; its multi-gNB gain comes from *disambiguating deep-NLOS UEs* (new info),
  which is why multi-gNB was decisive on Munich but NULL on high-LOS DeepMIMO. **Cite GDOP for the
  classical baselines; do not over-claim it for the DL estimator.**

#### Where this lives in the code

- **`exp/classical_loc_baseline.py::crlb_block`** (def L526; FIM loop L548–570) builds exactly this FIM by
  accumulating $J\!J^\top/\sigma^2$ per anchor and reports $\sqrt{\operatorname{tr}(\mathrm{FIM}^{-1})}$
  (L570). Per-anchor Jacobians are the unit-vector gradients above: azimuth
  $\tfrac1d[-\sin\phi,\cos\phi]$, elevation $-\tfrac{dz}{r^2}[\cos\phi,\sin\phi]$, ToA-range
  $\tfrac{d}{r}[\cos\phi,\sin\phi]$ (L536–539). The guard
  `if np.linalg.det(FIM) < 1e-9: degen += 1; continue` (L568) is the "$\det\to0\Rightarrow$ GDOP $\to\infty$"
  branch — it literally counts geometrically unobservable (near-collinear / single-range) UEs.
- **`exp/classical_loc_baseline.py::_toa_trilaterate`** docstring (L504–511) flags that in the *legacy*
  3-gNB shard the anchors are **exactly collinear** (gNB1/gNB2 opposite-side mirrors of gNB0), so
  range-only multilateration is rank-deficient — "ToA-only is reported only to expose this GDOP point."
- **The fix — `sionna_rt_gen.py::munich_3gnb_tri_config`** (def L206) keeps gNB0 as primary and places
  gNB1, gNB2 at **base + 120° and base + 240° around the UE-region centroid** (L230–233), i.e. the
  equilateral layout hitting the $\mathrm{GDOP}=2/\sqrt3$ floor. Legacy `munich_3gnb_config` (L168) is
  the collinear mirror layout. Runner `rt_munich_3gnb_data_gen.py` selects it via `GEOM=tri` (L53–60),
  writing the `_tri` dataset suffix.

**Result sign / cross-ref:** POSITIVE for classical baselines (collinear→triangle: triangle area
$0\to35366$, range/TDOA $\sim 230$ m $\to$ $\sim 23$ m); NULL-for-the-DL-net caveat as above. Memory:
`classical-loc-baseline.md` (TRIANGLE regen note), `deepmimo-cross-simulator.md` (GDOP hypothesis
REFUTED for the multi-gNB DL gain → real lever is single-anchor *ambiguity*, not anchor count).

**One-liner for the thesis:** *For range/TDOA positioning the CRB gives
$\mathrm{GDOP}^2=M/\sum_{k<l}\sin^2(\theta_k-\theta_l)$; collinear anchors send every bearing-difference
to $0$, so $\det(H^\top H)\to0$ and $\mathrm{GDOP}\to\infty$ (the transverse coordinate is unobservable),
whereas a non-degenerate triangle (bearings $\sim120^\circ$ apart) reaches the isotropic floor
$\mathrm{GDOP}=2/\sqrt3\approx1.155$ — which is why the triangular gNB layout collapsed classical range
error from $\sim 230$ m to $\sim 23$ m.*

#### Extension: the AoA+ToA fused FIM (the method actually reported)

> **🟢 Why this extra section exists.** Everything above assumed each antenna only measures **distance**
> (range). But a real 5G antenna array can *also* measure **direction** (the angle the signal arrives
> from, "AoA" = angle of arrival). Once you add direction, the story changes in an important way, so we
> redo the math with all three measurements an antenna actually provides: **azimuth** (left–right angle),
> **elevation** (up–down angle), and **range** (distance). Keep the earlier picture in mind — we're just
> giving each antenna a second kind of measurement band.

The pure-range proof above isolates the degenerate case, but the usable classical estimator in
`crlb_block` fuses **azimuth + elevation + ToA-range per anchor**. Redo the FIM with those three
measurements. Fix one anchor; UE at horizontal bearing $\phi$, horizontal range $d$, height drop
$dz$, 3D range $r=\sqrt{d^2+dz^2}$. Define the local **polar frame** at that anchor:

$$
\mathbf{u}=(\cos\phi,\ \sin\phi)\ \ (\text{radial, along bearing}),\qquad
\mathbf{t}=(-\sin\phi,\ \cos\phi)\ \ (\text{tangential},\ \mathbf{t}\perp\mathbf{u}).
$$

> **🟢 In plain words — "polar frame."** At each antenna set up two directions: **radial** $\mathbf u$ =
> "toward/away from the antenna" (along the arrow), and **tangential** $\mathbf t$ = "sideways, at right
> angles to the arrow." Every kind of measurement pushes on exactly one of these two: a **distance**
> measurement is sensitive to *radial* motion (toward/away), while an **angle** measurement is sensitive to
> *sideways* motion (it notices when the phone slides left/right across your view). This split is the whole
> trick of this section.

The three measurement gradients (exactly the code's Jacobians, L536–539) decompose cleanly onto this
frame — **azimuth is purely tangential; elevation and ToA-range are purely radial**:

$$
\nabla\phi=\frac1d\,\mathbf{t},\qquad
\nabla(\text{el})=-\frac{dz}{r^2}\,\mathbf{u},\qquad
\nabla r=\frac{d}{r}\,\mathbf{u}.
$$

So the single-anchor FIM is a sum of rank-1 outer products that lands on **orthogonal** axes:

$$
J_k=\frac{1}{\sigma_{az}^2 d^2}\,\mathbf{t}\mathbf{t}^\top
\;+\;\underbrace{\Big(\frac{1}{\sigma_{el}^2}\frac{dz^2}{r^4}+\frac{1}{\sigma_d^2}\frac{d^2}{r^2}\Big)}_{\displaystyle \lambda_r}\,\mathbf{u}\mathbf{u}^\top
\;=\;\lambda_t\,\mathbf{t}\mathbf{t}^\top+\lambda_r\,\mathbf{u}\mathbf{u}^\top,
\qquad
\lambda_t=\frac{1}{\sigma_{az}^2 d^2}.
$$

Because $\{\mathbf u,\mathbf t\}$ is orthonormal, $J_k$ is **diagonal in the polar frame** with
eigenvalues $\lambda_r,\lambda_t$ and

$$
\det J_k=\lambda_r\lambda_t>0\quad\text{for any single AoA-bearing anchor.}
$$

> **🟢 In plain words — the payoff.** A single antenna that measures **both** distance and angle now pins
> down the phone in **both** directions at once: distance fixes toward/away, angle fixes sideways. So one
> such antenna alone already gives a proper 2-D fix (a small blob, not a cigar) — "full-rank / determinant
> $>0$ / observable" all mean "no invisible direction left." Contrast the range-only case, where a lone
> antenna only knew "somewhere on this ring" and you *needed* well-spread partners to break the ambiguity.
> **This is the key result:** with angle measurements, putting the antennas on a straight line is no longer
> fatal — each one is self-sufficient.

**This is the crucial difference from range-only:** one AoA(+ToA) anchor is *already full-rank* — azimuth
pins the tangential direction, range/elevation pins the radial one — so collinearity **cannot** create a
singularity. The single-anchor error ellipse has semi-axes

$$
\sigma_{\text{radial}}=\lambda_r^{-1/2}\approx\frac{\sigma_d\,r}{d},\qquad
\sigma_{\text{tangential}}=\lambda_t^{-1/2}=\sigma_{az}\,d ,
$$

i.e. the classic **cross-range blur** $\sigma_{az}\,d$: angular error times range. This is why the
single-gNB AoA estimator is observable (matches the ray/height-plane solver) and why its error grows with
range and with poor angular resolution — not with anchor collinearity.

> **🟢 In plain words — "cross-range blur."** The sideways error from an angle measurement is
> $\sigma_{az}\times d$ = (angle uncertainty in radians) × (distance to the phone). Same reason a laser
> pointer's dot is tiny on a nearby wall but huge across a stadium: a small angle wobble becomes a big
> sideways spread when the target is far. So an angle-based fix is sharp up close and fuzzy far away, and
> sharper when the antenna array can resolve angle finely. The distance ("radial") error $\sigma_d\,r/d$ is
> separate and comes from timing precision. The error blob is these two effects as its two axis lengths.

**Multi-anchor fusion.** The full FIM is $J=\sum_k J_k=\sum_k(\lambda_{t,k}\mathbf t_k\mathbf t_k^\top
+\lambda_{r,k}\mathbf u_k\mathbf u_k^\top)$ and $\mathrm{GDOP}=\sqrt{\operatorname{tr}(J^{-1})}$ (code:
`sqrt(trace(inv(FIM)))`, L570). Now geometry enters as **conditioning, not rank**: adding anchors at
diverse bearings mixes independent $\{\mathbf u_k,\mathbf t_k\}$ frames and shrinks the composite ellipse,
but even a collinear AoA set stays invertible. So:

- **Range-only / TDOA:** $J_k=\lambda_{r,k}\mathbf u_k\mathbf u_k^\top$ is rank-1 → collinear ⇒ singular ⇒
  GDOP $\to\infty$. **The triangle is existential.** (This is the `det(FIM)<1e-9` degeneracy branch, L568,
  and the `_toa_trilaterate` warning, L504–511.)
- **AoA+ToA fused:** each $J_k$ is full-rank → always observable. **The triangle improves conditioning but
  is not existential.** It still helps (diverse bearings tighten the tail and de-bias NLOS via redundancy),
  which is why multi-gNB helped the fused estimator too — just far less dramatically than it "un-broke" the
  range-only case.

> **🟢 In plain words — the bottom line of the whole topic.** Two regimes:
> 1. **Distance-only (range / TDOA):** a straight line of antennas is *broken* — one direction of the map
>    is invisible, error → ∞. The triangle **rescues** it. Triangle = do-or-die.
> 2. **Distance + angle (AoA+ToA):** every antenna already gives a full 2-D fix, so a straight line still
>    works. The triangle just makes it **sharper and more robust** (especially in NLOS, where reflections
>    lie and having spread-out viewpoints lets you outvote the liars). Triangle = nice-to-have.
>
> So when the thesis says "the triangle fixes GDOP," the dramatic ~230 m → ~23 m number is the *distance-only*
> story. For the real fused method it's a gentler improvement. The honest sentence to write: *"the old
> collinear layout unfairly crippled the distance-only baselines (rank-deficient geometry); the triangle
> makes every classical method a fair, well-conditioned comparator."*

**Takeaway for the thesis:** the GDOP-collapse headline ($\sim 230$ m $\to$ $\sim 23$ m) belongs to the
**range/TDOA** rows; for the **AoA+ToA** method the triangle is a conditioning/robustness improvement, and
the honest framing is "the collinear layout made the range-only baseline a strawman (rank-deficient); the
triangle makes every classical family a fair comparator." Code cross-ref: the three Jacobians and the
per-method FIM assembly are all in `crlb_block` (L558–564), which builds `aoa` (az+el), `aoa_toa`
(az+range), and `toa` (range-only) FIMs separately — the code literally instantiates all three cases of
this proof.

**One-liner (fused case):** *Adding an azimuth measurement makes each anchor's FIM
$J_k=\lambda_t\,\mathbf t\mathbf t^\top+\lambda_r\,\mathbf u\mathbf u^\top$ full-rank (tangential +
radial), so a single AoA+ToA anchor is already observable with error ellipse
$(\sigma_{az}d)\times(\sigma_d r/d)$; collinearity therefore only degrades conditioning for the fused
method, while it is fatal (rank-deficient) for range-only/TDOA — hence the triangle is a fairness fix for
the whole classical family and an existence fix for the range-only baselines.*

---

## Topic 3 — `sionna_rt_gen.py` radio config: downtilt, element spacing, antenna patterns

**Q:** Why is gNB downtilt 10.0°? In `build_scene`, why is vertical & horizontal spacing 0.5 for both
TX and RX? TX pattern is `"tr38901"` (3GPP?) single-pol V — do the UE's `iso` pattern and polarization
also match 3GPP specs?

### 3a. Downtilt = 10°
Downtilt tilts boresight below the horizon so the main beam lands on the served cell (not above
rooftops / into neighbor cells). 10° is chosen so the beam center hits the **middle of the UE sector**.
`_gnb_target_from_spec` computes where boresight meets the ground:

$$d = h_{\text{gNB}} / \tan(\text{downtilt}) = 27 / \tan(10^\circ) = 27 / 0.176 \approx 153\text{ m}$$

So boresight strikes the ground ~153 m out — inside the `r_min=30 … r_max=300 m` annulus, near center.

*(What's HPBW, and why bother? — student note.)* An antenna array doesn't radiate equally in all directions;
it concentrates energy into a main lobe pointed at boresight. The **half-power beamwidth (HPBW)** is the angular
WIDTH of that lobe measured between the two directions where the radiated power has dropped to HALF its peak
(−3 dB) — i.e. "how wide is the beam." We compute it here for a sanity check: boresight (the beam CENTER) is aimed
at ~153 m via the 10° downtilt, but a cell isn't a point — it's the 30–300 m annulus. HPBW tells us how far ABOVE
and BELOW that center the beam still delivers usable power, so we can check the beam actually COVERS the sector
rather than spotlighting one ring. A bigger array (more rows N, or wider spacing d = bigger aperture) → narrower
HPBW → more gain but less coverage; that trade-off is exactly what the number below quantifies.

The 8-row UPA elevation half-power beamwidth $\approx 0.886\,\lambda/(N d)$ with aperture $N d = 8\cdot 0.5\lambda = 4\lambda$, i.e.
$0.886/4 = 0.2215\text{ rad}$, then $\times 180/\pi \Rightarrow \approx 12.7^\circ$ (uniform ULA, $N d$ convention; $(N-1)d$ gives $\approx 14.5^\circ$). So a $10^\circ$ downtilt
illuminates depressions $\sim 4^\circ\text{--}16^\circ$ ($\approx 95\text{--}390$ m at half-power), covering the bulk of the sector; near UEs are
caught by the broad element pattern + sidelobes. 10° is also a textbook macro value (typical ~6°–15°).

### 3b. Element spacing = 0.5 (both arrays)
Sionna `PlanarArray` spacing is in **wavelengths**, so 0.5 = $\lambda/2$ **(half-wavelength)** — the universal
default lattice. Reasons:
- **No grating lobes:** spacing $\le \lambda/2$ → no repeated main lobes → unambiguous beamforming/angle estimation
  over the full $\pm 90^\circ$.
- **Max aperture without aliasing:** largest spacing that still avoids spatial aliasing → finest usable
  angular resolution per element.
It's a property of the element lattice, independent of array size (applies to the 64-el gNB and the
1-el UE alike; moot for the UE's single element but the correct default). At 3.5 GHz, $\lambda \approx 8.57$ cm →
$0.5\lambda \approx 4.3$ cm pitch → the $8\times 8$ UPA aperture $\approx 30\times 30$ cm, a realistic massive-MIMO panel.

### 3c. TX pattern `"tr38901"`, pol `"V"` — yes, 3GPP element
`"tr38901"` = Sionna's implementation of the **3GPP TR 38.901 Table 7.3-1** antenna element pattern:
directional base-station element (~8 dBi peak, 65° HPBW az & el, 30 dB front-to-back). It is **not**
frequency-specific — TR 38.901 defines one element pattern used across all bands (0.5–100 GHz), so it's
correct at 3.5 GHz. `polarization="V"` = single vertical pol → one port/element → 8×8 = 64 ports,
single-pol → **rank-1 source** (why dual-pol is a separate Tier-4 experiment). Directional 3GPP element
+ V pol = a faithful macro gNB.

### 3d. UE pattern `"iso"`, pol `"V"` — matches the standard UE convention
`"iso"` = **isotropic** element (0 dBi, unit gain all directions). Standard system-level UE modeling and
consistent with TR 38.901's baseline UE assumption (omnidirectional/isotropic 0 dBi), because a handheld
UE has unknown/random orientation — you don't bake in a directional pattern presuming an aim. `pol="V"`
keeps the single-antenna UE single-pol → `n_rx=1` → rank-1 downlink. So the UE side is 3GPP-consistent,
just deliberately simple; the `"cross"` (dual-pol) preset is the richer, still-3GPP-valid rank-2 alternative.

**Thesis caveat to name:** the gNB uses the *directional* 3GPP element (`tr38901`), but the UE uses `iso`
rather than a 3GPP UE panel with its own pattern/orientation distribution — a common, defensible
simplification; if a reviewer probes UE antenna realism, that's the honest simplification to disclose.

(Note: math throughout this doc is written in LaTeX — inline `$...$` and display `$$...$$` — for
pasting into the thesis; it renders in a markdown/LaTeX viewer, not the raw terminal.)

---

### Aside — `indoor_flags` (geometric indoor/outdoor label)
Shoots a **vertical ray straight up** from each UE `(x, y, ue_height)` with direction `+z` and asks
Mitsuba `scene.mi_scene.ray_intersect` whether it hits geometry: `is_valid()` = did it hit, `t` = distance
to the hit. Label: `indoor = hit AND (t < zmax)` — i.e. **True iff there's a roof/overhang directly above
the UE within `zmax` metres** (`zmax = cfg.roof_zmax`). It's a cheap **roof-above proxy**, not true
containment (it doesn't test surrounding walls), but it reliably flags under-roof positions. Uses only a
single geometry ray per UE (no full path tracing), so it's fast. Feeds the `indoor` flag in every shard
and the grey building raster in the wedge/sector figures (that raster is just `indoor_flags` on a grid).

---

## Topic 4 — `sionna_rt_gen.py`: `sample_positions`, scattering setup, solver flags (+ corridor/canyon removal)

### 4a. `sample_positions` — logic + math
Draws `n` UEs uniformly over the gNB's illuminated **annular sector** in polar coords, then -> Cartesian.
- **Azimuth:** $\text{az} \sim \mathcal{U}(\text{az}_0 - \text{span}/2,\ \text{az}_0 + \text{span}/2)$ (radians) — every bearing in the $120^\circ$ wedge
  equally likely.
- **Radius:** $r = \sqrt{\mathcal{U}(r_{\min}^2,\ r_{\max}^2)}$. This is the subtle bit = **area-uniform** sampling.
  If you drew $r \sim \mathcal{U}(r_{\min}, r_{\max})$ directly, points would pile up near the gNB, because a thin
  ring at small radius has far less area than one at large radius, so density would fall off as $\sim 1/r$.
  For constant density per $\text{m}^2$, the radial pdf must grow linearly with $r$ (more area at larger $r$).
  Since disk area $\sim r^2$, sampling $u \sim \mathcal{U}(r_{\min}^2, r_{\max}^2)$ and taking $r = \sqrt{u}$ gives exactly
  $\text{pdf}(r) \sim r$ on $[r_{\min}, r_{\max}]$ = spatially uniform.
- **Map to world:** $x = \text{gnb}_x + r\cos(\text{az})$, $y = \text{gnb}_y + r\sin(\text{az})$, clip to scene bbox.
- **Blocked UEs aren't filtered here** — they're ray-traced then dropped by the zero-power filter in
  `generate_batch`. Net: a spatially uniform UE cloud filling the wedge, no over-sampling near the base.

### 4b. Why the scattering setup (`_set_scattering`, `scattering_coefficient = 0.5`)
Sionna materials **default `scattering_coefficient = 0`** -> all reflections specular (mirror-like), and
the `diffuse_reflection=True` solver flag is then inert (no diffuse energy to trace). `_set_scattering`
writes a non-zero coefficient $S$ onto **every material**. In Sionna the **scattered power fraction is $S^2$**,
so $S=0.5 \to \sim 25\%$ of each reflection's power goes diffuse (Lambertian), $\sim 75\%$ stays specular. Why: real
urban surfaces (rough concrete/brick/plaster) scatter, they don't mirror. Pure-specular tracing under-
represents multipath, especially for deep-NLOS/indoor UEs reached mainly by scattered energy (with $S=0$
they'd be artificially sparse/weak or dropped as zero-power). Moderate diffuse scattering (a) makes the
CSI problem representative and (b) gives the loc head a richer, more position-specific fingerprint. 0.5 is
a deliberate middle ground — enough realism without washing out the specular structure beamforming needs.

### 4c. Solver flags (in `generate_batch`'s `solver(...)` + cfg)
- **`max_depth = 10`** — max interactions (bounces/transmissions) per ray. Higher depth reaches deeper
  shadow. 10 is high (quick traces use 3–5) because Munich has deep-street/indoor UEs only reachable after
  many bounces; cost (path count, time) grows with depth -> hence `batch_size`/`cfr_chunk` tuning to stay
  under Dr.Jit's $2^{32}$ tensor limit.
- **`los = True`** — include the direct LOS ray when the gNB–UE segment is unobstructed.
- **`specular_reflection = True`** — mirror reflections (dominant structured multipath).
- **`diffuse_reflection = True`** — the scattered paths enabled by the non-zero coefficient above (works
  together with 4b; one without the other is inert / specular-only).
- **`refraction = True`** — rays transmit *through* materials (walls/windows) -> what lets signal reach
  indoor UEs; without it indoor positions are nearly dark.
- **`synthetic_array = True`** — compute the 64-element array response **analytically** (trace once from a
  reference point, apply far-field steering phases) instead of tracing all 64 elements. Much faster; valid
  because the ~30 cm aperture is tiny vs propagation distances (plane-wave-across-array holds).
- **`seed = cfg.seed`** — fixes the RNG for the stochastic diffuse-scatter sampling -> reproducible runs.

---

## Topic 5 — Are the scattering config + solver flags 3GPP-consistent / realistic?

**Short answer:** they are NOT a literal instance of the 3GPP *statistical* channel model (TR 38.901 §7
GSCM), but they map faithfully onto 3GPP's *deterministic* branch — **TR 38.901 clause 8, the "map-based
hybrid" model** (see [[spec-scenario-grounding]]) — and use ITU-grounded material physics. So the setup
is a **realistic, standards-aligned deterministic (ray-traced) channel**, with a few tunable parameters
chosen by engineering judgment (defensible, but disclose them as choices, not spec-mandated constants).

Point by point:
- **Ray tracing as a paradigm:** 3GPP §7 (the usual link/system model) is geometry-based *stochastic* —
  it draws clusters/rays from distributions, no explicit geometry. Our Sionna-RT run is *deterministic*
  over the real Munich mesh, which is exactly what §8 (map-based hybrid) endorses. So we're in the §8
  lane, not the §7 lane. Correct and defensible, just a different (higher-fidelity) 3GPP tool.
- **Material EM properties:** Sionna's default ITU materials (concrete/brick/glass) use permittivity &
  conductivity from **ITU-R P.2040**, which 3GPP references. Standards-grounded.
- **Diffuse scattering model:** the scattering-coefficient mechanism is the **Effective Roughness (ER)
  model** (Degli-Esposti), the standard way to add diffuse scattering to RT and consistent with §8's
  intent. However **$S = 0.5$ is NOT a 3GPP-mandated value** — 3GPP doesn't fix it. Literature values for
  building facades at these bands span $\sim 0.2\text{--}0.7$; 0.5 is a reasonable mid-range choice. Disclose as a
  modeling parameter.
  - **Two distinct simplifications, disclose both.** (i) *Magnitude* — 0.5 is mid-range, fine (above).
    (ii) *Uniformity* — the SAME $S$ is written onto **every** material (`_set_scattering` loops all
    materials), which is the more simplistic part. Real surfaces differ: glass/metal are near-specular
    ($S\approx 0.1\text{--}0.2$), rough concrete/brick $\approx 0.3\text{--}0.5$, foliage strongly diffuse ($\approx 0.6\text{--}0.8$). Uniform $S$ therefore
    **compresses the real spread toward the middle** (over-scatters glass, under-scatters vegetation), and
    likewise leaves the ER **scattering pattern** (Lambertian vs directive $\alpha_R/\alpha_I$) and scattered-ray
    cross-pol at generic defaults. **Why it doesn't threaten the results:** the model learns the CSI→(chan,
    xy) map from whatever channel RT produces, so this is an *external-validity/representativeness* issue,
    not an internal inconsistency; and the bias direction is ~conservative (real material heterogeneity
    would make per-location multipath signatures *more* distinct → potentially easier loc, so our numbers
    aren't optimistic because of it). **Decision (2026-07-02):** disclose as a simplification in the thesis
    rather than run a per-material-S sensitivity ablation (compute not worth it for a disclosable caveat).
    A per-class-S ablation (glass 0.2 / concrete 0.4 / foliage 0.7) remains the rigorous defense if a
    reviewer pushes — noted as future work, not run.
- **`max_depth = 10`:** no spec-mandated depth; typical RT studies use 3–8. 10 is generous, justified to
  reach deep-NLOS/indoor UEs. Realistic but on the high side — again an engineering choice.
- **`refraction = True` (through-wall transmission):** the deterministic analogue of 3GPP's statistical
  O2I (outdoor-to-indoor) penetration-loss model. Consistent in spirit; here it's computed from geometry
  + material rather than drawn from a distribution.
- **`synthetic_array = True`:** a *computational* far-field approximation, not a channel-fidelity claim —
  valid because the ~30 cm aperture is tiny vs propagation distance. No 3GPP implication.

**Important caveat to disclose (from [[spec-scenario-grounding]]): diffraction is OFF.** The solver enables
specular + diffuse + refraction but NOT edge diffraction (Sionna supports it; it's simply not passed). Edge
diffraction around building corners is a real NLOS shadowing mechanism, so its absence is a known
simplification — some deep-shadow UEs that would receive a weak diffracted field instead rely purely on
scattered/reflected/refracted paths. Available-but-off is a deliberate, disclosable scope choice.

**One-line thesis framing:** *the RT channel is a deterministic instantiation of TR 38.901 clause 8
(map-based hybrid) with ITU-R P.2040 materials and Effective-Roughness diffuse scattering; the scattering
coefficient (0.5), interaction depth (10), and diffraction-off are engineering choices, realistic and
literature-consistent but not spec-mandated constants.*

---

## Topic 6 — CFR -> delay pipeline + the reshape/squeeze lines in `generate_batch`

### 6a. The math: `_cfr_chunked` -> `cfr_to_delay`
`_cfr_chunked` evaluates the ray-traced **channel frequency response (CFR)** on the wideband subcarrier
grid, returning `h` of shape `(B, n_rx_ant, n_gnb, 64, num_time=1, n_sub)` = a complex gain per
(UE, UE-port, gNB, gNB-antenna, time-snapshot, subcarrier). It's chunked over subcarriers only to bound
the Dr.Jit tensor (Topic on n_taps); the concatenation over the frequency axis is exact.

`cfr_to_delay(h_freq, n_taps)` turns frequency -> delay by an **inverse DFT along the subcarrier axis**,
then keeps the first `n_taps` taps:
$$h_{\text{delay}}[\dots, \tau] = \frac{1}{N} \sum_{k=0}^{N-1} H[\dots, k]\, e^{+j 2\pi k \tau / N}, \qquad \tau = 0,\dots,\texttt{n\_taps}-1$$
where $k$ indexes subcarriers, $N = \texttt{n\_sub} = 1024$. Each gNB antenna is transformed independently along
frequency (the antenna axis is spatial, untouched here; the subcarrier->delay transform is purely the
frequency dimension). Because the CFR was computed with `normalize_delays=True`, the first arriving path
sits at tau = 0, so energy concentrates in the leading taps and truncating to 64 keeps ~93% of it
(Topic 1). Result: `(B, n_rx_ant, n_gnb, 64, n_taps)` complex64 — the compact angle/delay CSI.

Physical reading: the CFR is what a wideband pilot measures (gain vs frequency); the IFFT resolves that
into resolvable multipath *taps* spaced $1/B = 10$ ns (3 m) apart — i.e. it separates the echoes by their
excess path length. That delay structure is the fingerprint both heads use.

### 6b. Lines 553–565: squeezing the structural singleton axes (the shape contract)
The raw tensor always carries five "structural" axes: UE-port (`n_rx_ant`), gNB (`n_gnb`), gNB-antenna
(64), time, delay/subcarrier. These lines drop the axes that are size-1 for a given dataset flavor, so the
stored `H` matches the convention `data_feed.py` expects.
- **553** `n_rx_ant = h.shape[1]` — read the UE-port count: 1 for single-pol V (rank-1), 2 for dual-pol
  "cross" (rank-2, Tier-4).
- **554** `h_freq = h[:, :, :, :, 0, :]` — index 0 of the **time** axis (there's a single snapshot) ->
  drops it -> `(B, n_rx_ant, n_gnb, 64, n_sub)`.
- **555** `h = cfr_to_delay(...)` -> `(B, n_rx_ant, n_gnb, 64, n_taps)` (the 6a transform).
- **556–565** conditional squeezes (indexing `[:, 0]` selects the lone element of an axis = removes it):
  - **560–563** `if n_rx_ant == 1` (single-pol UE): `h[:, 0]` drops the **port** axis ->
    `(B, n_gnb, 64, *)`; then **if `n_gnb == 1`** `h[:, 0]` drops the **gNB** axis -> `(B, 64, *)`. This is
    the legacy single-gNB single-pol shape, **byte-identical** to the pre-Tier-4 code (so every existing
    Munich dataset keeps its exact shape).
  - **564–565** `elif n_gnb == 1` (dual-pol, single gNB): `h[:, :, 0]` drops only the **gNB** axis (axis 2)
    -> `(B, n_rx_ant, 64, *)`, KEEPING the port axis (rank-2 needs both UE ports).
  - (`*` in the comments = the trailing axis: `n_sub` for `h_freq`, `n_taps` for `h`.)

**Why it matters (the on-disk contract):** these squeezes produce the exact `H.ndim` conventions the feed
branches on —
  - single-gNB single-pol -> `(M, 64, n_taps)`  (read by `build_multitask_feeds`)
  - multi-gNB single-pol  -> `(M, G, 64, n_taps)` (read by `build_multignb_feeds`, which checks `H.ndim==4`)
  - dual-pol single-gNB   -> `(M, 2, 64, n_taps)` (Tier-4 rank-2 path)
  - dual-pol multi-gNB    -> `(M, 2, G, 64, n_taps)`
So this block is precisely where the "shape contract" between the generator and `data_feed.py` is set.

### 6c. CSI-acquisition realism + 38.843 EVM alignment (the dense-full-band question)

**Q:** we compute the CFR over the whole 100 MHz on 1024 subcarriers, but 5G measures CSI on sparse
CSI-RS in specific resources and reports per-subband — does the dense full-band grid compromise results?
And does 3GPP require modelling: (1) pilot estimation error, (2) CSI-RS frequency sparsity, (3) subband
reporting granularity, (4) allocated bandwidth?

**A — the dense grid is NOT an illegitimate advantage.** The channel is delay-*bandlimited* (delay spread
~tens–low-hundreds of ns $\ll$ the 10.24 µs unambiguous window). By the frequency-axis sampling theorem you
only need subcarrier spacing $\Delta f \le 1/\tau_{\max}$; our 1024-pt grid is far denser than that, so it *faithfully
oversamples* the same finite tap set (Topic 1's 64 taps) — a Nyquist-adequate sparse CSI-RS pattern carries
essentially the same channel info (interpolate back with negligible loss). 1024 is a modelling convenience
(clean 64×64 square image) and the standard DL-CSI-feedback abstraction (CsiNet lineage operates on the
full angle-delay map). So "dense grid vs real CSI-RS density" is not a fidelity gap.

**The real idealization is error-free full-band acquisition.** What we skip: (1) pilot-based estimation
error, (2) CSI-RS sparsity+interp loss (subsumed in 1), (3) subband PMI granularity, (4) sub-BWP
allocation. For **relative** claims (DL vs classical, overhead-matched sum-rate, loc levers) this is fair —
both sides see the same representation; for **absolute** KPIs it's optimistic. The dominant *feedback*
bottleneck (quantized codeword overhead) IS modelled.

**Does 3GPP require (1)-(4)?** From the 38.843 CSI EVM Table 6.2.1-1 (captured in explainer
`38843-j00-walkthrough.md` §6.2.1): (1) **YES — "realistic channel estimation" + MMSE-IRC is the agreed
baseline** (ideal-CE optional); (3) **YES by construction** — model I/O is the precoding matrix *at subband
granularity*, benchmark = Rel-16 eType-II (inherently per-subband); (2) implicit in (1); (4) a *fixed*
assumption (10 MHz baseline emulating 40/100 MHz), not swept. **BUT** these are Study-Item alignment
assumptions for a *statistical 38.901 SLS*, not conformance mandates — and this thesis already deliberately
sits in 3GPP's *deterministic* lane (RT Munich, 64-elem single-pol-V, n_rx=1), a disclosed deviation. So
the right posture is: disclose deviations + align the cheap high-credibility pieces. The one a 38.843-aware
reviewer most expects is **(1) realistic channel estimation** — so we implemented it.

**What was built (2026-07-02, eval-only, no retraining):**
- `data_feed.add_estimation_noise(H, snr_db, seed)` — per-UE effective-CSI-RS-SNR complex-Gaussian noise on
  the RAW channel. **Distinct from `multitask_train.add_awgn`:** add_awgn = feedback-link noise on the
  *normalized encoder input* (loc log-mag cue stays clean); add_estimation_noise = *acquisition* pilot error
  BEFORE normalize/DFT, so it corrupts BOTH recon target AND the loc path-loss cue (physically honest for
  the joint ISAC claim). Verified: measured per-UE SNR hits target exactly across 4-decade UE energy spread;
  seed-reproducible.
- `build_multitask_feeds(..., est_snr_db=γ, est_seed=0)` — gated kwarg, injects after the degenerate-drop,
  before precoding/DFT/normalize; default `None` = ideal CSI, byte-identical.
- `exp/exp_realistic_ce.py` — loads the locked ideal-trained checkpoint, replays the exact test split,
  sweeps $\gamma \in \{\text{ideal}, 30, 20, 15, 10, 5\text{ dB}\}$, reports per-condition (all/LOS/NLOS) recon **NMSE + SGCS**
  (SGCS added = the other cheap 38.843 KPI) and loc **p50/p90**, plus Δ-vs-ideal. Headline op-point = 20 dB.
  `--smoke` = one γ. Writes `results/realistic_ce_sweep.json`.

**RESULT (ran 2026-07-02, 100k los15, joint_los15_az170.pt, eval-only, n=9968):** γ=ideal NMSE −9.05 dB /
SGCS 0.883 / loc p50 4.2 m / p90 9.8 m. Δ-vs-ideal: 30 dB +0.03 dB (sanity: clean pilots ≈ ideal); **20 dB
(nominal) +0.32 dB / SGCS −0.009 / loc FLAT (p50 4.2)**; 15 dB +0.92; 10 dB +2.36 / SGCS 0.801; 5 dB (knee)
+4.79 dB / SGCS 0.663 / loc p50 +1.3, p90 +3.2. **Two POSITIVE findings:** (1) the ideal-CSI headline is
optimistic by only a small, bounded margin — recon barely dents at the realistic 20 dB operating point
(<0.35 dB), degrading seriously only below ~15 dB; (2) **localization is strikingly robust to CE noise** —
p50 stays 4.2 m until 5 dB (+1.3 m), because the loc head reads a structural multipath fingerprint + log-mag
cue that per-UE-relative noise doesn't wash out → codeword positioning tolerates noisy acquisition, which
*strengthens* the ISAC claim. CAVEAT: eval-only on an IDEAL-trained ckpt = the pessimistic "deployed naive"
case; a CE-noise-trained model would be ≥ this robust. Optional follow-up: train+test matched at 20 dB (not
needed — the drop is small). Cross-ref `38843-csi-alignment`.

Cross-ref memory `38843-csi-alignment` (this is the Tier-1 realistic-CE piece) + `realistic-impairments-scope`.

### 6d. Stochastic 38.901 CDL generalization — does compression work on the SPEC channel? (DONE, VERIFIED)

**Q:** The 38.843 CSI EVM baseline is a *statistical* 38.901 channel, but we only trained/tested on ray
tracing (Munich RT, DeepMIMO). Does the compression model generalize to the stochastic spec channel? (And
the venv's Sionna 2.0 RT has no `sionna.channel` / no TF, so how do we even generate it?)

**A — build (Path A: reuse Sionna's validated CDL offline).** Loc is UNDEFINED on a stochastic channel
(clusters re-randomize per realization → no position→channel map), so this is **recon-only** — which
sharpens the thesis: *the comms half is channel-agnostic, the sensing half is RT-contingent* (the ISAC
trade). Stood up a separate offline env `chgen` (Sionna 0.19.1 + TF 2.15, CPU) = the original stochastic
stack. New top-level `cdl_data_gen.py` uses Sionna's *validated* `tr38901.CDL` (max compliance), configured
to mirror the RT geometry (8×8 single-pol-V UPA, 3.5 GHz, 100 MHz/1024 sc, DS=100 ns, first-path-normalized
delay, n_taps=64), writing the project shard contract with `xy=0`. (Gotcha: Sionna 0.19's `__init__` imports
`sionna.rt`→mitsuba→fatal LLVM-C.dll crash on Windows; stub `sys.modules["sionna.rt"]` before `import sionna`
— `channel` loads before `rt`, and CDL never touches ray tracing.)

**Recon generalization result (train-on-CDL/test-on-CDL, 10k, 1024b, $\eta=1/32$):** CDL-B NMSE **−8.2 dB**,
CDL-C **−11.1 dB** — vs Munich-10k −6.85, DeepMIMO-10k −9.9. So the AE compresses the stochastic 38.901
channel *comparable-to-better* than the ray-traced datasets at matched size. **Compression generalizes to
the spec channel** — closes the "only tested on ray tracing" gap for the comms half.

**Head-to-head vs faithful Rel-16 eType-II (@30 dB, K=8):**

```
profile   arm             bits   SGCS   NMSE dB   SE mean%
CDL-B     AI (expl:nmse)  1024   0.851   -8.54     83.5
CDL-B     Rel-16 eType-II  236   0.425   -2.53     39.2
CDL-C     AI (expl:nmse)  1024   0.914  -11.22     88.4
CDL-C     Rel-16 eType-II  236   0.594   -4.14     49.3
```

AI decisively beats eType-II on both — but at 4.3× the bits (1024 vs 236, unmatched overhead). So we ran the
**matched-overhead** comparison (code_bits=1, ~256 b vs eType-II 236 b):

```
profile   arm             bits   SGCS   NMSE dB   SE mean%  edge%
CDL-B     AI (expl:nmse)   256   0.724   -5.82     69.4      55
CDL-B     Rel-16 eType-II  236   0.425   -2.53     39.2      13
CDL-C     AI (expl:nmse)   256   0.852   -8.65     79.9      70
CDL-C     Rel-16 eType-II  236   0.594   -4.14     49.3      22
```

**The AI beats eType-II decisively EVEN AT MATCHED OVERHEAD** — the 1024-b lead was not an overhead artifact.
**This is the OPPOSITE of the Munich §4c finding** (where matched eType-II *≥* MSE-DL). Same eType-II code,
opposite verdict — so **the classical-vs-DL verdict is channel-dependent**: eType-II is a beam-SELECTION
codebook, efficient only on spatially-SPARSE channels (Munich NLOS eff-rank 2.2 → competitive at matched
bits); CDL-B is spatially RICH (eff-rank 5.4, 23 dense clusters) → eType-II's few beams structurally cap out
even at equal overhead → the AI's learned delay-domain compression wins. This is a stronger, more nuanced
contribution than either extreme, now shown on an independent stochastic spec channel. Caveat: eType-II
`param_comb=6` not swept (a 0.43-vs-0.72 gap is far too large for a config tweak to close). See
[[matched-overhead-classical-vs-dl]] "channel-dependent verdict" section.

**⚠ The fairness verification (nearly reported an inflated result — the lesson worth keeping).** eType-II's
low SGCS on CDL first looked like a possible *artifact* — a rank-1 LOS control channel registered only ~6%
energy in its top DFT beam, which seemed to mean eType-II's beam grid was misaligned with the Sionna-0.19
antenna ordering (unfairly handicapping it). Verification chain that *cleared* it: (1) beam-sparsity is
transpose-invariant (square 8×8 grid); (2) a **Munich** LOS eigenvector gives 2D-DFT top-1 = 0.058 —
*identical* to CDL's 0.06 — so "LOS isn't single-DFT-bin-sparse" is true for Munich too, where eType-II
demonstrably works (0.706); the single-bin peak is just a misleading metric (an 8-pt oversampled DFT spreads
a tone across bins). (3) The eType-II code is validated at 0.706 on Munich → its application to CDL is fair.
The *real* reason eType-II underperforms: **CDL-B's spatial effective rank is 5.4 vs Munich's 2.2** — CDL is
genuinely spatially richer (23 dense clusters), so beam-selection codebooks capture less, while the AI
exploits **delay-domain** compactness (70% energy in 8 taps) that eType-II ignores. (CDL-D LOS control:
top eigenvalue 0.95, eff-rank 1.1 → the pipeline produces physically correct rank-1 LOS.) **Lesson: a
single-bin DFT-beam peak is NOT an eType-II sparsity proxy; verify a suspicious baseline number against a
known-good control before reporting it.**

**Result sign:** POSITIVE (compression generalizes; AI ≫ eType-II on the spec channel *even at matched
overhead*, mechanism understood = channel spatial richness). Operating points to disclose: DS=100 ns,
rank-1 (n_rx=1); eType-II param_comb=6 not swept. Memory:
`38843-csi-alignment` (full detail + artifact paths). Artifacts: `cdl_data_gen.py`, `data/cdl_{B,C}_10000`,
`checkpoint/cdl/`, `results/cdl/{B,C}/csi_repr_results.json`.

---

## Topic 7 — Labeling: LOS (`_los_flags`) and ToA (`_first_path_toa`)

Both read the ray-traced **channel impulse response**: `_, tau = paths.cir(normalize_delays=False, ...)`.
`cir` returns `(a, tau)` = per-path complex **gains** and **delays**; both functions use only `tau`
(the `_` discards the gains), of shape `(n_ue, n_gnb, max_paths)`. Crucially `normalize_delays=False` here
= **absolute** propagation delays (seconds), NOT shifted to tap 0 — because both labels compare against, or
report, physical time-of-flight. (This is independent of the stored CSI, which uses `normalize_delays=True`;
the normalization only slides the delay axis and doesn't change these labels.)

For each (UE $i$, gNB $g$), the "first path" is $t_g = \min\{\,\tau[i,g] : \text{finite, positive}\,\}$ = the
arrival time of the **earliest ray** (NaN/empty if the anchor is unreached). $c = 299{,}792{,}458$ m/s.

### 7a. What is LOS, mathematically?
A UE is Line-of-Sight to a gNB iff an **unobstructed straight-line ray exists** between them. The code
tests this via delays. Define:
- **geometric delay** (straight-line time of flight): $\tau_{\text{geo}} = \lVert \mathbf{p}_{\text{gNB}} - \mathbf{p}_{\text{UE}} \rVert / c$,
  with $\mathbf{p}_{\text{UE}} = (x, y, \text{ue\_height})$, $\mathbf{p}_{\text{gNB}} = (x,y,z)$.
- **first-path delay:** $t_g = \min$ positive finite $\tau$ (earliest arriving ray).

Then: **LOS $\iff |t_g - \tau_{\text{geo}}| < \text{tol}_s$**  (with $\text{tol}_s = \texttt{los\_tol\_ns}\times 10^{-9} = 2$ ns).

Why this is exactly the LOS test: **any** reflected/scattered path travels a strictly longer route than
the straight line, so its delay is strictly greater than $\tau_{\text{geo}}$. The *direct* ray, if it exists
(nothing blocking), arrives at exactly $\tau_{\text{geo}}$. So:
- earliest arrival ~= geometric delay  ->  the direct ray got through  ->  **LOS**.
- earliest arrival noticeably later (first path is already a reflection)  ->  direct is blocked  ->  **NLOS**.

The tolerance in path-length terms is $c \cdot \text{tol}_s = 3\times 10^8 \cdot 2\times 10^{-9} = 0.6$ m — i.e. "the earliest ray's path
length equals the straight-line distance to within 0.6 m," a numerical-precision guard, not physics.
Formally, with **excess delay** $\tau_{\text{excess}} = t_g - \tau_{\text{geo}} \ge 0$: LOS $\iff \tau_{\text{excess}} < \text{tol}_s$.
Returns `(n_ue, n_gnb)` bool, squeezed to `(n_ue,)` for a single gNB (legacy shape).

### 7b. What is ToA, mathematically?
**Time of Arrival** = the absolute propagation delay of the first arriving path:
$\text{ToA}[i,g] = \min$ positive finite $\tau[i,g] = t_g$  (seconds); NaN if gNB $g$ is unreached.
Equivalently a **range estimate** $\hat{d} = c \cdot \text{ToA}$. Two regimes:
- **LOS:** $\text{ToA} = d/c$ exactly, so $\hat{d} = d$ = the true gNB–UE distance.
- **NLOS:** the earliest path is a reflection of length $L > d$, so $\text{ToA} = L/c$ and
  $\hat{d} = c\cdot\text{ToA} = L > d$ $\to$ a **positive ranging bias** $b = L - d \ge 0$.

That NLOS positive bias is kept **on purpose** (the docstring stresses it): it's precisely what makes
classical ToA/RTT/TDOA multilateration degrade in NLOS (each anchor over-estimates its range, so the
position fix is pulled off), which the classical baselines must exhibit to be a fair strawman.
`normalize_delays=False` keeps ToA absolute (a delay-normalized CIR would zero out the very quantity we
want). Emitted only when `cfg.save_toa=True`, stored per-(UE,gNB) as the `toa` shard key for
`classical_loc_baseline.py` / `positioning_matrix.py`.

**LOS vs ToA in one line:** LOS is the *boolean* "is the first path the geometric direct path?"
($|t_g - d/c| < \text{tol}$); ToA is the *scalar* first-path delay $t_g$ itself (true range/$c$ in LOS, range +
positive bias in NLOS). Both are built from the same earliest-arrival delay $t_g$.

=====================================================================================================
# FILE — `data_feed.py` (the consumer: shards on disk -> model-ready tensors)
=====================================================================================================

## Topic 8 — Overview: `build_multitask_feeds` (single-gNB) vs `build_multignb_feeds` (multi-gNB)

`data_feed.py` imports nothing from the project — it couples to the generator only through the FILE
FORMAT (`shard_*.npz` {H, xy, los, indoor[, toa]} + `meta.json`). Two orchestrators turn those files
into `(train, val, test)` PyTorch datasets. KEY POINT: they share ONE preprocessing skeleton; the
multi-gNB version just runs it PER ANCHOR and adds a reach mask + a keep-population rule.

### Shared skeleton (both functions), and where they diverge
| Step            | `build_multitask_feeds` (single)        | `build_multignb_feeds` (multi)                         |
|-----------------|-----------------------------------------|--------------------------------------------------------|
| Load            | `load_rt_shards` -> H (M,64,T)          | `load_rt_shards` -> H (M,G,64,T) (asserts 4-D)         |
| Select anchors  | —                                       | pick `G=n_gnb_use`; broadcast `los` if 1-D             |
| Reach           | implicit: drop near-zero norm UEs       | per-anchor REACH MASK (raw Frobenius); `keep_population`|
| Truncate delay  | optional `H[...,:n_taps]`               | same                                                   |
| CSI repr        | optional `precoding_matrix_repr` (1b)   | — (explicit only)                                      |
| Angular DFT     | `angular_dft_upa` once                  | `angular_dft_upa` PER anchor                           |
| Normalize CSI   | `normalize_csi` -> Hn, log_mag          | per anchor; ZERO unreached anchors (NaN-safe)          |
| Positions       | min-max to meta bounds                   | same (shared — one UE)                                 |
| Split           | `_split_indices_geo` / `_split_indices` | same                                                   |
| Standardize mag | on TRAIN only                            | per anchor on TRAIN-REACHED only                       |
| Emit            | 3x `MultiTaskDataFeed`                    | 3x `MultiAnchorDataFeed` (adds `mask`)                 |

### What each orchestrator returns (the Dataset __getitem__ output tuple)
- **single:** `(channel (2,Na,Nt), xy (2,))` + optional `mag (1,)` + optional `flags (2,) bool`.
  `channel` = real/imag as 2 conv channels; `Na=64` angular bins, `Nt=n_taps` delay taps.
- **multi:** `(channels (G,2,Na,Nt), xy (2,))` + optional `mag (G,)` + `mask (G,) bool` + optional flags.
  `mask[g]` = does this UE reach gNB g (so the model can fuse partial coverage / ignore unreached).

### Shared "basic functions" we'll dive into next (both reuse these)
`load_rt_shards`, `angular_dft_upa`, `normalize_csi`, `precoding_matrix_repr` (single-only), and the
split pair `_split_indices` / `_split_indices_geo`. The multi-gNB function is exactly these in a
per-anchor loop, plus: (a) a per-anchor reach mask from raw Frobenius energy, (b) `keep_population`
("primary" = keep UEs reaching gNB0 so the 1-vs-2-vs-3-anchor A/B compares the SAME UEs; "any" = keep
UEs reaching any used anchor, for coverage studies), and (c) forcing unreached anchors to finite 0 so the
model's mask-zeroing (`z * mask`) stays NaN-safe.

### Design principle (both)
Heavy preprocessing runs ONCE on the full array inside the orchestrator; the three Dataset instances
(train/val/test) are thin views that share the processed arrays and differ only by their `indices`.
Two anti-leakage rules baked in: positions min-maxed to fixed scene bounds (from meta, not per-split),
and log-magnitude standardized on TRAIN statistics only.

### Line-by-line — `build_multitask_feeds` (single-gNB)
(Equations in LaTeX; the code shape is `H \in \mathbb{C}^{M \times 64 \times T}`.)

1. **`assert csi_repr in ("explicit","precoding")`** — guard the one representation switch.
2. **`H, xy, los, indoor, meta = load_rt_shards(data_dir)`** — concatenate all `shard_*.npz`; `H` is the
   raw complex channel, `xy` the ground-truth positions, `los`/`indoor` boolean flags, `meta` the sidecar
   (array geometry + scene bounds).
3. **`if n_taps: H = H[..., :n_taps]`** — optional delay-axis truncation, keeping the first `T'` taps
   $H[:,:,0{:}T']$ (most channel energy is in the first few taps; cheaper input).
4. **degenerate-UE drop** — compute per-UE raw Frobenius energy
   $\lVert H_m \rVert_F = \sqrt{\sum_{a,t} \lvert H_m[a,t]\rvert^2}$, threshold at
   $\tau = \texttt{min\_norm\_frac}\cdot \mathrm{median}_m \lVert H_m\rVert_F$, and keep
   $\{m : \lVert H_m\rVert_F \ge \tau\}$. Fully-blocked/no-path UEs have $\lVert H_m\rVert_F \approx 0$;
   their normalized CSI is meaningless (recon NMSE divides by $\approx 0 \Rightarrow$ divergence — see
   memory `recon-nmse-zero-norm-bug`) and they carry no localizable signal.
5. **`if est_snr_db is not None: H = add_estimation_noise(...)`** — optional 38.843 realistic
   channel-estimation noise, injected on the raw channel at effective CSI-RS SNR $\gamma$ (dB) BEFORE any
   normalization, so both the recon target and the loc log-mag cue see the corrupted estimate. Default
   `None` = ideal CSI (byte-identical).
6. **Option-1b precoding branch** (`csi_repr == "precoding"`) — first stash the true energy
   $\texttt{orig\_fro}_m = \lVert H_m\rVert_F$, then replace $H$ with its per-subcarrier precoding matrix
   $H \leftarrow \texttt{precoding\_matrix\_repr}(H)$ (the precoding subspace a faithful eType-II
   quantizes). Done BEFORE the DFT because the per-subcarrier unit-norm step commutes with the unitary
   antenna transform.
7. **`if angular_dft: H = angular_dft_upa(H, n_tx_rows, n_tx_cols)`** — the 2D UPA-DFT of Topic 9,
   $H_{\text{ang}}[u,v,t] = \tfrac{1}{\sqrt{RC}}\sum_{r,c} H[r,c,t]\, e^{-j2\pi(ur/R + vc/C)}$,
   moving antenna $\to$ beamspace so the CSI is 2D-sparse in angle $\times$ delay.
8. **`Hn, log_mag = normalize_csi(H)`** — per-sample unit-Frobenius scaling + global-phase removal
   (Topic 10): $H_n = H_m / \lVert H_m\rVert_F$, then divide by the phase of the strongest bin; the
   discarded scale is saved as the path-loss cue $\ell_m = \log_{10}\lVert H_m\rVert_F$.
9. **`if csi_repr == "precoding": log_mag = log10(orig_fro)`** — in Option-1b the precoding rep is
   per-subcarrier unit-norm (near-constant Frobenius), so overwrite the loc cue with the ORIGINAL channel
   energy $\ell_m = \log_{10}\texttt{orig\_fro}_m$. The loc head is thus invariant to the recon-rep switch.
10. **position min-max** — normalize positions to the FIXED scene bounds from meta (not per-split, to
    avoid leakage): $\tilde{\mathbf{p}}_m = \dfrac{\mathbf{p}_m - \mathbf{p}_{\min}}{\mathbf{p}_{\max}-\mathbf{p}_{\min}}(hi-lo)+lo$.
11. **split** — `_split_indices_geo` (spatially-blocked, the anti-leakage audit split) or `_split_indices`
    (plain random permutation), returning disjoint index arrays `(tr, va, te)`.
12. **log-mag standardization on TRAIN only** — with $\mu=\mathrm{mean}_{m\in tr}\ell_m$,
    $\sigma=\mathrm{std}_{m\in tr}\ell_m$, transform every sample $\hat{\ell}_m = (\ell_m-\mu)/\sigma$.
    Train-only stats = no test leakage.
13. **emit** — pack the shared processed arrays into `common` and return three `MultiTaskDataFeed` views
    that differ only by `indices=tr/va/te`.

### Line-by-line — `build_multignb_feeds` (multi-gNB)
Same skeleton, run PER ANCHOR; here `H \in \mathbb{C}^{M \times G \times 64 \times T}` and $g$ indexes gNBs.

1. **`assert keep_population in ("primary","any")`** + **`load_rt_shards`**, then **`if H.ndim != 4: raise`**
   — hard-require the 4-D multi-gNB tensor (fail loudly if handed single-gNB data).
2. **`if los.ndim == 1: los = repeat(...)`** — tolerate a scalar-per-UE LOS flag by broadcasting it to
   $(M,G)$.
3. **anchor selection** — `G = n_gnb_use`, `H = H[:, :G]`, `los = los[:, :G]`; optional `n_taps` truncation.
   Choosing $G$ here (with a fixed keep-set, step 5) is what makes the 1-vs-2-vs-3-anchor A/B controlled.
4. **per-anchor reach mask** — raw Frobenius per (UE, anchor)
   $F[m,g] = \lVert H[m,g]\rVert_F$, then for each $g$ threshold against the median over UEs that anchor
   actually reaches: $\texttt{mask}[m,g] = \big(F[m,g] \ge \texttt{min\_norm\_frac}\cdot \mathrm{median}_{m': F[m',g]>0} F[m',g]\big)$.
   Computed on the RAW channel (physical energy) even though the later DFT is norm-preserving.
5. **keep-population rule** — `keep = mask[:,0]` (`"primary"`: reaches gNB0 — same domain as the single-gNB
   §3 run) or `mask.any(axis=1)` (`"any"`: reaches any used anchor — a coverage study). Drop the rest so
   every arm of the A/B sees IDENTICAL UEs; only gNB1's observation changes. Then print per-anchor reach
   fractions $\mathrm{mean}_m \texttt{mask}[m,g]$.
6. **per-anchor processing loop** — for each $g$: angular DFT $\to$ `normalize_csi` $\to$ per-anchor
   `log_mag[:,g]`. Crucially, **unreached UEs are forced to finite zero**: their raw channel is
   $\approx 0$ so `normalize_csi`'s phase reference is $0/0 = \text{NaN}$; setting $H_n=0$, $\ell=0$ there
   keeps the model's mask-zeroing $z \odot \texttt{mask}$ NaN-safe (since $\text{NaN}\cdot 0 = \text{NaN}$).
   The mask excludes them from the loss regardless.
7. **positions** — identical min-max to scene bounds; positions are SHARED (one UE, many anchors).
8. **split** — same `_split_indices_geo` / `_split_indices` on the kept population.
9. **per-anchor log-mag standardization on TRAIN-REACHED only** — for each $g$, compute
   $\mu_g,\sigma_g$ over $\{m \in tr : \texttt{mask}[m,g]\}$, standardize, and write the NEUTRAL value $0$
   wherever $\neg\texttt{mask}[m,g]$: $\texttt{mag}[m,g] = \texttt{mask}[m,g]\cdot (\ell_{m,g}-\mu_g)/\sigma_g$.
10. **emit** — pack (now including `mask`) and return three `MultiAnchorDataFeed` views, whose
    `__getitem__` yields `channels (G,2,Na,Nt)`, `xy (2,)`, `mag (G,)`, `mask (G,)` [+ flags].

**What are the extra gNBs FOR under `"primary"`?** A common point of confusion: if `keep = mask[:,0]`
only keeps UEs that reach gNB0, what do gNB1/gNB2 add? The answer is that *"reaches gNB0" is the entry
ticket, not an exclusivity condition* — the reach mask is per (UE, anchor), so a kept UE's row may be
`[True, True, True]`, `[True, True, False]`, or `[True, False, False]`. All three pass the filter
(`mask[:,0]=True`), but the loc head is fed `[z_0|z_1|z_2]`, `[z_0|z_1|0]`, or `[z_0|0|0]` respectively.
So the extra anchors are NOT there to add new UEs to the population — they add extra **observations /
viewpoints of the same gNB0-reachable UEs**, wherever those UEs are *also* reached. The gNB0 filter fixes
*who is in the experiment* (so the 1-anchor control is well-defined for everyone); the extra gNBs enrich
*what is known about each of them*. This is exactly where the gain comes from: a deep-NLOS UE that reaches
gNB0 only weakly/ambiguously but is seen *cleanly* by gNB1 gets disambiguated — which is why the p90 tail
collapses (65→37→25 m) while p50 barely moves, and why UEs reaching *only* gNB0 (row `[True,False,False]`,
zero benefit) dilute the average, making the reported lever tail-weighted.

The single-gNB path is a strict special case ($G=1$, no reach mask) — but kept as a SEPARATE function so
the §3 single-gNB numbers stay byte-identical and untouched by the multi-gNB machinery.

---

## Topic 9 — `angular_dft_upa`: the 2D UPA-DFT (antenna -> angle domain)

```python
def angular_dft_upa(H, n_rows, n_cols):
    *batch, n_ant, n_taps = H.shape
    assert n_ant == n_rows * n_cols
    Hg = H.reshape(*batch, n_rows, n_cols, n_taps)      # 64 -> physical 8x8 grid
    Hg = np.fft.fft2(Hg, axes=(-3, -2), norm="ortho")   # 2D spatial DFT over (row,col)
    return Hg.reshape(*batch, n_ant, n_taps).astype(np.complex64)  # flatten back to 64
```

### What it does (physics)
The gNB is an 8x8 UPA. A signal arriving from one direction (elevation $\theta$, azimuth $\phi$) hits the
array as a **plane wave**: the per-element phase varies LINEARLY across the panel — a ramp down the rows
set by elevation, a ramp across the columns set by azimuth. So a single propagation path = a **2D complex
sinusoid over the (row, col) grid**. A **2D DFT** turns each such sinusoid into a **peak at one (row-freq,
col-freq) bin** = a beam direction. Since an urban channel has only a few dominant clusters, the result is
**sparse in the angle domain** (energy in a handful of angular bins). That sparsity is (a) what makes the
CSI compressible (CsiNet's premise) and (b) a cleaner, position-specific fingerprint for localization
(the set of arrival angles depends on where the UE is).

### The math

**Intuition first — why a path becomes a peak, and what the 64 bins mean:**
- A plane wave from direction $(\theta, \phi)$ hits successive elements with a CONSTANT extra path length
  $d\sin(\text{angle})$ between neighbors, which is a constant PHASE STEP $\Delta = 2\pi(d/\lambda)\sin(\text{angle})$
  (path→phase: one wavelength $= 2\pi$ rad). Constant phase step across element index $c$ means the array
  values are $e^{j c \Delta}$ — a discrete complex sinusoid ($c$ plays the role of $t$, $\Delta$ is its
  angular frequency). So "phase varies linearly" and "the signal is a sinusoid" are the SAME fact: linear
  exponent = sinusoidal sequence.
- A DFT decomposes a sequence into pure sinusoids; its bins ARE sinusoids. A single-frequency input
  correlates strongly with the one matching bin and cancels (orthogonality) against all others → one path
  = one peak. Few urban clusters → few peaks → angular sparsity.
- The $8\times 8$ 2D DFT is therefore a bank of 64 orthogonal BEAMS tiling $(\sin\theta, \sin\phi)$ space: bin $(u,v)$
  points at a direction via $u/R = 0.5\sin(\theta)$, $v/C = 0.5\sin(\phi)$, and its complex value = amplitude
  and phase arriving from that beam ($\text{magnitude}^2$ = energy from there). The grid is uniform in $\sin(\text{angle})$,
  NOT in degrees (denser near broadside). This runs PER delay tap, so the output is a 64-angle $\times$ T-delay map.
- On-grid vs off-grid: $u = 4\sin(\phi)$ (with $C=8$, $d=\lambda/2$) is an integer only for the special angles
  $\sin(\phi) \in \{0, \pm 1/4, \pm 1/2, \pm 3/4, \pm 1\}$ (~0, ±14.5, ±30, ±48.6, ±90 deg). Those collapse to ONE
  clean bin; every other (real) angle sits between bins and leaks into neighbors (a concentrated Dirichlet
  blob, not a delta). The map stays sparse/concentrated — which is all recon and loc need. Finer bins
  (less leakage) require more antennas: bin spacing is $1/C$.
- Why $d = \lambda/2$: $f_{\text{spatial}} = (d/\lambda)\sin(\text{angle})$ and $\sin(\text{angle}) \in [-1,1]$, so half-wavelength
  spacing makes $f_{\text{spatial}} \in [-0.5, 0.5]$ = exactly ONE non-aliased period of the DFT frequency axis (the
  axis repeats every 1 cycle/element because $c$ is an integer: $e^{j 2\pi(f+1)c} = e^{j 2\pi f c}$).
  Every distinct angle → a distinct bin, no wraparound. Wider spacing aliases two angles onto one bin
  (grating lobes); narrower wastes resolution.

Reshape the 64 antennas to the physical grid $(R=n_{\text{rows}}=8,\ C=n_{\text{cols}}=8)$, then apply the unitary 2D DFT
per delay tap (the delay axis is untouched):
$$H_{\text{ang}}[u, v] = \frac{1}{\sqrt{RC}} \sum_{r=0}^{R-1} \sum_{c=0}^{C-1} H[r, c]\, e^{-j 2\pi(u r/R + v c/C)}$$
$(u, v)$ are the angular/**beamspace** indices. Each maps to a physical direction through the array
geometry: with half-wavelength spacing (Topic 3b), DFT bin $u$ corresponds to a spatial frequency
$u/R = (d/\lambda)\sin(\text{angle}) = 0.5\sin(\text{angle})$, i.e. the bins uniformly sample $\sin(\text{angle})$ space
(so they're uniform in $\sin(\theta)/\sin(\phi)$, NOT uniform in degrees). The 64 array-response vectors at the
DFT grid points form an ORTHONORMAL basis of $\mathbb{C}^{64}$, which is exactly why the DFT is the natural sparsifying
transform for a uniform array — it's "DFT beamforming" onto 64 orthogonal beams.

**Parseval / unitarity — the energy-preserving property (why `norm="ortho"` matters).** Because the DFT
grid vectors form an orthonormal basis, the transform matrix $F$ (built from `norm="ortho"`) is **unitary**:
$F^H F = I$. Applying a unitary map only ROTATES the coordinate vector — it preserves inner products and
hence the Frobenius norm (this is **Parseval's theorem**). Per delay tap, stacking the antenna vector
$\mathbf{h} \in \mathbb{C}^{64}$ and its beamspace image $\mathbf{h}_{\text{ang}} = F\mathbf{h}$:
$$\lVert \mathbf{h}_{\text{ang}} \rVert_2^2 = (F\mathbf{h})^H(F\mathbf{h}) = \mathbf{h}^H F^H F \mathbf{h} = \mathbf{h}^H \mathbf{h} = \lVert \mathbf{h} \rVert_2^2,$$
and summing over the untouched delay taps gives the whole-sample identity
$$\lVert H_{\text{ang}} \rVert_F = \lVert H \rVert_F .$$
So the total channel energy is **identical** in the antenna and angle domains — the 2D DFT just redistributes
that fixed energy from 64 antennas onto 64 orthogonal beams (concentrating it into a few, hence sparsity).
This is exactly why it is harmless to compute the raw-Frobenius reach mask / degenerate-UE drop (Topic 8)
and the `log_mag` path-loss cue (Topic 10) on EITHER side of the DFT: the number is the same. It also means
the per-sample unit-Frobenius normalization (Topic 10) COMMUTES with `angular_dft_upa` — normalizing then
transforming equals transforming then normalizing.

### Why the specific code choices
- **`reshape(64 -> 8x8)`** recovers the physical panel from the flattened antenna axis. It ASSUMES the
  stored antenna order is row-major matching `n_rows x n_cols` (the Sionna PlanarArray order, taken from
  `meta['n_tx_rows']/['n_tx_cols']`). If that ordering were wrong the angle map would scramble — a thing
  to keep in mind for cross-simulator data (DeepMIMO needed a row<->col convention fix, per memory).
- **`fft2` over axes `(-3,-2)`** = the two spatial axes only; the delay axis `(-1)` is left alone (it was
  already sparsified by the generator's subcarrier->delay IFFT). Net: H is now sparse in BOTH angle and
  delay = the 2D "angle-delay map".
- **`norm="ortho"`** = unitary DFT (scales by $1/\sqrt{RC}$). This is important beyond convention: a unitary
  transform PRESERVES Frobenius norm (Parseval), so it commutes with the later per-sample normalization
  and doesn't disturb the raw-Frobenius reach mask / log-mag energy cue. Energy is unchanged; only the
  BASIS rotates.
- **sign / DFT-vs-IDFT convention** doesn't matter for the model: forward vs inverse just flips which bin
  a given direction lands in; a sinusoid still collapses to a bin either way, and the CNN learns whatever
  fixed orientation is used. (Delay used IFFT, angle uses FFT — the mix is harmless.)
- **Works on any leading `*batch` dims**, which is why BOTH orchestrators reuse it unchanged: single-gNB
  passes `(M,64,T)`; multi-gNB passes each anchor's `(M,64,T)` slice in its per-anchor loop.

### Where it sits in the full representation
Generator: subcarrier -> delay (IFFT over frequency) = delay sparsity.
Feed here: antenna -> angle (2D DFT over the panel) = angular sparsity.
Together the stored/processed CSI is a **2D-sparse 64x64 angle-delay image** (real+imag = 2 channels),
the input both heads consume. `angular_dft=True` (default) turns this on; set False to keep the raw
antenna domain (rarely used; the angle domain is what makes CsiNet+ effective).

---

## Topic 10 — `normalize_csi`: per-sample scale + phase removal, and the log-mag distance cue

```python
def normalize_csi(H, eps=1e-12):
    M = H.shape[0]
    fro = np.linalg.norm(H.reshape(M, -1), axis=1)     # (M,)  ||H||_F per sample
    Hn = H / (fro[:, None, None] + eps)                 # 1) unit Frobenius norm
    flat = Hn.reshape(M, -1)
    idx = np.argmax(np.abs(flat), axis=1)               # strongest angle-delay bin
    ref = flat[np.arange(M), idx]
    ref_phase = ref / (np.abs(ref) + eps)               # e^{j*angle(ref)}
    Hn = Hn / ref_phase[:, None, None]                  # 2) global-phase removal
    log_mag = np.log10(fro + eps).astype(np.float32)    # 3) save the distance cue
    return Hn.astype(np.complex64), log_mag
```

Runs AFTER `angular_dft_upa`. It removes two physically-irrelevant nuisances from each CSI sample
(absolute scale, global phase) and stashes the discarded scale as a scalar for the loc head.

### 1) Per-sample Frobenius normalization  ($H_n = H / \lVert H\rVert_F$)
$\lVert H\rVert_F = \sqrt{\sum_{\text{all }(a,t)} |H_{a t}|^2}$ (`reshape(M,-1)` flattens each sample
to a vector, `norm axis=1`). Dividing gives unit-norm CSI. WHY: absolute channel gain swings by ORDERS OF
MAGNITUDE with distance/path-loss; for reconstruction the model should learn channel STRUCTURE (arrival
directions, delays, relative gains), not the overall scale. Normalizing (a) makes per-sample NMSE
scale-invariant, (b) puts all inputs on a comparable magnitude so training is stable, (c) matches how
eType-II feeds back a DIRECTION, not an absolute gain. Note: because the angular DFT is unitary, $\lVert H\rVert_F$
is identical before/after it (Parseval) — normalizing in the angle domain == normalizing the raw antenna
channel; only the strongest ENTRY is now a dominant beam/angle-delay bin rather than a raw antenna.

### 2) Global-phase removal  (make the strongest bin real-positive)
A common phase factor $e^{j\alpha}$ multiplying the WHOLE channel is arbitrary — it comes from the
absolute carrier/timing reference, not the geometry. $H$ and $e^{j\alpha} H$ are physically equivalent
(a beamforming precoder is invariant to a global phase; the reconstruction target shouldn't depend on it).
So it's a nuisance degree of freedom that would otherwise waste model capacity. Fix: pick a reference
entry, $\text{ref\_phase} = \text{ref}/|\text{ref}| = e^{j\angle(\text{ref})}$, and divide it out so that entry becomes REAL-POSITIVE.
All RELATIVE phases (the actual information) are preserved; only the arbitrary common rotation is pinned.

**Why the relative structure survives (the one-line proof).** Let the reference bin have phase $\beta$, so
$\text{ref\_phase} = e^{j\beta}$, and write each bin as $H[k] = |H[k]|\, e^{j\phi_k}$. Dividing EVERY bin by
the same $e^{j\beta}$:
$$H_{\text{new}}[k] = \frac{|H[k]|\, e^{j\phi_k}}{e^{j\beta}} = |H[k]|\, e^{j(\phi_k - \beta)}.$$
So the reference bin becomes $e^{j(\beta-\beta)} = e^{j0}$ = real-positive, and every other bin's phase is now
measured relative to it. Two things are untouched: (i) magnitudes, since $|e^{-j\beta}| = 1$ scales nothing
($|H_{\text{new}}[k]| = |H[k]|$); (ii) every pairwise phase difference, since the common $\beta$ cancels:
$$(\phi_i - \beta) - (\phi_j - \beta) = \phi_i - \phi_j .$$
Geometrically it is a RIGID rotation of the whole angle-delay map by the single angle $-\beta$: every point
spins by the same amount, so all internal angle/delay geometry is preserved and only the arbitrary global
orientation is pinned to a canonical one. (The strongest bin is just a numerically robust CHOICE of reference,
not a physically special one — any fixed reference removes the same one degree of freedom.)

**Why the STRONGEST |entry| as reference (not `[0,0]`):** robustness. The inherited `create_samples`
(legacy path) used `H[0,0]`; but in NLOS the `[0,0]` angle-delay bin is often ~0, so its phase is
numerically meaningless (0/0) and dividing by an ill-defined ~0 phase amplifies noise. `argmax|.|` always
lands on a bin with real energy, giving a stable, well-defined phase reference for every sample. (This is
the "loc-critical magnitude / phase caveat" from context-project.md sec 1.2 / 3.3.)

### 3) `log_mag` — the discarded scale, kept as the localization distance cue
$\text{log\_mag} = \log_{10}\lVert H\rVert_F$. The Frobenius norm we just divided out IS the received-power / path-loss
signal, which is monotone in gNB-UE distance — the single most useful cue for positioning. Normalization
DESTROYS it inside `Hn`, so we preserve it as a per-sample scalar returned alongside. `log10` because path
loss spans orders of magnitude and is naturally expressed in dB (log domain -> roughly linear, bounded
range, easy to standardize later). Downstream: `build_multitask_feeds` standardizes this on TRAIN stats
and feeds it to the loc head as `mag`. Net effect of the split: recon head gets clean scale/phase-free
STRUCTURE; loc head still gets the DISTANCE scalar it needs — "free ISAC from one codeword" depends on
this line existing.

### Numerical-safety + interplay with the reach mask
- `eps` guards both divisions against zero-norm / zero-reference samples.
- Single-gNB: `build_multitask_feeds` drops near-zero-norm UEs (`min_norm_frac`) BEFORE this, so no blow-up.
- Multi-gNB: an UNREACHED anchor has $\text{fro} \approx 0$ -> `argmax` over a $\approx 0$ array -> $\text{ref} \approx 0$ -> $\text{ref\_phase} \approx 0/\text{eps}$
  -> the phase division produces NaN. That is exactly why `build_multignb_feeds` FORCES unreached anchors to
  finite 0 right AFTER calling `normalize_csi` (the NaN-safety noted in Topic 8) so the model's `z * mask`
  stays finite. Cross-ref [[recon-nmse-zero-norm-bug]].

### Why not normalize per-antenna or per-tap?
That would rescale entries relative to each other and DESTROY the cross-antenna / cross-tap structure that
IS the information. Per-sample (whole-matrix) normalization removes only the global scale + phase while
leaving all internal relative amplitudes/phases intact.

---

## Topic 11 — The split functions: `_split_indices` (random) vs `_split_indices_geo` (blocked) + `_min_dist_to`

This is THE rigor pivot of the localization story: a random split is spatially LEAKY and reports an
optimistic ~5 m p50; the geographic split is the honest ~16-20 m p50. `split_mode` picks which.

### First, clear up a common confusion: "i.i.d. positions" ≠ "safe to split randomly"
`sample_positions` DOES draw each UE's $(X,Y)$ independently and uniformly — the *positions* are i.i.d.
But that is not the property a train/test split needs. What a split needs is that a **test UE be
statistically independent of the training SET**, and it is not — because of DENSITY, not the sampling law.
With tens of thousands of UEs in a scene a few hundred metres across, mean UE spacing is $\sim 1$ m, and
the channel is a smooth function of position: two UEs $1$ m apart see almost the same arrival angles,
delays, and blockers, so their CSI fingerprints are near-identical. A random split therefore puts
$\sim 8$ near-duplicate training UEs within $1$–$2$ m of every test UE, and the model can score well by
**interpolating memorised neighbours** instead of learning the scene. So: positions i.i.d. ✓, but the
generalisation test is dishonest ✗. The fix is to make the split respect geography, not UE identity.

### Mental model for `_split_indices_geo`: assign TILES of ground, not UEs
Instead of assigning individual UEs to splits, it assigns whole square **tiles** of ground to splits:
$25$ m tiles, one coin-flip per tile, every UE in a tile inherits that tile's split. A test UE then can
never share its $25$ m tile with a training UE, so within-tile interpolation is impossible. A $5$ m guard
band then drops the few test UEs sitting right against a tile border near a train UE. That is the whole
idea; the line-by-line below just implements it.

### `_split_indices` — plain random split (the leaky one)
```python
rng = np.random.default_rng(seed); idx = rng.permutation(n)
n_tr = int(n*split[0]); n_va = int(n*split[1])
return idx[:n_tr], idx[n_tr:n_tr+n_va], idx[n_tr+n_va:]
```
Shuffle all UE indices, slice 80/10/10. Simple and correct for i.i.d. data — but our UEs are NOT i.i.d.:
they're a DENSE spatial grid (~1 m spacing, tens of thousands of UEs in the wedge). So every test UE has
~8 training neighbours within 1-2 m. The model can then just **interpolate/memorize the local fingerprint**
and score ~5 m p50 that reflects MEMORIZATION, not generalization to unseen locations = **spatial leakage**.

### `_split_indices_geo` — spatially blocked split + guard band (the honest one)
```python
cell = np.floor(xy / block_m).astype(np.int64)              # (n,2) 25 m grid-cell coords
uniq, inv = np.unique(cell, axis=0, return_inverse=True)    # distinct cells; UE->cell map
score = rng.random(len(uniq))[inv]                          # ONE random score per CELL, broadcast to UEs
c0, c1 = split[0], split[0]+split[1]
tr = where(score < c0); va = where(c0<=score<c1); te = where(score>=c1)
# guard band:
d = _min_dist_to(xy[te], xy[tr]); te = te[d >= margin_m]
```
Two mechanisms:
1. **Cell-level assignment (block_m = 25 m).** `floor(xy/25)` buckets each UE into a 25x25 m cell. The
   trick is `score = rng.random(len(uniq))[inv]`: draw ONE uniform score PER UNIQUE CELL, then broadcast it
   to every UE in that cell via `inv`. So all UEs in a cell share a score -> share a split. A test UE
   therefore NEVER shares its 25 m cell with a training UE, so within-cell interpolation is impossible.
   (Consequence: the 80/10/10 fractions are over CELLS, so UE counts are only APPROXIMATELY 80/10/10.)
2. **Guard band (margin_m = 5 m).** Cell assignment still leaks at cell BORDERS: a test UE at the edge of
   its cell can be <5 m from a train UE in the abutting cell. `_min_dist_to(xy[te], xy[tr])` gives each test
   UE's distance to its NEAREST training UE; drop test UEs closer than `margin_m`. This removes residual
   cross-cell boundary leakage. The function prints how many test UEs were dropped by the guard band.

### `_min_dist_to` — chunked nearest-train distance (the math)
```python
for i in range(0, len(points), chunk):           # chunk = 500 test UEs at a time
    p = points[i:i+chunk]                          # (c,2)
    d = sqrt( ((p[:,None,:] - ref[None,:,:])**2).sum(-1) )   # (c, n_train) pairwise distances
    out[i:i+chunk] = d.min(1)                       # nearest-train distance per test UE
```
`p[:,None,:] - ref[None,:,:]` broadcasts to `(c, n_train, 2)` coordinate differences; square + sum over the
last axis = squared Euclidean distances `(c, n_train)`; `sqrt`; `min(axis=1)` = distance to the closest
training UE. **Chunking** (500 test UEs per pass) is purely to bound memory: the full
`(n_test, n_train, 2)` tensor would be enormous (e.g. 10k x 80k x 2). No scipy dependency.

### Why the specific numbers, and why it matters
- **block_m = 25 m**: big enough that no test UE can interpolate from a co-cell train neighbour, yet small
  enough to leave many distinct cells for a statistically meaningful 80/10/10 over cells.
- **margin_m = 5 m**: kills the near-boundary residue without discarding too much test data.
- **The result is the defensible thesis number.** Random-split ~5 m = leaky/memorized; geo-split ~16-20 m
  p50 single-gNB = honest generalization to unseen locations. Rule from the roadmap: **use geo-split for
  ALL localization headline numbers.** The same split reproduced the leakage gap on a second city (etoile)
  and defines the etoile-native floor in the cross-scene study. Cross-ref [[identifiability-diagnostic]],
  [[localization-analysis]], [[cross-scene-generalization]].
- **Defaults:** `build_multitask_feeds` defaults `split_mode="random"` (byte-compat with old runs), but the
  loc experiments pass `"geographic"`; `build_multignb_feeds` defaults `"geographic"`. `seed` only sets
  reproducibility (which cells fall in which split).

### Aside — what box are positions normalised to, and is the error in wedge- or scene-metres?
Targets are min-max normalised to the **tight bounding box of the actually-sampled UE cloud (the "wedge"),
NOT the full scene**. `sionna_rt_gen.py` seeds `xy_min/xy_max` from the Mitsuba scene bbox, but the
data-gen runner OVERWRITES them with the sampled UEs' own extent
($\texttt{xy\_min}=\min_m xy_m$, $\texttt{xy\_max}=\max_m xy_m$; e.g. `rt_localization_data_gen.py:133`),
and `data_feed.py:363` sets $xy_{\text{norm}} = (xy - \texttt{xy\_min})/(\texttt{xy\_max}-\texttt{xy\_min})$
into $[0,1]$. This box being small vs the whole scene is irrelevant: normalisation is pure feature-scaling
of the regression target. **The reported distance error is genuine physical metres, not "wedge-relative".**
The metric denormalises both prediction and truth back to metres first — $\texttt{denorm\_xy}$
(`data_feed.py:247`) computes $t\cdot(\texttt{xy\_max}-\texttt{xy\_min})+\texttt{xy\_min}$ — so the SAME box
scales the forward normalise and its inverse and cancels; $\lVert xy_{\text{pred}} - xy_{\text{true}}\rVert$
is a true Euclidean distance on the ground. "p50 = 16 m" = median UE mislocated by 16 physical metres.
The only place the wedge size enters is the trivial-baseline floor: a network that always predicts the
wedge CENTRE has bounded error $\approx$ half the wedge diagonal, so the "random-guess" reference scales
with wedge size — but the model's numbers are real metres.

---

## Topic 12 — `precoding_matrix_repr` (Option-1b target) + `precoding_layers_repr`

```python
def precoding_matrix_repr(H_delay, eps=1e-12):
    Haf = np.fft.fft(H_delay, axis=-1, norm="ortho")        # delay -> subcarrier
    col_norm = np.linalg.norm(Haf, axis=-2, keepdims=True)  # ||h_f|| over the 64 antennas, per subcarrier
    Vaf = Haf / (col_norm + eps)                            # per-subcarrier UNIT precoder direction
    V_delay = np.fft.ifft(Vaf, axis=-1, norm="ortho")      # subcarrier -> delay
    return V_delay.astype(np.complex64)
```

### Precoder for beginners — what a precoding matrix even is
A **precoder** is the set of per-antenna transmit weights the gNB applies *before* sending, so the 64
antenna copies arrive **in phase** (adding constructively) at the UE instead of partly cancelling. Build it
up from one antenna:
- **1 antenna:** gNB sends symbol $s$; the channel is one complex number $h$ (amplitude shrink + phase
  rotation); UE receives $h\,s$. You cannot choose $h$ — it is physics.
- **64 antennas:** the channel is a vector $\mathbf{h}=[h_1,\dots,h_{64}]$. If every antenna sent the same
  $s$, the 64 copies arrive with different phases and partly cancel. So instead antenna $i$ sends
  $w_i\,s$, and the UE receives $y=\big(\sum_i h_i w_i\big)s=(\mathbf{h}^\top\mathbf{w})\,s$. The weight
  vector $\mathbf{w}$ **is the precoder** — and you get to design it.
- **Best choice (MRT / matched filter):** set $w_i=h_i^*/\lVert\mathbf{h}\rVert$. The conjugate
  pre-rotates each antenna by the opposite phase, so after the channel all 64 arrive at phase zero and add,
  giving the largest possible $\mathbf{h}^\top\mathbf{w}=\lVert\mathbf{h}\rVert$. Physically $\mathbf{w}$ is
  a **beam aimed at the UE**. This is the deep reason CSI feedback matters: to form the beam the gNB needs
  $\mathbf{h}$, and $\mathbf{h}$ is exactly what the UE feeds back.

**Vector vs matrix:** one UE / one stream (rank 1) $\Rightarrow$ the precoder is a **vector** (64×1), one
beam — the `n_rx=1` case. Several streams/UEs $\Rightarrow$ stack the per-stream beams side by side into a
**precoding matrix** (64 × #streams); each COLUMN is one beam. So `precoding_matrix_repr` here builds, per
subcarrier, the single unit beam $\mathbf{h}_f/\lVert\mathbf{h}_f\rVert$.

### What/why
Converts the explicit delay-domain channel into the **rank-1 precoding-matrix representation** = TR 38.843
sec 7.1.2 **Option 1b** target (feed back the PRECODER, not the channel). For a single-RX UE the optimal
per-subcarrier precoder is the **unit channel direction** $\mathbf{h}_f / \lVert \mathbf{h}_f\rVert$ (the sole right singular vector of
the $1\times 64$ channel). Steps: FFT the delay axis to subcarriers ($\mathbf{h}_f$ per subcarrier); normalize the 64-antenna
vector to unit norm PER subcarrier (`col_norm` is over the antenna axis `-2`), which **discards the
frequency-selective magnitude** (a nuisance the precoder never uses) while KEEPING the natural
cross-subcarrier phase so the result stays delay-compact; IFFT back to delay. Now the model autoencodes the
**precoding SUBSPACE** (what a faithful eType-II actually quantizes) instead of the full channel (Option 2b).

### Those two sentences in plain language
**(a) "unit-norm per subcarrier discards the magnitude but keeps the cross-subcarrier phase."**
Read `Haf` column by column: each column is **one subcarrier**, and inside it sits a 64-long complex vector —
the channel across the 64 antennas at that one frequency. That vector carries two separate pieces of
information:
- a **direction** — the pattern of relative phases/amplitudes across the 64 antennas, i.e. "from which
  angle the energy arrives." A beamformer needs only this: to steer the beam you use the direction the
  vector points in, not its length.
- a **length** $\lVert\mathbf{h}_f\rVert$ — how strong that subcarrier is (some subcarriers sit in a fade,
  others are strong). This is the **frequency-selective magnitude**, and matched-filter precoding
  ($w_i=h_i^*/\lVert\mathbf{h}\rVert$) divides it out — it never uses it.

`col_norm` divides each column by its own length, so every column becomes unit length. Dividing by a single
real number **cannot rotate** a vector, so the relative phases across antennas — and, crucially, the smooth
phase progression from one subcarrier to the next — survive untouched. That progression is exactly what
encodes **delay** (a delay is a linear phase ramp across frequency), so the IFFT of the normalized matrix is
still **delay-compact** (energy in a few leading taps), which is the sparse structure the CNN learns well.
Net: normalization throws away "how strong is each subcarrier" (beamforming ignores it) and keeps "which
direction / what delay" (beamforming lives on it).

**What "channel direction" means precisely.** For one subcarrier $f$, $\mathbf{h}_f$ is a point in
64-dimensional complex space, and it factors as
$$\mathbf{h}_f = \underbrace{\lVert\mathbf{h}_f\rVert}_{\text{length (magnitude)}}\cdot\underbrace{\frac{\mathbf{h}_f}{\lVert\mathbf{h}_f\rVert}}_{\text{direction (unit vector)}}.$$
The **direction** is that unit vector $\mathbf{h}_f/\lVert\mathbf{h}_f\rVert$ — the pattern of relative
phases/amplitudes across the 64 antennas — and it is what `col_norm` keeps. Two cautions so the word is not
overloaded: (i) it is **per subcarrier** — 64 subcarriers give 64 separate direction vectors (one column
each), normalized independently; (ii) "direction" means direction **in the 64-antenna vector space**, not a
physical compass angle. In LOS the two coincide (the vector direction *is* the array steering vector for the
arrival angle); in NLOS $\mathbf{h}_f$ is a sum of paths, so the direction encodes the whole multipath
combination, not a single angle. This is exactly why at `n_rx=1` the **precoder** direction equals the
**channel** direction: the optimal per-subcarrier precoder is that same unit vector, so `V` and `H` differ
only by the removed magnitude (the rank-1 caveat below).

**(b) "autoencodes the precoding SUBSPACE instead of the full channel (Option 2b)."**
"Subspace" here = the set of beam directions the channel supports, with the magnitude bookkeeping stripped
off — precisely the object a real 3GPP Type-II report quantizes (dominant eigen-beams + relative combining,
**not** absolute per-subcarrier gain). Two contrasting reconstruction targets for the autoencoder:
- **Option 2b — explicit channel:** target = the *full* complex channel, magnitudes and all. The network
  must reproduce everything, including the per-subcarrier magnitudes that beamforming discards. (This was
  our default rep — see [[38843-csi-alignment]].)
- **Precoding-subspace target:** target = the unit-norm, magnitude-stripped representation — the beam
  directions only.

Switching to the subspace target makes the network spend its limited codeword budget on the information that
matters for beamforming (and that Type-II is *defined* over), instead of wasting bits reconstructing
magnitudes nobody downstream uses. **Caveat (why it is a deliberate choice, not a free lunch):** stripping
the frequency-selective magnitude is right for beamforming, but any task that *did* need absolute gain (a
power/SNR estimate, gain-dependent loc features) would find it gone. For our split this is fine — loc uses
the angular/delay structure and `log_mag` is re-sourced from the original channel energy (see *Wiring* below)
— which is exactly why the representation switch leaves the loc head unaffected.

### Shapes, the FFT axis, and the two different "first 64"s
`H_delay` is $(64\text{ ant}\times 64\text{ taps})$; `fft(..., axis=-1)` runs along the **delay axis** (the
last axis), giving `Haf` $(64\text{ ant}\times 64\text{ subcarriers})$. `col_norm` uses `axis=-2` = the
**antenna** axis, so it is the length $\lVert\mathbf{h}_f\rVert$ of each subcarrier's 64-antenna vector (one
norm per subcarrier). `Vaf = Haf/col_norm` makes **each column (subcarrier) unit-length over the 64
antennas**; `+eps` guards a zero-norm subcarrier. Two size facts that look identical but are NOT:
- **The 64 kept delay TAPS are the first 64** (earliest arrivals). Generation does 1024-subcarrier CFR
  $\to$ IFFT to delay (1024 taps) $\to$ keep `n_taps=64`; with `normalize_delays=True` the first path sits
  at tap 0, so energy piles into the leading taps and truncation keeps ~93–97% of it (`cfr_to_delay`).
- **The 64 subcarriers from `fft(H_delay)` are NOT the first 64 of the original 1024.** A 64-point FFT of
  64 taps yields 64 frequency points spread **evenly across the whole 100 MHz band** (a $16\times$ coarser
  resampling), not the low-frequency end. Keeping 64 taps forces exactly 64 independent frequency points,
  but they span the entire band. (Axis length is preserved by the FFT; only its MEANING changes
  delay $\leftrightarrow$ frequency.)

### Unit-norm columns are NOT orthogonal
A common confusion: the per-subcarrier columns are made **unit-length**, which is different from
**orthogonal** (perpendicular, zero inner product). Here only unit length is imposed; neighbouring
subcarriers see almost the SAME channel, so their columns are nearly **parallel**, not perpendicular — and
the code creates no orthogonality between subcarriers. Orthogonality appears only in `precoding_layers_repr`
below, and there it is **between the rank layers of a single subcarrier** (guaranteed by the SVD), never
between subcarriers. At `n_rx=1` there is one layer per subcarrier, so orthogonality does not apply at all.

### The rank-1 caveat (why this gave only a small win)
At `n_rx = 1` the precoder direction == the channel direction, so `V` and `H` carry NEARLY IDENTICAL
information (they differ only by the removed per-subcarrier magnitude, ~4-15%). The real explicit-vs-precoding
gap is a **rank>1 effect** (38.843 sec 6.2.2.19). So `exp_csi_repr.py` (which sets `csi_repr="precoding"`)
found precoding-target + NMSE loss lifts the **cell-edge 5%-ile SE by ~20 pp at 100k**, but the MEAN is
~neutral — consistent with the rank-1 caveat. Cross-ref [[38843-csi-alignment]].

### Wiring in `build_multitask_feeds`
Called BEFORE the (unitary) angular DFT when `csi_repr="precoding"`. Because the precoding rep is
per-subcarrier unit-norm, its Frobenius norm is ~constant across UEs and useless as a distance cue — so
`log_mag` is instead taken from the ORIGINAL channel energy (`orig_fro`), keeping the loc head unaffected by
the representation switch. Everything downstream (angular DFT, normalize, split) is identical.

### `precoding_layers_repr` — the rank-R generalization (Tier-4), from first principles
```python
def precoding_layers_repr(H_delay, n_layers=2, eps=1e-12):
    Haf = np.fft.fft(H_delay, axis=-1, norm="ortho")     # (..., n_rx_ant, n_ant, n_sub)
    Hsc = np.moveaxis(Haf, -1, -3)                        # (..., n_sub, n_rx_ant, n_ant)
    _, _, Vh = np.linalg.svd(Hsc, full_matrices=False)   # Vh: (..., n_sub, k, n_ant)
    R = min(n_layers, Vh.shape[-2])
    V = np.conj(Vh[..., :R, :])                          # top-R right singular vectors
    Vlay = np.moveaxis(V, -3, -1)                         # (..., R, n_ant, n_sub)
    return np.fft.ifft(Vlay, axis=-1, norm="ortho").astype(np.complex64)  # (..., R, n_ant, n_taps)
```

Before the code, the vocabulary — because these words all appear together and are easy to conflate:

- **Multiple UE antennas / ports.** So far the UE had ONE antenna (`n_rx=1`), so each subcarrier's channel
  was a single row vector $\mathbf{h}_f$ of length 64. If the UE has $n_{rx}$ receive antennas, the
  per-subcarrier channel becomes a **matrix** $H_f$ of shape $(n_{rx}\times 64)$: one row per UE antenna.
- **Dual-polarization (dual-pol).** The most common way to get $n_{rx}=2$ without two physically separate
  antennas: a single antenna element radiates on two **orthogonal polarizations** (e.g. +45° and −45°
  slants, or vertical and horizontal). The two polarizations are (nearly) independent channels, so one
  dual-pol UE port already gives a $2\times 64$ channel. Your main datasets are single-pol-V ($n_{rx}=1$);
  the dual-pol datasets (`rt_dualpol_data_gen.py`) exist specifically to exercise this rank>1 path.
- **Rank.** The **rank** of $H_f$ is the number of *independent directions* (spatial streams) it can carry —
  formally the number of non-zero singular values. A $1\times 64$ channel has rank 1 (one stream). A
  $2\times 64$ dual-pol channel *can* have rank 2 (two simultaneous streams to the same UE = spatial
  multiplexing, doubling throughput) — **if** the two polarizations are well separated. In a macro-cell
  they are often correlated, so the effective rank is close to 1 even with 2 ports (why your rank-2
  experiment was NEGATIVE: Munich macro is effectively rank-1).
- **SVD (Singular Value Decomposition).** The tool that extracts those independent directions. Any matrix
  factors as
  $$H_f = U\,\Sigma\,V^{H},$$
  where $U$ $(n_{rx}\times n_{rx})$ and $V$ $(64\times 64)$ are **unitary** (their columns are orthonormal
  — mutually perpendicular and unit-length, $V^{H}V=I$), and $\Sigma$ is diagonal with the non-negative
  **singular values** $\sigma_1\ge\sigma_2\ge\dots\ge 0$ on the diagonal. Reading it: the **columns of $V$**
  (the **right singular vectors** $\mathbf{v}_1,\mathbf{v}_2,\dots$) are the optimal **transmit directions**
  (each a 64-antenna precoder); the **columns of $U$** (left singular vectors) are the matching **receive
  directions**; each $\sigma_i$ is the **gain** of stream $i$. So the best rank-$R$ transmission uses the
  top-$R$ right singular vectors $\mathbf{v}_1,\dots,\mathbf{v}_R$ as its $R$ precoders — and these are
  **orthonormal by construction** (that is the layer-orthogonality mentioned above, holding *within one
  subcarrier*, not across subcarriers). $V^{H}$ is the conjugate-transpose (Hermitian) of $V$.
- **SVD vs eigendecomposition — related, not equivalent.** Eigendecomposition $A=Q\Lambda Q^{-1}$ exists only
  for **square** matrices (and is orthonormal/real only for Hermitian ones); a rectangular channel $H_f$ has
  no eigendecomposition at all. SVD exists for **any** matrix, which is why beamforming uses it. The link:
  the SVD of $H_f$ is built from two eigendecompositions of the square Hermitian matrices
  $H_f^{H}H_f$ (size $n_{tx}\times n_{tx}$) and $H_fH_f^{H}$ (size $n_{rx}\times n_{rx}$) —
  - right singular vectors (columns of $V$) $=$ eigenvectors of $H_f^{H}H_f$ (the transmit covariance),
  - left singular vectors (columns of $U$) $=$ eigenvectors of $H_fH_f^{H}$,
  - singular values $\sigma_i=\sqrt{\lambda_i}$, the non-negative eigenvalues of either.

  So SVD is "the eigendecomposition of $H_f^{H}H_f$ and $H_fH_f^{H}$ done together," which is exactly why the
  precoders come from $\mathrm{svd}(H_f)$: the object we care about, the transmit covariance $H_f^{H}H_f$, has
  eigenvectors $=$ the right singular vectors. The two decompositions **coincide** only when $H$ is square,
  Hermitian, positive-semidefinite (then $U=V$, $\Sigma=\Lambda$); in general they differ.
- **Dimensions of $\Sigma$.** $\Sigma$ has the **same shape as $H_f$** — $n_{rx}\times n_{tx}$ — singular
  values on the main diagonal, zeros elsewhere. Two conventions: **full** SVD gives
  $U\,(n_{rx}\times n_{rx})$, $\Sigma\,(n_{rx}\times n_{tx})$ zero-padded, $V\,(n_{tx}\times n_{tx})$;
  **thin/economy** SVD (`full_matrices=False`, used here) with $k=\min(n_{rx},n_{tx})$ gives
  $U\,(n_{rx}\times k)$, $\Sigma\,(k\times k)$, $V\,(n_{tx}\times k)$ — dropping columns that only multiply
  zeros. The count of **non-zero** diagonal entries is the rank, $\le k$ (the structural ceiling). Concretely:
  $n_{rx}=1$ (single-pol) $\Rightarrow H_f$ is $1\times 64\Rightarrow\Sigma$ is $1\times 1$, the scalar
  $\sigma_1=\lVert\mathbf{h}_f\rVert$ (rank 1 by construction); $n_{rx}=2$ (dual-pol) $\Rightarrow H_f$ is
  $2\times 64\Rightarrow\Sigma$ is $2\times 2$ with $\sigma_1\ge\sigma_2\ge 0$, and whether $\sigma_2$ is
  meaningfully non-zero is precisely the $\sigma_2/\sigma_1$ rank test above.
- **Layer.** Each transmitted stream. Layer $r$ uses precoder $\mathbf{v}_r$. "Rank-2" = 2 layers.
- **Why $\mathbf{v}_1$ recovers the rank-1 case.** For $n_{rx}=1$, $H_f$ is a single row and its only right
  singular vector is $\mathbf{v}_1=\mathbf{h}_f^{H}/\lVert\mathbf{h}_f\rVert$ — exactly the unit direction
  `precoding_matrix_repr` computes. So `precoding_matrix_repr` is literally the $R=1$ special case of this
  function.

### Two deeper questions: why dual-pol correlates in a macro cell, and how to read the rank
These sit behind the "Munich macro is effectively rank-1" caveat, so they are worth spelling out.

**Why the two polarizations are often correlated at a macro site.** Dual-pol *permits* two independent pipes,
but whether they stay independent depends on the propagation. Three linked reasons they collapse toward one
at a high, uncluttered macro gNB:
- **Few dominant paths / low angular spread.** A macro gNB is high on a mast, far from clutter, so a UE's
  energy usually arrives via a small number of strong paths from a narrow cone of angles. With few paths and
  little angular spread, both polarizations traverse essentially the *same* geometry, so their channel
  vectors point almost the same way — highly correlated. Rich scattering (many paths, many angles) is what
  de-correlates them, and that is exactly what a macro site lacks.
- **Weak polarization mixing (limited XPD scrambling).** Two polarizations become independent mainly when
  reflections/scattering leak energy between them by different, random amounts. That mixing needs interacting
  objects (walls, ground, clutter). Few reflections $\Rightarrow$ little mixing $\Rightarrow$ each
  polarization keeps the same clean spatial structure and the two behave as near-copies.
- **LOS is the extreme case.** A strong line-of-sight link is almost a single rank-1 ray; both polarizations
  then carry essentially the same steering vector on different ports — maximal correlation, second
  polarization adds almost no spatial dimension.

Contrast: a dense-urban/indoor UE surrounded by scatterers gets many paths from many angles with strong
polarization mixing $\Rightarrow$ the polarizations de-correlate $\Rightarrow$ rank-2 becomes usable. Hence
dual-pol rank-2 helps in scattering-rich scenes but tends to collapse toward rank-1 at a macro site — which
is exactly why the Munich rank-2 experiment came back NEGATIVE.

**How to know the rank of a channel.** Read it from the **singular values** of $H_f=U\Sigma V^{H}$: the rank
is the number of *non-zero* $\sigma_i$, each non-zero $\sigma$ being one usable stream (with $\mathbf{v}_i$
its precoder). In practice $\sigma$'s are never exactly zero (noise, weak paths), so judge rank by their
**relative** size, not strict zero-vs-non-zero:
- **Singular-value ratio.** If $\sigma_2/\sigma_1$ is tiny (a few percent, i.e. $-15$ to $-20$ dB below
  $\sigma_1$), the second direction carries almost no energy $\Rightarrow$ **effectively rank-1** even though
  numerically rank-2. This is the usual macro-cell reading.
- **Condition number** $\kappa=\sigma_1/\sigma_2$. Near $1$ $\Rightarrow$ two well-balanced streams
  (well-conditioned, rank-2 useful); very large $\Rightarrow$ the second stream is nearly unusable
  (ill-conditioned, effectively rank-1).
- **Structural ceiling.** $\mathrm{rank}\le\min(n_{rx},n_{tx})$. With $n_{rx}=1$ (single-antenna UE) $H_f$ is
  a $1\times 64$ row vector, so its rank is **at most 1** by construction — one singular value, one direction
  — *before* any propagation argument. Dual-pol raises $n_{rx}$ to 2, which only *permits* rank 2; whether you
  actually get it is decided by the $\sigma_2/\sigma_1$ test, which is where the polarization-correlation
  discussion above returns.

So the two questions are one: dual-pol offers a possible second dimension ($n_{rx}=2$), but macro-cell
polarization correlation makes $\sigma_2$ small, driving the *effective* rank back toward 1.

**What the code does.** FFT to subcarriers; `moveaxis` so the SVD batches over subcarriers with the
$(n_{rx}\times 64)$ matrix last; `np.linalg.svd(full_matrices=False)` returns $V^{H}$; take its top
$R=\min(n\_layers, n_{rx})$ rows and conjugate to get the precoder columns $\mathbf{v}_1,\dots,\mathbf{v}_R$;
reshape to $(\dots,R,64,n_{sub})$; IFFT back to $(\dots,R,64,n_{taps})$ — $R$ delay-compact per-layer
precoding targets, the Option-1b rank-$R$ feedback objective the model autoencodes per layer.

**Used by** `exp/exp_csi_rank2.py` (Tier-4 rank-2 CSI on dual-pol data) and `mu_mimo_eval.py`
(`per_layer_sgcs`). The rank-2 experiment was a NEGATIVE result (Munich macro ≈ rank-1), but the path is
live and transfers to richer (higher-rank) scenes. Cross-ref [[38843-csi-alignment]].

---

## Topic 13 — Didactic / inspection tooling (consolidated) + a real worked example

### The unified design (post-refactor)
There are TWO didactic surfaces, kept separate ONLY because of data availability, now sharing one
formatter so nothing is maintained twice:
- **`sionna_rt_gen._didactic_dump`** — LIVE, during ray tracing. The only surface that can show **[1] the
  frequency-domain CFR** and the true **energy-kept-%**, because those need the RT `paths` + full 1024-sub
  CFR, which are NEVER persisted to disk. Fires once per process (`_DIDACTIC_DONE`), single-gNB single-port
  only, on the first non-zero-power UE in a batch.
- **`inspect_dataset.py::didactic_view`** — OFFLINE, from stored shards (no Sionna/GPU). Everything except
  [1]. Plus `inspect_dataset` also renders a FIGURE (`_draw_fft`/`fft_images`/`fft_compare`): the
  angular-delay image + azimuth-elevation beamspace DoD + a k90 sparsity stat, and a `--compare` LOS-vs-NLOS
  two-row figure.

**`didactic.py` = single source of truth** (the de-duplication). Both surfaces build their text from its
string builders: `format_geometry` (header), `format_delay_section` ([2]), `format_array_response` ([3]),
and the NEW **`format_feed_processed` ([4])**. `emit()` prints AND tees to a logfile.

**Sections [1]-[4]:** [1] frequency CFR (live-only); [2] stored delay CSI (peak, sample entries, per-tap
energy); [3] |array response| at tap 0 over the 8x8 UPA (spatial signature) + total power in dB; **[4] NEW —
the actual `data_feed` transforms** (`angular_dft_upa` + `normalize_csi`) showing the unit-norm check, the
global-phase pin, and `log_mag` — i.e. exactly what the model receives. Previously the feed steps were
visualized nowhere; [4] closes that.

**Output files.** At GENERATION the runner produces ONE self-contained `didactic.txt` per dataset:
the live dump (first valid UE, with [1]) is written during ray tracing, then the runner APPENDS offline
LOS + NLOS views (from the just-written shards) to the same file via `emit()`. This fills the live dump's
blind spot: it only catches the first valid UE (almost always NLOS in Munich), so the appended LOS example
completes the record. A standalone `inspect_dataset.py` run (on any existing dataset) writes a separate
`didactic_inspect.txt` (so it never clobbers the canonical generation file). Commands:
```
# generation -> writes data/<ds>/didactic.txt automatically (live + offline LOS/NLOS)
# standalone offline (any UE / los / nlos / compare) -> didactic_inspect.txt + a 2D-FFT figure:
mamba run -n venv python inspect_dataset.py --data_dir data/rt_munich_64ant_200ue --ue nlos
mamba run -n venv python inspect_dataset.py --data_dir data/<ds> --compare        # LOS vs NLOS figure
```

### Real example — LIVE, NLOS UE (Munich, az=235 deg, seed=40)
```
UE position [X,Y,z]: [ -6.419 -93.679   1.5 ]   gNB: [ 8.5 21. 27. ]   dist 118.42 m (geo 395.02 ns)
LOS=False  indoor=False   RT paths=396   max delay spread=2525.89 ns
[1] first-path delay 489.14 ns  (delta vs geom +94.12 ns; tol +/-2 ns)   peak |H_freq|=9.83e-06
[2] energy in first 64 taps = 97.33% of full 1024-tap response  (truncation loss 2.67%)
[3] tap-0 8x8 response: structured azimuth null;  total ||H_delay||_F^2 = -92.4 dB
[4] angular_dft_upa (unitary) -> normalize_csi:
      ||Hn||_F = 1.0000                             (unit-norm confirmed)
      strongest angular-delay bin pinned real-positive -> +0.2547-0.0000j   (global phase removed)
      log_mag = log10||H||_F BEFORE norm = -4.6200  (the loc distance cue)
      angular-delay sparsity: 248/4096 coeffs hold 90% energy (6.1%)  (compressible image the CNN sees)
```
(An OFFLINE NLOS example on rt_munich_64ant_200ue similarly gives ||Hn||_F=1.0000, pin +0.3808-0.0000j,
log_mag -5.3567, sparsity 121/4096 = 3.0% — same [4] machinery, from disk.)

### How this confirms earlier topics (with live numbers)
- **Topic 7a (LOS):** first-path 489.14 vs geometric 395.02 ns -> excess +94.12 ns >> 2 ns tol -> direct ray
  blocked -> `LOS=False`. Textbook NLOS (earliest arrival is a reflection ~28 m longer than the straight line).
- **Topic 1/6 (n_taps=64):** 97.33% energy in the first 64 taps -> the ~93% "typical" figure realized (this
  UE even more compact); truncation loss 2.67%.
- **Topic 3a (path loss retained):** total gain -92.4 dB, peak $|H_{\text{freq}}|\sim 10^{-5}$ -> absolute gains kept
  (normalize_cfr=False). And [4] shows that magnitude re-appearing as $\text{log\_mag} = -4.62 = \log_{10}\sqrt{5.75\times 10^{-10}}$
  = the exact scale `normalize_csi` moves into the distance cue.
- **Topic 10 (normalize_csi):** [4] confirms LIVE: unit Frobenius norm (1.0000) + strongest bin pinned
  real-positive (imag ~0) + `log_mag` extracted.
- **Topic 9 (angular sparsity):** only 6.1% of angular-delay coeffs hold 90% energy -> the compressibility
  CsiNet+ exploits, quantified on a real UE.

---

## Topic 14 — `__getitem__`: final tensor assembly (single + multi-gNB Dataset classes)

Both Dataset classes are THIN VIEWS over the shared processed arrays built once by the orchestrator; the
only per-sample work is an index indirection + a complex->2-channel tensor conversion. This is where the
on-disk complex CSI becomes the `(2, Na, Nt)` real image the CNN consumes.

### `MultiTaskDataFeed.__getitem__` (single-gNB)
```python
j = self.indices[i]                                             # split-local i -> shared-array row j
ch = torch.from_numpy(self.channel[j])                          # complex (Na, Nt)
ch = torch.view_as_real(ch).permute(2, 0, 1).contiguous().float()   # (2, Na, Nt)
xy = torch.from_numpy(self.xy[j]).float()                       # (2,)
out = [ch, xy]
if self.use_magnitude: out.append(torch.tensor([self.mag[j]], dtype=torch.float32))  # (1,)
if self.return_flags:  out.append(torch.tensor([self.los[j], self.indoor[j]], dtype=torch.bool))  # (2,)
return tuple(out)
```
- **`j = self.indices[i]`** — the index indirection that makes train/val/test share ONE processed array and
  differ only by their `indices` (Topic 8 design principle).
- **`view_as_real(ch)`** — a complex `(Na, Nt)` tensor becomes real `(Na, Nt, 2)` with the last axis =
  `[real, imag]` (a view, no copy).
- **`.permute(2, 0, 1)`** — move that real/imag pair to the FRONT as conv CHANNELS -> `(2, Na, Nt)`.
  `Na=64` (angular bins) is the image "height", `Nt=64` (delay taps) the "width". This is the exact CsiNet+
  input convention: a 2-channel 64x64 "image".
- **`.contiguous()`** — `permute` returns a non-contiguous view; conv/`.float()` need contiguous memory.
- **`.float()`** — cast to float32 (model dtype).
- **`xy (2,)`** — the normalized `[X,Y]` target for the loc head.
- **`mag (1,)`** — standardized `log_mag` distance scalar (Topic 10), included only if `use_magnitude`.
  Shape `(1,)` so it concatenates cleanly as one feature.
- **`flags (2,) bool = [los, indoor]`** — NOT used by the model; only for STRATIFIED eval (LOS vs NLOS,
  indoor vs outdoor breakdowns). Included only if `return_flags`.

### `MultiAnchorDataFeed.__getitem__` (multi-gNB)
```python
ch = torch.from_numpy(self.channel[j])                          # complex (G, Na, Nt)
ch = torch.view_as_real(ch).permute(0, 3, 1, 2).contiguous().float()  # (G, 2, Na, Nt)
xy = torch.from_numpy(self.xy[j]).float()                       # (2,)
mask = torch.from_numpy(self.mask[j])                           # (G,) bool
out = [ch, xy]
if self.use_magnitude: out.append(torch.from_numpy(self.mag[j]).float())  # (G,)
out.append(mask)                                                # (G,) bool  ALWAYS present
if self.return_flags:  out.append(torch.tensor([bool(self.los[j,0]), self.indoor[j]], dtype=torch.bool))
return tuple(out)
```
- Same idea per anchor: `view_as_real` -> `(G, Na, Nt, 2)`, `permute(0,3,1,2)` -> **`(G, 2, Na, Nt)`**
  (gNB axis first, then real/imag channels). `mag` is now `(G,)` (per-anchor scalar).
- **`mask (G,) bool` is ALWAYS appended** (unlike the optional flags) — the model needs it to fuse partial
  coverage / zero-out unreached anchors. `flags` uses gNB0's LOS (`los[j,0]`) as the representative flag.

### The tuple ORDER is the contract with `multitask_train.py`
The unpack order is fixed and config-dependent:
- single: `(ch, xy)` -> `+ (mag,)` if `use_magnitude` -> `+ (flags,)` if `return_flags`.
- multi:  `(ch, xy)` -> `+ (mag,)` if `use_magnitude` -> `(mask,)` ALWAYS -> `+ (flags,)` if `return_flags`.
So the training loop must know `use_magnitude`/`return_flags` to unpack correctly (they're persisted in the
checkpoint cfg). After a `DataLoader` batches them: single -> `ch (B,2,Na,Nt)`, `xy (B,2)`, `mag (B,1)`;
multi -> `ch (B,G,2,Na,Nt)`, `mask (B,G)`, `mag (B,G)`.

### Why store complex + convert per-item (not store real)?
Storage stays complex (compact; all preprocessing is naturally complex), and the cheap `view_as_real`
+ permute happens at access time. Keeps the heavy math one-shot in the orchestrator and the per-sample
path trivial — the whole point of the "process once, index many" design.

=====================================================================================================
# FILE — `CsinetPlus.py` (the LOCKED working backbone; Guo et al. 2020, CsiNet+)
=====================================================================================================

## Topic 15 — CsiNet+ encoder / RefineNet / decoder

This is the actual backbone `MultiTaskAE(backbone="csinet")` uses. Shallow CNN, inherited from the cloned
repo, LOCKED (swin/transformer failed). `MultiTaskAE` passes `Nc=64, Nt=64` explicitly, overriding the
module defaults. (Module-level `Nc=32,Nt=32` are DEAD legacy constants; `NC=100,NT=64` are the fallback
defaults — both irrelevant since the caller sets 64x64.)

**The whole autoencoder at a glance** (read left-to-right, top then bottom):

![CsiNet+ autoencoder data flow: the encoder compresses the (B,2,64,64) CSI image through two conv blocks, a flatten, and one fc into the codeword z (B,d); the decoder expands z back with an fc, a reshape, a conv block, N RefineNet blocks, and a per-sample unit-Frobenius normalization into the reconstructed CSI. The two forward methods are shown as code.](figures/csinetplus_flow.svg)

*Reading the figure.* Top lane = `Encoder.forward(x)`, bottom lane = `Decoder.forward(z)`, joined by the
orange codeword `z` — the single compressed vector the whole model has to reconstruct from. The key fact the
picture makes visible: the two conv blocks (stride 1, pad 3) preserve the full 64×64 image and the 2 real/imag
channels — there is NO pooling — so **all** the compression is the one `fc` (8192 → `encoded_dim`). Each stage is
annotated with its output tensor shape.

### `Encoder` (compression = the dense layer, not pooling)
```
conv_block1: Conv2d(2,2,k7,pad3) -> BatchNorm2d(2) -> LeakyReLU(0.3)
conv_block2: (identical)
flatten -> fc: Linear(2*Nc*Nt=8192 -> encoded_dim)
```
Two conv blocks extract local angle-delay features while KEEPING the 2-channel (real/imag) structure and,
because stride=1 + pad=3 with k=7, the FULL 64x64 spatial size (NO downsampling). All the compression
happens in the single `fc` layer (8192 -> `encoded_dim`). This is why `multitask_ae`'s `channel_conv`
loc-source mirrors exactly `conv_block1/2` but skips this `fc` — to give the loc head the same conv features
without the lossy bottleneck (Topic 19).

**What a `conv_block` actually does, and why k7 / stride 1 / pad 3.** A `Conv2d` output value is a
multiply-and-sum of a small input window with a set of learned weights (a *filter*). The three switches decide
its shape and behaviour:
- **`stride=1` + `pad=3` keep the 64×64 size.** The output height/width follow
  `out = floor((in + 2·pad − kernel)/stride) + 1`; with `in=64, k=7, pad=3, stride=1` that is
  `(64 + 6 − 7)/1 + 1 = 64`. Stride 1 = slide one cell (no downsampling; stride 2 would halve it); pad 3 is the
  "same-convolution" rule `pad=(k−1)/2` that gives back the 6 pixels a 7×7 window would trim at the border.
- **The `2` channels are kept because there are 2 filters.** In `Conv2d(2, 2, …)` the first 2 is `in_channels`
  (real, imag); the second is `out_channels` = number of filters. Each filter is `2×7×7` — it spans BOTH input
  channels — and produces ONE output map; 2 filters → 2 output maps. So the output channels are learned MIXES of
  real+imag, not the separate real/imag parts.
- **Why `k=7`.** A path in the angle–delay map is smeared over a small neighbourhood of nearby angles and delays;
  a 7×7 window captures that local blob in one step (a 3×3 would need many more layers for the same reach). 7 is
  odd so it has a centre and the `(k−1)/2` padding is a whole number. It is the wide end of CsiNet+'s
  coarse-to-fine ladder (RefineNet then uses 7→5→3).
- **The block = Conv (pattern match) → BatchNorm (rescale for stable training) → LeakyReLU(0.3) (nonlinearity;
  leak keeps a small gradient on negatives so units don't die).** Net effect: the two blocks **re-express** the
  CSI image — same `(B,2,64,64)` shape — they do NOT compress. The `fc` is the only place information is reduced.

The figure below uses a REAL Munich angle–delay map and the REAL trained filter to show one output pixel being
formed:

![What a 7x7 convolution does to the CSI angle-delay image: a real Munich angle-delay map (two channels, real and imaginary, each 64x64) is the input; a zoom shows one output value formed by multiplying a 7x7 input patch cell-by-cell with the learned kernel and summing over both channels plus a bias, with stride 1 and pad 3 illustrated; the output is two 64x64 feature maps of the same size. The governing equation out[o,i,j] = bias[o] + sum over c,du,dv of w[o,c,du,dv]*x[c,i+du,j+dv] is shown at the bottom.](figures/conv_mechanics.svg)

*Reading the figure.* Left = the input `x` (the two real/imag channels of one real UE's angle–delay map). Centre
= the zoom: the blue 7×7 window on the input is multiplied cell-by-cell with the learned kernel `w[o,c,·,·]`
(purple contour) and summed (over both channels, +bias) into the single number `z` — that is the raw conv value
(here `−0.081`, which matches PyTorch exactly). `stride=1` and `pad=3` are shown as small insets. Right = the two
output feature maps (same 64×64 size); the green ring marks the SINGLE output pixel `(i,j)` after BatchNorm +
LeakyReLU. The equation at the bottom is colour-matched to the picture (green = output, blue = input window,
purple = learned kernel, orange = bias/Σ node). Each grid is a heatmap: the small legend under it reads the cell
colours — for the input, blue = negative · white ≈ 0 · red = positive; for the kernel, purple = negative weight ·
white ≈ 0 · orange = positive weight.

**Where the kernel numbers come from, and what makes `o=0` differ from `o=1`.** Two follow-on points the figure
implies but is worth stating:
- **The weights are learned by gradient descent, not designed.** Every kernel weight starts random; each training
  step computes `∂L/∂w` (how the loss would change if that weight moved) and nudges it `w ← w − η·∂L/∂w` — the same
  backprop machinery as the prior_fuse residual (Topic 21). Over many batches the weights settle into whatever
  local pattern lowers the reconstruction + localization loss. A convolution also **shares** one filter across all
  positions, so a filter has just `2×7×7 = 98` weights + 1 bias regardless of image size, and its gradient is the
  SUM of the contributions from every position it was applied to.
- **Each output channel is its OWN independent filter.** Feature map `o=0` uses weights `w[0,:,:,:]` + `bias[0]`;
  `o=1` uses a completely separate set `w[1,:,:,:]` + `bias[1]`. Same input, different learned weights → different
  detected patterns → two different feature maps. `out_channels` is simply "how many independent filters run in
  parallel": `Conv2d(2, 2, …)` = 2 filters here; RefineNet's `conv1` is `Conv2d(2, 8, …)` = 8 filters → 8 maps.

### `Refinenet` (the "+" in CsiNet+, a residual refinement block)
```
conv1: Conv2d(2,8,k7,pad3)  -> BN -> LeakyReLU(0.3)
conv2: Conv2d(8,16,k5,pad2) -> BN -> LeakyReLU(0.3)
conv3: Conv2d(16,2,k3,pad1) -> BN -> Tanh
out = conv3(conv2(conv1(x))) + x        # residual skip
```
A multi-scale residual block: channel widths 2->8->16->2 and SHRINKING kernels 7->5->3 refine the recon at
several receptive-field scales; the `Tanh` bounds the learned residual, and the skip makes the block learn a
CORRECTION to its input. Stacking these (vs the original CsiNet's plain 3x3s) is exactly what upgrades
CsiNet -> CsiNet+.

![RefineNet residual block: the input x (B,2,64,64) goes down a main path — conv1 widens to 8 channels (k7), conv2 to 16 (k5), conv3 projects back to 2 (k3) with Tanh — while a skip carries x unchanged; the plus node adds them, out = conv3(x) + x. Callouts show the forward code and why the widths, shrinking kernels, Tanh bound, and skip are chosen.](figures/refinenet_block.svg)

*Reading the figure.* The main path **widens** the 2 channels into a richer feature space (2→8→16) and then
**projects back** to 2 so the result has the same shape as the input and can be added to it. The kernels shrink
7→5→3 (coarse structure first, then fine detail), and `Tanh` keeps the learned residual bounded. Because the
block outputs `input + correction` (the orange skip), a whole stack of them composes safely — the decoder chains
`N = 5` of them, each nudging the reconstruction a little closer to the true CSI.

### `Decoder`
```
fc: Linear(encoded_dim -> 2*Nc*Nt) -> reshape (B,2,Nc,Nt)
conv_block1: Conv2d(2,2,k7,pad3) -> BN -> Tanh
refine1..refineN   (N = n_refine_nets, default 5)
unit-Frobenius normalize: out / ||out||_F     (per sample)
```
Dense layer expands the codeword back to a 64x64 image, an initial conv shapes it, then `n_refine_nets`
RefineNet blocks progressively clean it, and the final **unit-Frobenius normalization** matches the
per-sample-normalized targets (Topic 10) so NMSE is comparable (same contract as the Transformer decoder).
`decoder.conv_block1`'s output is what `loc_source="decoder"` hooks via `_grab_feat`.

### Inherited code smell (functional, worth knowing)
The refine blocks are hard-coded `refine1..refine8` behind `if n_refine_nets >= k` guards, with a
commented-out `for`-loop the original author couldn't get to work ("Why doesn't this loop work?"). The
reason: appending `Refinenet()` to a plain Python list does NOT register them as submodules, so their
parameters wouldn't train or save — the correct fix is `nn.ModuleList`. The if-ladder is a workaround; it
works, but caps at 8 refine nets. Not worth changing (locked backbone), just don't be surprised by it.

=====================================================================================================
# FILE — `multitask_ae.py` (the model: codeword -> reconstruction + position)
=====================================================================================================

## Topic 16 — `MultiTaskAE.forward`: the dual-head ISAC flow

`forward(x, mag=None, prior=None) -> dict`. Input `x = (B, 2, Nc, Nt)` (the CsiNet+ 2-channel angle-delay
image from `data_feed.__getitem__`, Topic 14), `mag = (B, 1)` (the standardized `log_mag` distance cue,
Topic 10). Output is a DICT (not a tuple) so the training loop reads named fields.

### The whole model at a glance (operations, shapes, and the code that runs them)
The figure below is the entire thesis-locked pipeline in one picture: every block lists its internal PyTorch
operations, the tensor shape after each step, and the exact line of code (from `multitask_ae.py` /
`CsinetPlus.py` / the `multitask_train.py` loss block) that implements it. The step-by-step text after it walks
the same path in words. Shapes use `encoded_dim=256`, `Nc=Nt=64`, batch `B`; the config is
`backbone=csinet · loc_source=bottleneck · loc_loss=nll_decoupled` (the decoupled-σ KEEPER #5).

![MultiTaskAE forward pass annotated with operations, tensor shapes and PyTorch code: input x (B,2,64,64) through the shared CsiEncoder (two conv blocks, reshape, Linear 8192 to 256) to codeword z (B,256), optionally sigmoid-bounded and STE-quantized; z splits into Head A CsiDecoder (Linear 256 to 8192, reshape, conv block, five refine nets, unit-Frobenius) producing CSI_hat and L_rec NMSE, and Head B LocHead (concat magnitude, two hidden Linears giving loc_emb, output Linear to 2, sigmoid) producing mean mu plus a detached logvar_head producing log-variance, giving L_loc MSE and L_sigma Gaussian NLL; losses combined by Kendall uncertainty weighting plus the sigma term outside it, then backward and optimizer step](figures/architecture.svg)

*Reading the figure.* Follow it top-to-bottom, then left/right at the codeword.
- **Spine (grey):** the shared path every UE takes — `x` → **ENCODER** (`CsiEncoder`: two `Conv2d(2,2,k7,p3)`
  blocks, `reshape`, `Linear(8192,256)`) → optional **QUANTIZER** (`sigmoid` then STE `round`) → the codeword
  **`z (B,256)`**, the one feedback bottleneck both tasks share.
- **Left branch — Head A (green):** the **DECODER** (`CsiDecoder`: `Linear(256,8192)`, reshape, a conv block,
  ×5 `RefineNet`, unit-Frobenius) rebuilds the channel `CSI_hat`; its loss is `L_rec` = NMSE.
- **Right branch — Head B (blue / amber):** the **LOC HEAD** (`LocHead`: concat the magnitude cue, two hidden
  `Linear` layers whose penultimate output is `loc_emb`, a final `Linear(128,2)`, then `Sigmoid`) produces the
  position mean **μ**; a SEPARATE `logvar_head` reads the head input **detached** (amber) and outputs the
  log-variance. Losses: `L_loc` = MSE on μ, and `L_σ` = Gaussian NLL on `μ.detach()`.
- **Bottom bar:** the three losses combine — `L_rec` and `L_loc` through Kendall uncertainty weighting `uw`,
  and `L_σ` added OUTSIDE `uw` (the gradient isolation that makes σ "free", Topic 18) — then
  `zero_grad → backward → step`. The amber `detach ✕` marks where the σ gradient is blocked from reaching μ or
  the encoder (the same wall drawn in Topic 18's diagrams).

### The core path (the thesis architecture, `external_prior` OFF)
```python
z = self.encoder(x)                                  # (B, encoded_dim) compressed codeword
if self.code_bits:                                   # optional quantization
    z = quantize_ste(torch.sigmoid(z), self.code_bits)   # sigmoid-bound [0,1] then STE round
# ... (external_prior branch skipped here) ...
csi = self.decoder(z)                                # HEAD A: (B, 2, Nc, Nt) reconstruction
# HEAD B input selected by loc_source:
loc_in = z                       if bottleneck        # <- the codeword itself (thesis default)
       | x.reshape(B, -1)        if channel           # full uncompressed CIR (upper bound)
       | loc_conv(x).reshape(...) if channel_conv     # full CIR + conv prior (fair upper bound)
       | self._feat.reshape(...) if decoder           # hooked decoder feature map (csinet only)
xy = self.loc_head(loc_in, mag)                       # HEAD B: (B, 2) position [X,Y]
return {"z": z, "csi": csi, "xy": xy, "loc_emb": self.loc_head._emb}
```

### Step by step (what/why)
1. **`z = encoder(x)`** — the backbone (default CsiNet+ `CsiEncoder`; also `swin`/`transformer`, both
   abandoned per the drift notes) compresses the 2x64x64 image to a length-`encoded_dim` codeword. This is
   the UE-side encoder of the TR 38.843 two-sided model.
2. **Quantization (optional, `code_bits`)** — `z = quantize_ste(sigmoid(z), code_bits)`. `sigmoid` bounds z
   to [0,1], then a uniform STE quantizer rounds to $2^{\texttt{code\_bits}} - 1$ levels. This makes the feedback a real
   BIT BUDGET ($\texttt{encoded\_dim}\times\texttt{code\_bits}$ bits) for fair comparison vs Type-II/CS. `None` = continuous
   codeword. (This is 38.843 Case 2-1, fixed quantization-aware; details in the `_QuantizeSTE` topic.)
3. **`csi = decoder(z)` = HEAD A** — reconstruct the normalized angle-delay channel `(B,2,Nc,Nt)`. The
   decoder outputs UNIT-FROBENIUS CSI to match the normalized targets (so NMSE is comparable). This is the
   CSI-feedback / comms deliverable.
4. **`loc_in` = HEAD B input, chosen by `loc_source`** — the key experimental parameter:
   - **`bottleneck`** (thesis default): `loc_in = z` -> the loc head reads the SAME compressed codeword the
     decoder gets. This is "free ISAC": position falls out of the CSI-feedback codeword at zero extra RS.
   - **`channel`**: `loc_in = x` flattened -> the full uncompressed CIR (a raw-input positioning UPPER BOUND;
     what's the price of compression?).
   - **`channel_conv`**: `loc_in = loc_conv(x)` flattened -> full CIR through a conv front-end MIRRORING the
     encoder's conv stack but SKIPPING the fc bottleneck+quant -> a FAIR upper bound (same conv inductive
     bias as the codeword arm, differing only in information). Finding: the 1024-b codeword MATCHES this
     upper bound (price of ISAC ~ 0). Spec-faithful per 38.843 sec 6.4.1/6.4.2.4.
   - **`decoder`**: `loc_in` = a decoder feature map grabbed by a forward hook (`_grab_feat` on
     `decoder.conv_block1`); csinet-only, mostly superseded by bottleneck.
5. **`xy = loc_head(loc_in, mag)` = HEAD B** — MLP -> `[X,Y]` (Topic on LocHead next). If `loc_prob`, it
   returns `(xy, xy_logvar)` and the dict also carries `xy_logvar` (per-UE aleatoric sigma, the KEEPER #5).
6. **Return dict** keys: `z` (codeword, for bit-budget/quant eval), `csi` (Head A target), `xy` (Head B),
   optional `xy_logvar` (sigma), and `loc_emb` = the loc head's penultimate feature, exposed for the
   channel-charting / contrastive loss.

### What a `forward` is, and where `net(x)` actually runs
Every network piece here — `MultiTaskAE`, `LocHead`, `CsiEncoder`, `CsiDecoder` — is a class that inherits from
`nn.Module`, and each defines a `forward` method. Two facts make the code readable:

- **`forward` is the computation recipe; you never call it directly.** You write `net(x)`, not
  `net.forward(x)`. `nn.Module` defines `__call__`, so `net(x)` runs `__call__` (which does the bookkeeping —
  train/eval mode, building the autograd graph, running any hooks) and *then* calls your `forward`. So
  `net(x) == forward(x) + housekeeping`. The same holds one level down: inside `MultiTaskAE.forward`, each
  `self.encoder(x)`, `self.decoder(z)`, `self.loc_head(loc_in, mag)` triggers *that* submodule's own `forward`.
  Modules **nest**: one `forward` calls the next.
- **`__init__` and `forward` run at different times.** `net = MultiTaskAE(...)` runs `__init__` **once** — it only
  *builds* the layers (and the conditional pieces `loc_conv` / `prior_fuse` / the zero-inits). No data flows yet.
  `net(x)` runs the recipe **many times** — once per mini-batch. The conditional layers built in `__init__` sit
  idle until a `forward` reaches their branch and uses them.

So where is `net(x)`? In `multitask_train.py`, inside the per-batch training loop:
```python
for epoch in range(epochs):          # outer loop
    for batch in train_loader:       # once per mini-batch
        x_in = add_awgn(ch, snr_b)   # the noisy input
        out  = net(x_in, mag)        # ← THIS runs MultiTaskAE.forward (line ~554; line 552 with a prior)
        ...                          # losses ← out;  zero_grad → backward → step
```
So the `x` inside `forward` is `x_in` (the clean channel `ch` with AWGN added). `net(x)` also runs in
`evaluate()` (≈ lines 331 / 333), but there under `net.eval()` + `torch.no_grad()` — the forward still happens,
but no gradients are recorded and no weights change (it only measures NMSE / localization error). The full
training-loop walk is Topic 24.

### PyTorch idioms used in the forward code (decoded)
These small idioms appear across `MultiTaskAE.forward`, `LocHead.forward` (Topic 18) and the `loc_source`
branches (Topic 19); here is what each one does, once, so the later topics can just use them.

- **`x.shape[0]`** — `x.shape` is the tuple of dimension sizes, e.g. `(32, 2, 64, 64)`; `shape[0]` is the first
  entry = the **batch size `B`**. It's read at runtime (not hardcoded) because the batch size varies — the last
  batch of an epoch is often smaller, and evaluation may differ.
- **`x.reshape(x.shape[0], -1)`** — *reinterpret* the same numbers into a new shape (no data change; the element
  count must match). Keep the batch dimension (`x.shape[0]`) and collapse everything else into one axis; `-1`
  means "**infer this size** so the totals match", so `(B, 2, 64, 64) → (B, 8192)` (since `2·64·64 = 8192`).
  Purpose: an MLP `Linear` expects a 2-D input `(B, features)` — one flat vector per sample — while convs use
  4-D `(B, C, H, W)`. Keeping dim 0 separate guarantees the `B` samples never mix; `-1` fills in the per-sample
  size. (`reshape` vs `view`: both reshape, but `reshape` copies when the memory isn't contiguous whereas `view`
  would error — `reshape` is the safe default.)
- **`torch.cat([z, mag], dim=1)`** — glue tensors along the **feature axis (columns)**: `(B, in)` + `(B, 1)` →
  `(B, in+1)`, appending the magnitude scalar to each sample's vector. It must be `dim=1`; `dim=0` would stack
  them as *more samples* (wrong, and here would fail on mismatched widths). Same pattern appends the prior.
- **`z @ self.ff_B`** — `@` is **matrix multiplication**: `(B, d) @ (d, m) = (B, m)` (used for the random Fourier
  projection, Topic 18).
- **`self.mlp[:-1]` / `self.mlp[-1]`** — an `nn.Sequential` is an ordered list of layers; slicing `[:-1]` runs
  **all layers except the last** (giving the penultimate feature = `loc_emb`) and `[-1]` is the final output
  `Linear`. Running them in two steps is identical to `self.mlp(z)` but exposes the middle vector.
- **`out[:, :self.out_dim]` / `out[:, self.out_dim:]`** — column slices: all rows (`:`), first `out_dim` columns
  (the means) vs the remaining columns (the log-variances) — how one doubled-width layer carries both.
- **`xy, xy_logvar = self.loc_head(loc_in, mag)`** — **tuple unpacking**: the probabilistic head returns two
  tensors `(mean, logvar)`, assigned to the two names at once. The point head returns just `xy`.
- **`if self.code_bits:`** — `None` is falsy, an integer truthy → reads as "if quantization is enabled."
- **Return a `dict` (not a tuple)** — the loop reads named fields `out["csi"]`, `out["xy"]`, `out["xy_logvar"]`
  instead of remembering positions.

### The shared-encoder, two-head design (why it's ISAC)
ONE encoder -> ONE codeword `z` -> TWO heads (decoder = reconstruction, loc_head = position). The two tasks
share all encoder capacity and the same feedback bits; nothing extra is transmitted for positioning. That
is the whole ISAC thesis in one function: the CSI-RS you already send for comms also localizes the UE.
`loc_source` lets you A/B the codeword-direct head against full-CIR upper bounds to prove the compression
costs ~nothing for positioning.

### Research branch (deferred to a later topic)
- **`external_prior`** (`_forward_external_prior`): single pass with a GENUINE external prior `[x,y,conf]`
  (e.g. noisy GPS) fused in. POSITIVE for loc (independent side-info helps). `prior_residual` variant makes
  `xy = prior_xy + learned_delta` so an accurate prior dominates. It uses a zero-init `prior_fuse`
  residual so an untrained model == the plain baseline. We'll walk this when we do the ISAC-frontier code.
  (A `self_aided` sibling — a self-derived-prior 2-round loop — was evaluated, found NEGATIVE, and REMOVED
  from the code; see the historical note in Topic 21.)

---

## Topic 17 — `_QuantizeSTE` / `quantize_ste`: the codeword quantizer (bit budget)

```python
class _QuantizeSTE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, levels):
        return torch.round(x * levels) / levels      # x in [0,1] -> (levels+1) reconstruction points
    @staticmethod
    def backward(ctx, grad_output):
        return grad_output, None                      # straight-through: identity gradient

def quantize_ste(x01, n_bits):
    return _QuantizeSTE.apply(x01, float(2 ** n_bits - 1))
```

### What / the math
A uniform scalar quantizer applied per codeword element. With `n_bits`, $\text{levels} = 2^{\texttt{n\_bits}} - 1$;
$\text{round}(x\cdot\text{levels})/\text{levels}$ snaps each $x \in [0,1]$ to the nearest of $2^{\texttt{n\_bits}}$ uniformly-spaced points
$\{0, 1/\text{levels}, 2/\text{levels}, \dots, 1\}$ (step $1/\text{levels}$). E.g. $\texttt{n\_bits}=2 \to \text{levels}=3 \to \{0, 1/3, 2/3, 1\}$ = 4
levels $= 2^2$. In `MultiTaskAE.forward` it's called as `quantize_ste(torch.sigmoid(z), code_bits)`: the
`sigmoid` first BOUNDS the encoder output to (0,1) so the uniform grid over [0,1] is well-defined (without
bounding, `round` would be unbounded).

### Why straight-through (the whole point)
`round()` is piecewise-constant -> its true derivative is 0 almost everywhere, which would ZERO the gradient
to the encoder and stop it training. The **Straight-Through Estimator** fixes this: `backward` returns
`grad_output` UNCHANGED for `x` (i.e. pretend the quantizer was the identity, $dL/dx = dL/dy$) and `None`
for `levels` (not a differentiable input). So the FORWARD pass uses the discrete rounded codeword (realistic
feedback), while the BACKWARD pass flows gradients as if it were continuous. This is quantization-aware
training (QAT): the encoder learns codes that survive rounding. `ctx` is unused (no saved tensors needed
since the gradient is a fixed identity). `torch.autograd.Function` + `.apply()` is the custom fwd/bwd hook.

![Straight-through estimator: top, the chain z to sigmoid to x to the quantizer Q to discrete codeword y-hat to loss L, where the forward pass uses the discrete rounded value and the backward gradient passes through the quantizer unchanged so dL/dx equals dL/dy-hat; bottom, the quantizer staircase for n_bits=2 with levels 0, 1/3, 2/3, 1 whose true slope is 0 on every flat tread, and the dashed identity line of slope 1 that the STE uses as its backward surrogate](figures/ste.svg)

*Reading the figure.*
- **Top — the forward/backward chain.** Solid grey arrows (→) are the FORWARD pass: the encoder output $z$ is
  squashed by `sigmoid` into $x\in[0,1]$, the quantizer $Q$ snaps it to a discrete level giving the codeword
  $\hat y$, which flows on to the loss $L$. Blue dashed arrows (←) are the BACKWARD pass (gradients). The key
  event is at $Q$: the incoming gradient $\partial L/\partial\hat y$ passes through **unchanged**, so
  $\partial L/\partial x = \partial L/\partial\hat y$ (green), and then continues normally ($\times\sigma'(z)$)
  back into the encoder. The green tag states the rule — backward treats $Q$ as the identity ($\mathrm{d}\hat y/\mathrm{d}x:=1$) —
  and the red line reminds you the *true* slope it replaces is $0$.
- **Bottom — why that replacement is necessary.** The grey staircase is the actual quantizer $Q(x)$ for
  `n_bits=2` (levels $\{0,\tfrac13,\tfrac23,1\}$). On every flat tread its real derivative is $0$ (the red
  segment marks one), so the honest gradient would be $0$ almost everywhere and the encoder would never learn.
  The green dashed line is the STE **surrogate** $y=x$ (slope $1$): in the backward pass we pretend the staircase
  is this line, which lets a non-zero gradient flow while the forward pass still uses the real (discrete) steps.
  Forward realism + backward trainability — that is the whole trick.

### Why it matters for the thesis
- **Bit budget:** feedback size $= \texttt{encoded\_dim}\times\texttt{code\_bits}$ bits -> lets DL be compared to Rel-16 eType-II /
  CS-OMP at MATCHED overhead (the sec 4c story). `code_bits=None` = continuous codeword (recon-quality
  experiments that ignore bits).
- **38.843 Case 2-1** (fixed quantization-aware): a FIXED uniform grid applied during training (vs Case 2-2 =
  trainable/learned quantization). Because it's in the forward pass while training, QAT recovers most of the
  loss -> the overhead-pareto finding "**2-bit ~= 6-bit once quantized**", knee at 512 b/UE. Cross-ref
  [[realistic-impairments-scope]].

---

## Topic 18 — `LocHead`: Head B (codeword -> position), with the probabilistic sigma head

An MLP mapping `loc_in` (+ optional `mag` + optional `prior`) -> `[X, Y]`. This is where the `log_mag`
distance cue (Topic 10) actually ENTERS the position estimator.

### Input assembly (`__init__` + top of `forward`)
$\texttt{d\_in} = \texttt{in\_dim} + (1 \text{ if use\_magnitude}) + \texttt{prior\_dim}$. So the head input is the codeword (or full-CIR),
concatenated with the standardized `log_mag` scalar (the distance cue) and, if used, a `[x,y,conf]` prior.
`forward` does exactly this concatenation (`torch.cat([z, mag], 1)`, then `[.., prior]`).

### Random Fourier features (optional, `fourier_features > 0`)
Lifts the input via $\gamma(z) = [\sin(2\pi\, zB),\ \cos(2\pi\, zB)]$, with $B$ a FIXED random matrix
$\sim \mathcal{N}(0, \text{fourier\_scale}^2)$ of shape $(\texttt{d\_in}, \texttt{fourier\_features})$, registered as a BUFFER (saved in the
checkpoint, reproduced deterministically; not trained). Output width $2\times\texttt{fourier\_features}$. WHY: the
CSI->position map is non-smooth/high-frequency, and plain MLPs have a spectral bias (learn low frequencies
first, struggle with high) -> KNN/smoothing fail here (see [[localization-analysis]]). RFFs are the
established fix (Tancik et al. 2020; Rahimi & Recht 2007). Default 0 = plain MLP (unchanged behavior).

### The MLP body + output width
Each hidden layer = `Linear -> BatchNorm1d -> ReLU -> Dropout`. Final Linear width:
- point head: `out_dim` (=2, [X,Y]).
- coupled probabilistic head (`loc_prob` and NOT `sigma_detached`): $\texttt{out\_dim}\times 2$ = means + raw log-variances.
`out_act` (sigmoid default) matches the feed's [0,1] position normalization (tanh / none also available;
`none` used in residual mode where pos = prior + raw delta).

### `loc_emb` (the chart embedding)
`self._emb = self.mlp[:-1](z)` = the penultimate feature (everything except the final Linear), then
`out = self.mlp[-1](self._emb)`. Param-identical to `self.mlp(z)` (checkpoints unchanged) but EXPOSES the
penultimate representation as `loc_emb` for the channel-charting / contrastive loss (NULL at scale, but the
hook is live).

**For-dummies: what `loc_emb` is and why it exists.** `loc_emb` is the loc head's *penultimate* output — the
feature vector produced by every layer EXCEPT the final position-outputting one. If the head is
$\dots\to \text{hidden}(128)\to \text{final Linear}\to (X,Y)$, then `loc_emb` is that 128-number vector just
before the last step: the network's rich internal "summary" of the UE, from which the last layer reads off the
position. **Channel charting** is an *unsupervised* idea — arrange all channels on a low-dimensional map so that
*similar* channels sit close together, hoping the map recovers the spatial layout WITHOUT using position labels.
The tool that shapes such a map is a *contrastive loss* acting on `loc_emb`: pull embeddings of spatially CLOSE
UEs together, push spatially FAR UEs apart, so that *distance in embedding space $\approx$ distance in real
space*. Achieving that improves generalization on the GEOGRAPHIC split (held-out map regions), because the head
learns smooth spatial structure instead of memorizing individual UEs. Why the penultimate layer and not the
final $(X,Y)$: the 2-number output is too small to shape with a metric loss; the 128-dim penultimate vector is a
far richer space where "nearby = similar" can be enforced.

**The right mental model: it is a position embedding, exactly like a WORD embedding.** Word embeddings
(word2vec and kin) learn a vector space where *geometry encodes a similarity you care about*: words used in
similar contexts land close, so distance $\approx$ semantic similarity. Channel charting is the same recipe one
field over — learn a space where *distance $\approx$ physical proximity* — with the same tool, a
contrastive/metric loss on a penultimate embedding. So `loc_emb` is a "position embedding" in the same sense a
word vector is a "word embedding." The analogy is exact, not loose.

But the analogy also explains *when* such embeddings win: **when labels are scarce but raw data is abundant.**
word2vec never sees a "meaning" label — it exploits an ocean of unlabeled text. Channel charting's whole selling
point is identical: learn positioning from UNLABELED channels (no position labels). Its advantage is *label
efficiency*, not raw accuracy.

**Result in this project: NULL at scale — and diagnosably so.** We ran in a LABEL-RICH regime (abundant
ray-traced `(channel, position)` pairs), so plain supervised training already extracted whatever the single-gNB
channel could give; an unsupervised shaping term only rearranges the *same information* (it cannot create new
information), so on top of saturated supervision it added $\approx 0$ — the label-efficiency advantage had
nothing to exploit. Crucially the null is *diagnosable, not a verdict against embeddings*: the identifiability
diagnostic showed measured ambiguity $\approx 0$ (distinct positions already map to distinguishable channels), so
the loc floor was a *generalization/missing-information* limit, NOT a confusable-representation limit — and
representation shaping cannot fix an information limit. The lever that actually moved the floor was new
*information* via multi-gNB, not a better-arranged embedding. That is exactly why the hook stays live so
`loc_contrast_weight > 0` can switch it on (Topics 48/49): in a **label-scarce or cross-scene few-shot** regime
(where [[cross-scene-generalization]] showed the fingerprint collapses and only a little labeled data is
available) the label-efficiency of charting could still pay off — it is parked, not disproven. Cross-ref
[[identifiability-diagnostic]], [[localization-analysis]].

### Probabilistic head + the decoupled-sigma KEEPER (#5)
- `loc_prob=True` -> per-UE diagonal Gaussian: `(mean, logvar)`, i.e. position + ALEATORIC uncertainty.
  Trained by Gaussian NLL. Maps onto the 38.857 sec 9 Protection Level.
- **`sigma_detached=True`** (the KEEPER): the log-variance comes from a SEPARATE `logvar_head` reading the
  feature **detached** (`self.logvar_head(z.detach())`), while the main MLP emits only the mean. So sigma is
  a PASSIVE calibrated error-estimator that cannot reshape the shared representation. This lets the
  multi-task balance keep a well-scaled MSE mean-loss (recon<->loc stays conditioned) while sigma is fit by a
  decoupled NLL term -> fixes the NLL-scale recon COLLAPSE. Result: a calibrated per-UE sigma essentially FOR
  FREE (-8.56 dB / 4.7 m, matching the plain-MSE point). **Rule:** the sigma-NLL term must stay OUTSIDE the
  uncertainty-weighting (folding it in diverges) — same gradient isolation that makes it free. Cross-ref
  [[self-aided-probabilistic-pareto]].
- `forward` returns: point head -> `out_act(out)`; coupled prob -> `(out_act(mean), logvar)`; detached ->
  `(out_act(out), logvar_head(z.detach()))`.

### For-dummies derivation: `loc_fourier_features`/`scale`, `loc_prob`, `loc_sigma_detached`, step by step
This expands the bullets above from the ground up, with every step of the math.

#### First, one fact to reuse: the loc head is ALWAYS an MLP
For *every* `loc_source` (`bottleneck`, `channel`, `channel_conv`, `decoder`), the position head is the same
fully-connected MLP; only the *front-end feeding it* differs (Topic 19). So everything below — and the Fourier
features — applies to all `loc_source` values, not just `channel`.

#### `loc_fourier_features` / `loc_fourier_scale` — beating the MLP's spectral bias
**The problem.** A plain MLP has a proven property called *spectral bias*: during training it learns the
*low-frequency* (slowly-varying) part of a function quickly, and the *high-frequency* (rapidly-varying) part
slowly or not at all. "Frequency" = how fast the output changes as the input changes. For localization this
hurts: the map from channel-features to position can be high-frequency — two channels that are numerically
close can belong to positions meters apart (especially in NLOS) — so a vanilla MLP outputs a blurred, averaged
position.

**The fix (Tancik et al. 2020; Rahimi & Recht 2007), step by step.** Pass the head input through many sinusoids
of different frequencies FIRST, so the MLP only has to *combine* ready-made high-frequency pieces (an easy,
low-frequency job). Let the head input be a vector $z$ of length $d$.
1. **Fixed random projection matrix** $B$ of shape $(d\times m)$, $m=\texttt{loc\_fourier\_features}$, each entry
   $B_{ij}\sim\mathcal N(0, s^2)$ with $s=\texttt{loc\_fourier\_scale}$. Drawn ONCE at init, never trained,
   saved as a buffer (so it reproduces at load).
2. **Project:** $p = 2\pi\,(zB)$, a length-$m$ vector; component $p_j = 2\pi\sum_i z_i B_{ij}$.
3. **Lift to sinusoids:** $\gamma(z) = [\sin p_1,\dots,\sin p_m,\ \cos p_1,\dots,\cos p_m]$, length $2m$.
4. **Feed $\gamma(z)$ to the MLP** instead of $z$.

Why both $\sin$ and $\cos$: a $(\sin,\cos)$ pair of the same argument represents a sinusoid of any phase shift,
so together they are a complete little Fourier basis at each random frequency — hence output width $2m$.

**What `loc_fourier_scale` ($s$) controls — a 1-D example.** Take $z$ scalar, $m=1$, $B=[s]$: then
$\gamma(z)=[\sin(2\pi s z),\cos(2\pi s z)]$. The argument advances by a full $2\pi$ (one oscillation) when $z$
advances by $\Delta z = 1/s$. So $s$ sets how many oscillations occur per unit of $z$: **large $s$** → fine
spatial detail (but fits noise / overfits if too large); **small $s$** → smooth, low-frequency features (close
to no encoding). So $s$ is a *bandwidth* control; $m$ is *how many* random frequencies you sample ($0$ = off).

#### `loc_prob` — from a point to a Gaussian
A plain head outputs one position $\mu=(\mu_x,\mu_y)$ and nothing else, so it cannot say *how sure* it is. The
probabilistic head instead predicts, per UE, a **Gaussian distribution** over position: a mean $\mu$ and a
per-coordinate variance $\sigma^2$ (how spread-out / uncertain it is). Concretely the head emits the mean and
the **log-variance** $\ell=\log\sigma^2$ (two extra numbers). We emit $\ell$ rather than $\sigma^2$ so that
$\sigma^2=e^{\ell}$ is *always positive* (a variance cannot be negative) and training is numerically stable.

**The loss (negative log-likelihood), derived.** "Likelihood" = how probable the *true* position $y$ is under
the Gaussian the head predicted. We train the head to make the truth probable, i.e. we MINIMIZE the negative
log-likelihood (NLL). A 1-D Gaussian with mean $\mu$, variance $\sigma^2$ has density
$$f(y) = \frac{1}{\sqrt{2\pi\sigma^2}}\,\exp\!\left(-\frac{(y-\mu)^2}{2\sigma^2}\right).$$
Take $-\log$ of it:
$$-\log f(y) = \tfrac12\frac{(y-\mu)^2}{\sigma^2} + \tfrac12\log(2\pi\sigma^2).$$
Drop the constant $\tfrac12\log 2\pi$ (it does not change where the minimum is) and substitute $\sigma^2=e^\ell$
(so $1/\sigma^2=e^{-\ell}$ and $\log\sigma^2=\ell$):
$$\boxed{\;\text{NLL}_{\text{coord}} = \tfrac12\big[(y-\mu)^2\,e^{-\ell} + \ell\big]\;}$$
Sum over the two coordinates $x,y$ for the per-UE loss.

**Read the two terms (the intuition).**
- $(y-\mu)^2\,e^{-\ell}$ = the squared error, *weighted by* $1/\sigma^2$ (the "precision"). If the head declares
  high uncertainty (big $\sigma^2$, big $\ell$), this term shrinks — a hard UE is allowed a large error without
  heavily punishing the mean.
- $+\,\ell$ ($=+\log\sigma^2$) = a penalty for *claiming* uncertainty. Without it the head would cheat by sending
  $\sigma^2\to\infty$ to zero out the first term; this term forbids that.

**Why the uncertainty comes out CALIBRATED (the key step).** Hold $\mu$ fixed and minimize over $\ell$.
Differentiate and set to zero:
$$\frac{d}{d\ell}\;\tfrac12\big[(y-\mu)^2 e^{-\ell}+\ell\big] = \tfrac12\big[-(y-\mu)^2 e^{-\ell}+1\big]=0
\;\Longrightarrow\; e^{\ell}=(y-\mu)^2 \;\Longrightarrow\; \sigma^2=(y-\mu)^2.$$
So the loss is smallest exactly when the **predicted variance equals the actual squared error**. That is *why*
$\sigma$ becomes a trustworthy error bar — it is the loss's own optimum, not a heuristic. (Origin: Nix & Weigend
1994; Kendall & Gal 2017. Roadmap #5.)

**"But if $\sigma^2$ should just equal $(y-\mu)^2$, why not output that directly?"** A natural question — the
answer pins down why $\sigma$ must be a *learned network* and not a stored number.
- *At training time you know the truth; at test time you don't.* During training the model has the true position
  $y$, so it can indeed compute $(y-\mu)^2$ for that UE. But localization exists precisely because at deployment
  $y$ is UNKNOWN — it is the very thing being predicted. When a real UE arrives you have the channel and produce
  $\mu$, but there is no $y$ to subtract, so $(y-\mu)^2$ is uncomputable at exactly the moment the uncertainty is
  needed. The $\sigma$ head therefore learns a *function from channel features to expected error* — "channels
  that look like this tend to be off by about this much" (NLOS / weak-magnitude → large $\sigma$; clean LOS →
  small $\sigma$) — so it can still emit a sensible $\sigma$ when $y$ is gone. (Analogy: a student practicing with
  an answer key knows each error exactly; in the real exam there is no key, yet they must still say "confident"
  or "unsure" — which requires having learned to judge difficulty from the *question*, not the absent answer.)
- *$\sigma^2$ is an AVERAGE error, not one sample's error.* Even where $y$ is available, a single $(y-\mu)^2$ is
  one noisy draw. The calibration optimum is really $\sigma^2(x)=\mathbb{E}\big[(y-\mu)^2 \mid \text{features }x\big]$,
  the *expected* squared error over all UEs whose channels resemble $x$ — a smooth conditional average. The head,
  trained across many UEs, learns that smoothed expectation; "just output $(y-\mu)^2$" would return one jumpy
  point even where it exists. So the mean answers "where is the UE?" while the $\sigma$ head answers a genuinely
  DIFFERENT prediction problem — "given only this channel, how large is my error typically going to be?" — whose
  target vanishes at test time, which is exactly why it must be learned rather than computed.

#### Prerequisite primer: how training works at the neuron level (so "gradient" and "detach" mean something)
`loc_sigma_detached` is about *gradients*, so here is the whole machine from zero.
- **A neuron** takes inputs $x=(x_1,\dots,x_n)$, has *parameters* weights $w$ and bias $b$, and computes a
  weighted sum $z=\sum_i w_i x_i + b$ then an activation $a=g(z)$ (e.g. ReLU $g(z)=\max(0,z)$). A network is
  many neurons in layers; each layer's outputs feed the next. The $w$'s and $b$'s are what training *learns*.

**Aside — what the activation (ReLU) is FOR.** The activation is the **nonlinearity**, and it is not optional
decoration: two `Linear` layers with nothing between them collapse into a single `Linear`
($B(Ax+a)+b$ is again just "matrix times $x$ plus bias"), so a network with no activations can only represent a
straight-line map no matter how deep. ReLU, $g(z)=\max(0,z)$, is the standard choice because (i) its gradient is
a clean $1$ on the active side, so gradients flow without the vanishing that plagues sigmoid/tanh, and (ii) it
acts as a **learnable gate**: a neuron stays silent (output 0) until its input $wx+b$ crosses a threshold set by
the bias $b$, then turns on with slope $w$. A layer of such gates carves the input into regions and fits a
different linear piece in each — a piecewise-linear function that, with enough neurons, approximates any
continuous function. The figure makes both halves concrete:

![ReLU as a gate and a layer of ReLUs as a piecewise-linear function: left, one ReLU a = max(0, w x + b) is flat at zero (off) until the kink at x = -b/w then rises with slope w (on), and the bias b moves the kink (shown by a dashed shifted hinge); right, a weighted sum of several ReLUs is a piecewise-linear curve with one kink per neuron that approximates a smooth target, the intervals between kinks being the linear regions](figures/relu_piecewise.svg)

*Reading the figure.* **Left — one ReLU:** the output is flat at 0 ("off") until the **kink** at $x=-b/w$, then
rises with slope $w$ ("on"). The bias $b$ *chooses where the kink sits* (the dashed hinge is the same neuron with
a larger $b$, its kink shifted right). **Right — a layer of ReLUs:** summing several such hinges (with learned
weights $c_i$) gives a **piecewise-linear** function — one kink per neuron, linear between kinks (the "regions").
Enough neurons ⇒ enough kinks ⇒ you can trace any continuous curve (the dashed target). The zeroing of negatives
is exactly the *gate* that places each kink; that is why "pass positives, zero negatives" is useful, not
arbitrary. (This is the nonlinearity used inside `prior_fuse` in Topic 21.)
- **Forward pass + loss.** Push an input through all layers → a prediction; compare it to the truth $y$ with a
  *loss*, one number measuring wrongness, e.g. $L=(\hat X-X)^2+(\hat Y-Y)^2$. The goal of training is to choose
  all $w,b$ that make $L$ small on average.
- **Gradient.** For one weight, the partial derivative $\partial L/\partial w$ says "if I nudge $w$ up a tiny
  bit, does $L$ rise or fall, and how fast?" $>0$ → decrease $w$; $<0$ → increase $w$. The *gradient* is
  $\partial L/\partial w$ for EVERY parameter — the direction of steepest increase of $L$.
- **Gradient descent (the update).** Step opposite the gradient: $\;w \leftarrow w - \eta\,\partial L/\partial w$,
  with $\eta$ the *learning rate* (step size). Repeated over batches, $L$ falls. (AdamW is a refined version of
  this same rule.)
- **Backpropagation = the chain rule.** A deep weight affects $L$ only indirectly, through later layers. The
  chain rule composes the local derivatives along the path: if $L$ depends on $a$ and $a$ on $w$, then
  $\partial L/\partial w = (\partial L/\partial a)(\partial a/\partial w)$. Backprop starts at $L$ and walks
  *backward* layer by layer, multiplying these local derivatives, producing $\partial L/\partial w$ for all
  weights. Picture: the gradient "flows backward" from the loss to every weight.
- **What `.detach()` does.** It replaces a tensor with a copy marked "constant — no derivatives through me."
  When backprop's backward flow reaches a detached tensor, it **stops there** and does not continue to the
  parameters that produced it. `detach` = a wall gradients cannot cross. This is the exact mechanism used next.

**From code lines to autograd operations (what PyTorch actually does).** The primer above is the *math*; the
figure below maps it to the five lines of PyTorch you read in `multitask_train.py`, and shows what each one does
internally. The key idea it makes concrete: writing a forward line does two things at once — it computes values
*and* silently records the operations onto a graph (the "tape"); nothing about the weights changes until
`optimizer.step()`. And `z.detach()` is shown for what it literally is — a tensor that shares the same numbers
(`.data`) but carries `grad_fn = None`, so the backward walk stops at it. That is the same $\sigma$-head wall
from the diagrams above, now seen from the *code* side.

![PyTorch autograd, code versus internals: a two-column map of one training step — out = model(x) and loss = criterion(out, y) build the graph on the forward pass; loss.backward() walks the graph in reverse and fills each parameter's .grad; optimizer.step() updates each weight by w minus learning-rate times its .grad; optimizer.zero_grad() resets the gradients — plus insets on the anatomy of a tensor (.data, .requires_grad, .grad, .grad_fn) and how z.detach() shares .data but sets grad_fn to None so the backward pass stops there](figures/autograd.svg)

*Reading the figure.* Each LEFT box is a line you write; the arrow points to what autograd does for it (colour =
phase: grey forward, blue backward, green update, red reset).
- **`out = model(x)` / `loss = criterion(out, y)`** — the FORWARD pass. Besides computing numbers, autograd
  records every operation onto the graph and stores in each tensor a `grad_fn` (a pointer to the op that made
  it). `loss` is the scalar root of that graph.
- **`loss.backward()`** — the BACKWARD pass. Autograd walks the graph in reverse from `loss`, applies the chain
  rule, and deposits $\partial L/\partial(\cdot)$ into each parameter's `.grad`. Weights are **not** changed yet.
- **`optimizer.step()`** — now the update $w \leftarrow w - \eta\,w.\texttt{grad}$ is applied to every parameter.
- **`optimizer.zero_grad()`** — clears every `.grad` back to 0; without it the next step's gradients would ADD on
  top of this step's (PyTorch accumulates by default).
- **Inset "Anatomy of a tensor"** — the four fields that make the above work: `.data` (the numbers),
  `.requires_grad` (track it or not), `.grad` (where `backward()` writes), `.grad_fn` (its edge in the graph).
- **Inset "What `z.detach()` does"** — a copy sharing `.data` (so values still flow forward) but with
  `grad_fn = None` (so `backward()` stops) — the code-level view of the decoupled-$\sigma$ wall.

**Worked numerical example (two-layer chain).** Take the smallest network that still has "depth": one input,
two weights applied one after the other, then a squared-error loss.
$$h = w_1\, x, \qquad \text{pred} = w_2\, h, \qquad L = (\text{pred}-y)^2.$$
Concrete numbers: $x=2$, true $y=10$, and current weights $w_1=0.5$, $w_2=3$.

*Forward pass* (push the input through to the loss):
$$h = 0.5\cdot 2 = 1, \qquad \text{pred} = 3\cdot 1 = 3, \qquad L = (3-10)^2 = 49.$$

*Backward pass* (start at the loss, walk backward). First the derivative of the loss w.r.t. the prediction —
this is the number the whole backward flow starts from:
$$\frac{\partial L}{\partial \text{pred}} = 2(\text{pred}-y) = 2(3-10) = -14.$$
The NEAR weight $w_2$: since $\text{pred}=w_2 h$, the local derivative is $\partial\text{pred}/\partial w_2 = h = 1$, so
$$\frac{\partial L}{\partial w_2} = \frac{\partial L}{\partial \text{pred}}\cdot\frac{\partial \text{pred}}{\partial w_2} = -14\cdot 1 = -14.$$
The FAR weight $w_1$ reaches the loss only through $h$ then $\text{pred}$, so we chain three factors — and the
first factor is the SAME $-14$ we already computed (this reuse is exactly what makes backprop efficient):
$$\frac{\partial L}{\partial w_1} = \underbrace{\frac{\partial L}{\partial \text{pred}}}_{-14}\cdot \underbrace{\frac{\partial \text{pred}}{\partial h}}_{w_2=3}\cdot \underbrace{\frac{\partial h}{\partial w_1}}_{x=2} = -14\cdot 3\cdot 2 = -84.$$

*Update* (learning rate $\eta=0.01$, rule $w\leftarrow w-\eta\,\partial L/\partial w$):
$$w_2 \leftarrow 3 - 0.01(-14) = 3.14, \qquad w_1 \leftarrow 0.5 - 0.01(-84) = 1.34.$$

*Check it improved:* $h = 1.34\cdot 2 = 2.68$, $\text{pred}=3.14\cdot 2.68 \approx 8.42$,
$L=(8.42-10)^2\approx 2.51$ — down from $49$ in ONE step. Two lessons: the gradient literally flowed backward
(compute $\partial L/\partial\text{pred}$ once, reuse it for both weights), and the far weight's gradient is the
product of the local derivatives along its path ($-14\times 3\times 2$).

*Where `detach` would cut:* if $h$ were detached before layer 2, the backward flow hits the wall at $h$ →
$\partial L/\partial w_1 = 0$, so $w_1$ does NOT update (only $w_2$ learns). That is precisely how
`loc_sigma_detached` stops the $\sigma$-loss from reaching the mean and the shared encoder.

![Backpropagation on the two-layer example: forward pass gives h=1, pred=3, L=49; backward pass by the chain rule gives dL/dpred=-14, dL/dh=-42, dL/dw1=-84, dL/dw2=-14; a detach wall at h shows that detaching h zeroes dL/dw1 and freezes w1 so only w2 updates](figures/backprop_example.svg)

*Reading the figure (top to bottom).*
- **Forward row (grey, →)** — the values computed left to right: $x=2$, then $h=w_1x=1$, then
  $\text{pred}=w_2h=3$, then $L=(\text{pred}-y)^2=49$. Each arrow is labelled with the operation applied.
- **Backward row (blue, ←)** — the same edges walked in REVERSE, each carrying a gradient of $L$. Start at
  $\partial L/\partial\text{pred}=-14$; multiply by the local derivative $w_2=3$ to get $\partial L/\partial h=-42$;
  multiply by $x=2$ to get $\partial L/\partial w_1=-84$. That IS the chain rule — every step multiplies the
  running gradient by one more local derivative, reusing the number from the step before.
- **Weight boxes** — each weight gets its own gradient and takes a step $w\leftarrow w-\eta\,\partial L/\partial w$
  ($\eta=0.01$): $w_2:3\to 3.14$, $w_1:0.5\to 1.34$.
- **The crimson wall (`h.detach()`)** — the "what-if". If $h$ is detached, the blue backward flow STOPS at the
  wall (red ✕); the segment onward to $w_1$ is dead (dashed), so $\partial L/\partial w_1=0$ and $w_1$ is frozen —
  only $w_2$ still learns. That severing is exactly what `loc_sigma_detached` does to keep the σ-loss from
  reaching the mean and the shared encoder.

**The whole gradient flow, drawn** (forward values → left-to-right, backward gradients ← right-to-left; the
recon + loc gradients reach the shared encoder and sum, the $\sigma$-gradient is stopped by the `z.detach()`
wall):

![Gradient flow through the multi-task autoencoder: forward values flow left-to-right through encoder to codeword z to the three heads and losses; backward gradients flow right-to-left, recon and loc reaching the shared encoder while the sigma gradient is blocked at the z.detach() wall](figures/gradient_flow.svg)

*Reading the figure.* Solid grey arrows are the FORWARD pass (values): $x\to$ Encoder $\to$ codeword $z\to$ the
three heads $\to$ outputs $\to$ losses. Coloured dashed arrows are the BACKWARD pass (gradients), one colour per
loss:
- **$\partial L_{\text{rec}}$ (green)** and **$\partial L_{\text{loc}}$ (blue)** both flow back through $z$ into
  the shared Encoder and SUM there — that is how one encoder learns to serve both tasks from the same codeword.
- **$\partial L_{\sigma}$ (amber)** updates only the σ head and is STOPPED by the `z.detach()` wall before it can
  reach $z$ or the Encoder.

Note the asymmetry the wall creates: forward, the σ head still reads $z$'s value (the wall blocks *gradients*,
not *values*); backward, its gradient cannot cross. This is the same mechanism as the small two-layer example
above, applied to the real network — and it is why the decoupled-σ head is calibrated yet "free".

#### One net or two? Shared encoder, separate heads (where the coupling lives)
A natural question: is the network that outputs the position the SAME network that reconstructs the CSI? The
answer is *partly*. There is ONE **shared encoder** mapping the input $x$ to the codeword $z$; from $z$ the model
**branches** into separate heads — a decoder head (CSI), a mean head (position), and a $\sigma$ head
(log-variance). The heads do NOT share weights *with each other* (each has its own); they all sit on top of the
same encoder. Training uses a SINGLE scalar loss, a weighted sum
$$L_{\text{total}} = w_{\text{rec}}\,L_{\text{rec}} + w_{\text{loc}}\,L_{\text{loc}}\;(+\,L_\sigma).$$
Backpropagation from that one number sends each head its OWN gradient (the decoder head sees only
$L_{\text{rec}}$, the mean head only $L_{\text{loc}}$, the $\sigma$ head only $L_\sigma$), while the shared
encoder receives the **sum** of the gradients from every task. *That summation at the encoder is the physical
seat of all "coupling" between the tasks* — exactly what the gradient-flow figure above draws. If one task emits
a badly-scaled gradient, it floods the shared encoder and disturbs the other: the "recon collapse."

**Two distinct jobs of the probabilistic head — do not conflate them.** The calibration result
$\sigma^2=(y-\mu)^2$ is easy to misread. It does NOT say the variance helps make the position more accurate. It
says: *given whatever error the mean currently has, the best $\sigma$ is the one that honestly reports that
error's size.* So the head does two separate things:
- **Mean $\mu$ — accuracy:** be close to the true position (driven by the squared-error part).
- **Variance $\sigma^2$ — honesty / calibration:** correctly report how wrong the mean is right now. It
  *measures* the mean; it does not *improve* it.

Keeping these two jobs mentally separate is the key to the decoupled design below: we want $\sigma$ to be a
passive *measuring instrument*, never a force that reshapes the representation it is supposed to measure.

#### `loc_sigma_detached` — keep the calibration, fix the balance
**Two problems with the plain (coupled) version above.**
(1) *Scale*: the NLL is large and swings during training, so under fixed multi-task weighting it overpowers the
recon loss and collapses reconstruction.
(2) *Coupling*: in the coupled head the single NLL trains the mean $\mu$ AND the log-variance $\ell$ *together*
(the "hold $\mu$ fixed" step used above was only an ANALYSIS trick to locate the optimum — the real optimizer
never freezes $\mu$). Because both read the SAME shared features, gradients from the $\sigma$ term flow back and
*distort the representation* (the head can lower NLL by reshaping features instead of improving the mean).

*Is coupling itself the problem? No.* Gradients that depend on other parameters are the NORMAL state of a neural
net — the chain rule guarantees it (in the two-layer example, $\partial L/\partial w_1 = -14\cdot w_2\cdot x$
literally depends on $w_2$). We neither can nor should make every gradient independent. Three SPECIFIC properties
turn *this* coupling from harmless into harmful:
- **Unbounded rescaling (ill-conditioning).** The mean's gradient carries a factor $1/\sigma^2$ (derived below).
  Ordinary weight-to-weight coupling produces controlled magnitudes; a $1/\sigma^2$ factor can blow up
  ($\sigma\!\to\!0$) or vanish ($\sigma\!\to\!\infty$) for reasons unrelated to the position error.
- **Leakage into a shared backbone.** That wildly-scaled loc gradient then ADDS onto the recon gradient at the
  shared encoder, so a swing in $\sigma$ shoves the encoder around and knocks over reconstruction.
- **A measurement steering the thing it measures.** $\sigma$'s job is to *report* confidence — a passive
  instrument. Through $1/\sigma^2$ it instead gets a vote in how the shared representation is shaped. We want
  $\sigma$ to observe, not drive.

**The fix: split the job in two, and cut the gradient between them.**
- Train the **mean** with plain mean-squared error, which is well-scaled ($O(1)$) and balances cleanly with
  recon: $\;\ell_{\text{loc}} = \text{MSE}(\mu, y)$.
- Fit the **sigma** with a SEPARATE small head that reads the shared feature **detached**:
  $\;\ell_{\sigma} = \text{NLL}\big(\mu.\text{detach}(),\,\ell,\,y\big).$

**What `.detach()` does, mechanically.** Backpropagation sends gradients backward through the computation graph.
`.detach()` makes a copy that is treated as a *constant* — no gradient passes through it. So in $\ell_\sigma$:
$$\frac{\partial \ell_\sigma}{\partial(\text{logvar-head weights})}\neq 0\ \ (\text{the }\sigma\text{ head learns}),
\qquad
\frac{\partial \ell_\sigma}{\partial \mu}=0,\ \ \frac{\partial \ell_\sigma}{\partial(\text{shared encoder})}=0.$$
The $\sigma$ term updates only its own little head; the mean and the shared representation are untouched by it.

**Why this keeps calibration AND fixes recon.** Because $\mu$ is a constant inside $\ell_\sigma$, the exact same
"minimize over $\ell$" derivation gives $\sigma^2=(y-\mu)^2$ again — the $\sigma$ head still learns the true
squared error of the MSE-trained mean, so **calibration survives**. Meanwhile the mean is trained purely by MSE,
which is well-conditioned and balances against recon, so **the recon collapse is gone**. Net: a passive,
calibrated per-UE $\sigma$ essentially for free ($-8.56$ dB recon / $4.7$ m loc, matching the plain-MSE point).
**Rule:** the $\sigma$-NLL term must stay OUTSIDE the uncertainty-weighting (folding it in diverges) — the same
gradient isolation is what makes it free. Cross-ref [[self-aided-probabilistic-pareto]].

**Worked numerical example (one UE, one coordinate).** Say the mean head currently predicts $\mu=3$, the truth
is $y=5$, and the current log-variance is $\ell=0$ (so $\sigma^2=e^0=1$). Squared error $=(y-\mu)^2=(5-3)^2=4$.

*Mean update (via the MSE term $\ell_{\text{loc}}$).* $\ell_{\text{loc}}=(\mu-y)^2$, so
$\partial\ell_{\text{loc}}/\partial\mu = 2(\mu-y) = 2(3-5) = -4$. This gradient flows into the mean head and the
shared encoder, nudging $\mu$ UP toward $5$ (correct direction). Its size, $2(\mu-y)$, has NO dependence on
$\sigma$ — a clean, $O(1)$, well-behaved signal.

*Sigma update (via the detached NLL term $\ell_\sigma$).* $\ell_\sigma=\tfrac12[(y-\mu_{\text{det}})^2 e^{-\ell}+\ell]$
with $\mu_{\text{det}}=3$ frozen. The gradient w.r.t. the log-variance is
$\partial\ell_\sigma/\partial\ell = \tfrac12[-(y-\mu)^2 e^{-\ell}+1] = \tfrac12[-4\cdot 1 + 1] = -1.5$. Negative →
increase $\ell$ → increase $\sigma^2$ from $1$ toward the optimum $\sigma^2=(y-\mu)^2=4$ (i.e. $\ell=\ln 4\approx 1.386$),
at which point the head's reported variance MATCHES the actual squared error = calibrated. Crucially
$\partial\ell_\sigma/\partial\mu=0$ (the `detach` wall), so this term does NOT move the mean.

*Contrast — the COUPLED NLL that this fixes.* There the mean gradient is
$\partial/\partial\mu\,\tfrac12[(y-\mu)^2 e^{-\ell}+\ell] = -(y-\mu)e^{-\ell} = -(y-\mu)/\sigma^2$. Note the
$1/\sigma^2$ factor: when the head is confident ($\sigma^2$ small) the mean gradient is AMPLIFIED (here, with
$\sigma^2\to 0.25$ it would be $-8\times$ instead of $-4$); when uncertain it is suppressed. That $\sigma$-dependent,
swinging magnitude is exactly what unbalances the multi-task loss and collapses recon. The decoupled MSE
gradient $2(\mu-y)$ has no such factor — constant scale, stable balance — which is the whole point.

**Why $1/\sigma^2$ is not arbitrary — and why it still misfires here (heteroscedastic regression).** The
$1/\sigma^2$ weighting has a respectable origin. In *heteroscedastic regression* (a regression where different
samples carry different amounts of noise — "hetero-scedastic" = "different spread"), weighting each sample's
error by its precision $1/\sigma^2$ is the statistically CORRECT move: a genuinely noisy label is unreliable, so
you trust it less and let it pull the weights less (this is weighted least squares). One might therefore expect
"more uncertain UE $\Rightarrow$ update its head *more*" — but the mechanics say the opposite: $1/\sigma^2$ in the
denominator makes a large $\sigma^2$ *shrink* the update. That is correct behaviour **only when $\sigma^2$ is
label noise**. In our problem the position label $y$ comes from ray tracing — it is **exact**; the large $\sigma$
of a hard UE (deep NLOS, far) is the model's own *difficulty*, not noise in the answer. So the $1/\sigma^2$
factor down-weights precisely the hard UEs we most want to fix — the mean *gives up* on them. Worse, near
calibration $\sigma^2\approx(y-\mu)^2$, so
$$\frac{\partial\,\text{NLL}}{\partial\mu}\;\approx\;-\frac{(y-\mu)}{(y-\mu)^2}\;=\;-\frac{1}{\,y-\mu\,},$$
i.e. the mean's gradient scales like $1/|\text{error}|$: **the more wrong the position, the SMALLER the
update** — the exact inverse of plain MSE, whose gradient $-2(y-\mu)$ grows WITH the error. Decoupling restores
the sensible "bigger error $\to$ bigger push" for the mean (via MSE) while $\sigma$ still reports that error
honestly (via the detached NLL).

---

## Topic 19 — `loc_source` variants (Head B input) — the upper bounds, `channel_conv` in depth

`loc_source` (set at init) decides WHAT Head B reads; `forward` computes `loc_in` accordingly. The head's
`in_dim` is `encoded_dim` for `bottleneck`, else $2 N_c N_t$ ($=8192$ for $64\times 64$ = the flattened full CIR).

- **`bottleneck`** (thesis default): `loc_in = z` — the compressed codeword. "Free ISAC."
- **`channel`**: `loc_in = x.reshape(B, -1)` — the raw 8192-dim full CIR straight into the MLP. An upper
  bound, but an UNFAIR (weak) one: the MLP must learn spatial structure from scratch with NO conv inductive
  bias (unlike the codeword arm, whose encoder is convolutional). So bottleneck-vs-channel conflates
  "compression loss" with "loss of the conv prior."
- **`channel_conv`** (the FAIR upper bound): `loc_in = self.loc_conv(x).reshape(B, -1)`. `loc_conv` is
  ```
  Conv2d(2,2,k=7,pad=3) -> BatchNorm2d(2) -> LeakyReLU(0.3)   (x2 blocks)
  ```
  which **mirrors CsinetPlus.Encoder.conv_block1/2** (same kernel-7 conv, LeakyReLU-0.3) but **SKIPS the fc
  bottleneck + quantization**. Kernel 7 / pad 3 / stride 1 keeps the spatial size (2x64x64 -> 2x64x64 ->
  flatten 8192), so the loc head gets the SAME conv inductive bias as the codeword arm, differing ONLY in
  information (full channel, no lossy compression). That isolates the cost of COMPRESSION ALONE. **Finding:**
  the 1024-b codeword MATCHES this upper bound -> the price of positioning-from-the-codeword is ~0 -> "free
  ISAC" rests on a valid, fair upper bound. Spec-faithful per TR 38.843 sec 6.4.1 (model input = CIR) +
  sec 6.4.2.4 (hold the model, vary the input). Used by `exp/exp_loc_dedicated.py`.
- **`decoder`**: `loc_in = self._feat.reshape(B, -1)` — an intermediate decoder feature captured by a forward
  hook (`_grab_feat` on `decoder.conv_block1`). csinet-only (`__init__` guards this); superseded by
  `bottleneck`.

### Convolution primer (from zero): what `channel_conv` actually does
For a reader new to convolutional networks, here is every term in the `channel_conv` description built up
from the beginning.

- **The channel as an image.** The network input $x$ has shape $(2, 64, 64)$ per UE. Read it as an *image*:
  a $64\times 64$ grid of $4096$ "pixels" (the axes are delay and angle), with **2 values per pixel** — the
  real and imaginary parts of the complex channel. In image terminology those 2 values are the *channels* of
  the image (as an RGB photo has 3). Note the word collision: "channel" the propagation channel vs. "channel"
  the image depth; here the $2$ is the image depth. The **"full uncompressed channel"** is exactly this raw
  $2\times 64\times 64$ image, BEFORE the encoder — no `encoded_dim` codeword, no `code_bits` quantization.
- **Convolution.** A *convolution* slides a small window of learned weights (the *kernel*, e.g. $7\times 7$)
  across the image. At each position it multiplies the kernel weights by the image values underneath and sums
  them into one output number; sliding over the whole image yields a new processed image (a *feature map*).
  Two defining properties: **weight sharing** (the same kernel is used at every position, so it detects the
  same local pattern everywhere) and **locality** (each output depends only on a small neighborhood). A
  *convolutional layer* (`Conv2d`) is one such operation with learnable kernels.
- **Conv stack / conv front-end.** A *conv stack* is simply several convolutional layers applied in sequence.
  The **encoder's conv stack** is the fact that the CsiNet+ encoder *begins* with convolutional layers
  (`conv_block1`, `conv_block2`) before compressing to the codeword. A *front-end* is the input-facing part of
  a network. So a **conv front-end** = convolutional layers placed at the input. `channel_conv`'s `loc_conv`
  builds a copy of the same *kind* of layers as the encoder's stack, runs the raw image through them, then
  STOPS and hands the result to the loc head (instead of continuing on to compress).
- **Convolutional inductive bias.** An *inductive bias* is an assumption baked into an architecture before it
  sees any data, biasing which patterns it learns easily. Convolutions carry two: **locality** (patterns are
  local) and **translation equivariance** (the same pattern is recognized wherever it appears, because one
  kernel is reused everywhere). These match image data well, so a convolutional network learns image patterns
  from less data than a plain **MLP** (multi-layer perceptron — fully-connected layers, every input wired to
  every neuron), which has NO such assumption and must learn all spatial structure from scratch.
- **Why this makes the upper bound fair.** `channel` feeds the raw image to a *plain MLP* (no conv bias): if
  it loses, you cannot separate "less useful processing" from "MLPs are bad at images." `channel_conv` gives
  the loc head the *same* conv inductive bias as the codeword arm, so the ONLY remaining difference from the
  codeword arm is *information* (full channel vs. lossily-compressed codeword). Comparing `bottleneck` against
  `channel_conv` therefore isolates the cost of COMPRESSION ALONE (TR 38.843 sec 6.4.2.4: hold the model, vary
  the input).

**Why these exist:** they turn "does compression hurt positioning?" into a clean measurement — compare
`bottleneck` (compressed) against `channel_conv` (same architecture, full information). The near-match is
the evidence behind the "positioning is free from the CSI codeword" claim.

---

## Topic 20 — Backbones: selection + the in-file Transformer (CsiNet+/Swin are external)

### Backbone selection (`__init__`)
`backbone` picks the encoder/decoder pair; all three share the IDENTICAL Head B + training code, so they're
directly comparable:
- **`csinet`** -> `CsiEncoder`/`CsiDecoder` from `CsinetPlus.py` — the CNN baseline and the **LOCKED working
  backbone** (external file, covered when we do Tier-2).
- **`swin`** -> `SwinEncoder`/`SwinDecoder` from `swin_ae.py` — **ABANDONED** (failed to train: too slow /
  didn't converge, per [[swin-backbone]]).
- **`transformer`** -> the in-file `TransformerEncoder`/`Decoder` — also **ABANDONED**.

DRIFT NOTE: the module docstring calls the transformer "the SOTA backbone" and a "stronger function
approximator" — that's the ORIGINAL aspiration; in practice Swin/Transformer failed and CsiNet+ is locked.
Read the docstring as historical intent, not a result.

### `TransformerEncoder` (in-file; abandoned but instructive)
Treats the CSI image as a SEQUENCE OF ANGLE BINS: each of the `Nc=64` angle bins is one token carrying its
`Nt=64` delay profile.
- `lift = Conv2d(2, n_out_channels, k=1)` — a 1x1 conv lifts the 2 real/imag channels to `n_out_channels`
  per (angle,delay) cell.
- `permute/reshape -> (B, Nc, d_model)` with $d_{\text{model}} = N_t \cdot \texttt{n\_out\_channels}$: each angle bin becomes a token
  whose feature vector is its whole delay x channel profile.
- `pos_emb` (learnable, `(1, Nc, d_model)`): added to the tokens. WHY it's essential here — self-attention is
  permutation-invariant, but WHICH angle bin holds energy IS the direction/position cue; without positional
  embedding the model couldn't tell angle bins apart. `norm_first=True` (pre-LN) + a final `LayerNorm` tame
  residual-stream growth. Attention runs ACROSS the angle bins (spatial mixing).
- `fc: Linear(d_model*Nc, encoded_dim)` -> the codeword. `code_act` = `Sigmoid` only if
  `code_activation="sigmoid"`, else `Identity` (a sigmoid bottleneck saturates -> z collapses to a constant;
  keep linear unless quantization needs a bounded code).

### `TransformerDecoder`
Mirror image: `fc(z) -> (B, Nc, d_model)`, add `pos_emb`, transformer, reshape to
`(B, n_out_channels, Nc, Nt)`, `proj = Conv2d(n_out_channels, 2, k=1)` -> `(B, 2, Nc, Nt)`. Then the crucial
last step: **unit-Frobenius normalization** $\text{out} / \lVert\text{out}\rVert_F$ per sample. WHY: the targets are
per-sample-normalized (Topic 10), so the decoder must output unit-norm CSI for NMSE to be comparable — the
CsiNet+ decoder does the same. (All decoders share this contract.)

---

## Topic 21 — Research branch: `external_prior` (+ `prior_fuse`); the removed `self_aided` sibling

`external_prior` injects a coarse position PRIOR `[x, y, conf]` (`_prior_dim = 3`) into BOTH the decoder and the
loc head, via a zero-init residual so an untrained model == the plain baseline. `__init__` guard: it requires
`loc_source="bottleneck"`.

> **Historical note — `self_aided` removed.** An earlier sibling branch, `self_aided`, ran a 2-round closed
> loop: round 1 produced a position estimate with no prior, then its confidence-gated output was fed back as a
> *self-derived* prior into a refined round 2 (a GPS-free analogue of FLnet's external-prior fusion; roadmap
> #1). It shared all of `external_prior`'s machinery (`prior_fuse`, `_prior_dim=3`, the loc-head prior hook).
> **Result: NEGATIVE** — a prior re-derived from the codeword is redundant with the codeword it came from
> (≈+0.0% loc). Because the outcome was predictable a priori (information-theoretically, the round-1 estimate
> carries nothing the codeword lacks) and it added conceptual surface for no gain, the branch was **removed from
> the code** to limit project scope; only `external_prior` (the independent-side-info version) remains. The
> negative result is retained in the thesis narrative as the motivation for why `external_prior` must use
> GENUINELY external information. Cross-ref [[self-aided-probabilistic-pareto]].

### `prior_fuse` (decoder-side fusion)
`Sequential(Linear(encoded_dim+3, encoded_dim), ReLU, Linear(encoded_dim, encoded_dim))` with the LAST layer
**zero-initialized** -> at init `z_dec = z + prior_fuse([z,prior]) == z`, so training starts baseline-
equivalent and the prior's refinement is learned from there.

**What `prior_fuse` actually outputs (and why it's added, not used directly).** The little net does NOT produce a
finished refined codeword — it produces only a **correction (delta)**, and the line `z_dec = z + delta` is what
gives that output its meaning. Nothing *inside* the net forces its output to be a delta: it just emits some
256-vector. The surrounding `z_dec = z + delta` *assigns* that vector the role of "correction", and the loss +
backprop are what *shape* it into a useful one — if leaving `z` untouched were best, training would simply keep
the output near 0 (which the zero-init makes its starting point). Two design points make this work, both visible
in the diagram below:
- **The residual `+ z`.** Because the last `Linear` is zero-initialized, `delta = 0` at the start, so
  `z_dec = z` — an untrained model is byte-identical to the plain baseline. Training then grows a small,
  mostly-zero correction. Writing it as `z + delta` (a skip connection) also means `prior_fuse` never has to
  *reproduce* `z` — `z` flows through the skip unchanged and the net only learns the difference. (This is the
  ResNet identity trick: when the wanted output is close to the input, learning the residual is easier.)
- **The `ReLU` between the two `Linear`s.** Two `Linear` layers with nothing between them collapse into one
  (`B(Ax+a)+b` is again affine), so a nonlinearity is required for the fuse to be more than a single linear map.
  The final layer stays linear (no activation) so the delta can be **signed** (push a codeword element up *or*
  down). See Topic 18's ReLU figure for what that nonlinearity does geometrically.

The figure traces one training step through this residual — the forward values, and how the loss gradient flows
BACK through the `+` node into `prior_fuse`'s weights:

![Training the external-prior residual fuse: forward, z and prior enter prior_fuse (Linear 259 to 256, ReLU, Linear 256 to 256) to make delta, the plus node forms z_dec = z + delta, the decoder makes CSI_hat, and L_rec = NMSE is computed downstream; backward, the gradient of L_rec flows back through the decoder to z_dec, the plus node copies it unchanged to both z (skip) and delta, and from delta the chain rule carries it back through prior_fuse updating its weights; a zero-init callout notes delta is 0 in the forward pass but its gradient is nonzero so prior_fuse learns from step one](figures/prior_fuse_backprop.svg)

*Reading the figure.* Grey solid = FORWARD values, blue dashed = BACKWARD gradients.
- **Forward:** `z` and `prior` feed `prior_fuse` → `delta`; the `+` node forms `z_dec = z + delta`; the decoder
  reconstructs `CSI_hat`; `L_rec = NMSE` is computed downstream from it. The `z` skip line carries the codeword
  straight to the `+`.
- **Backward — the key event at the `+` node:** a sum `z_dec = z + delta` has derivative 1 with respect to
  *both* inputs, so in the backward pass the `+` simply **copies** the incoming gradient `∂L/∂z_dec` unchanged to
  `z` (skip) *and* to `delta`. From `delta`, the chain rule carries it back through `Linear2 → ReLU → Linear1`,
  depositing `∂L/∂w` on every `prior_fuse` weight, which then update by `w ← w − η ∂L/∂w`.
- **Zero-init subtlety (right callout):** the last `Linear` starts at 0, so `delta = 0` in the *forward* pass
  (hence `z_dec = z`), but its *gradient* `∂L/∂W₂` is NOT zero — so `prior_fuse` begins learning immediately and
  grows the correction away from zero. (Output 0 ≠ gradient 0.)

### `_forward_external_prior` — single pass with a GENUINE prior (POSITIVE)
Same machinery, but the prior is INDEPENDENT side-info (e.g. noisy GPS `[x,y,conf]` supplied by the caller /
training loop), not re-derived from the codeword. `z_dec = z + prior_fuse([z, prior])`; `csi = decoder(z_dec)`.
Loc: `loc_prob` -> `(xy, logvar)`; else `out = loc_head(z, mag, prior)`; if **`prior_residual`** ->
`xy = (prior[:, :2] + out).clamp(0,1)` (position = prior + learned delta, so an accurate prior DOMINATES and
CSI only supplies the correction — with the final layer zero-init'd, an untrained model passes the prior
through). **Result: POSITIVE for loc** — independent side-info helps at every sigma; it's the INDEPENDENCE
that matters (contrast with the self-aided null). Recon stays ~flat at our high feedback rate.

**Line-by-line mechanics (what's specific to this method).** Beyond the flow above:
- The **leading underscore** in `_forward_external_prior` is the Python convention for a *private helper* — not
  called from outside; `forward` dispatches to it (`if self.external_prior: return self._forward_external_prior(...)`).
- It **receives `z` as an argument** (already computed by `forward`), so the encoder is NOT run twice.
- A **guard** `if prior is None: raise ValueError(...)` fails loudly — this mode requires the external prior.
- The loc head reads the **original `z`** (not `z_dec`) plus the prior: `loc_head(z, mag, prior=prior)`. Only the
  *decoder* consumes the prior-fused `z_dec`.
- `prior[:, :2]` = the first two columns (the prior's `x, y`; the confidence column is dropped); `.clamp(0, 1)`
  keeps the corrected position inside the normalized `[0,1]` coordinate box. (The `prior[:, :2]` column-slice and
  the `cat` idiom are decoded in Topic 16.)

**The loc head is a SEPARATE network from `prior_fuse` — and it sees the prior as flat input.** A common point of
confusion: the decoder-side `prior_fuse` and the localization-side `loc_head` both receive the prior, but they are
two different modules with their own weights and their own outputs. Do not think of them as one shared "small net."

| | `prior_fuse` (decoder side) | `loc_head` (localization side) |
|---|---|---|
| Module | small 2-layer MLP | the `LocHead` MLP (Topic 18) |
| Shape | `Linear(d+3, d) → ReLU → Linear(d, d)` | `Linear(d+1+3, 256) → BN → ReLU → Drop → Linear(256,128) → … → Linear(128,2)` |
| Output | a **`d`-long codeword delta**, added to `z` → `z_dec` | a **2-long** position (or a 2-long position-delta) |
| Job | refine the codeword so the decoder reconstructs CSI | produce the UE position |

- **How the prior enters the loc head — as concatenated input columns.** `loc_head(z, mag, prior=prior)` runs, inside
  `LocHead.forward`, `z = cat([z, mag])` then `z = cat([z, prior])`, giving one vector of length `d + 1 + 3` (with
  `d = 256`, that is `260`). So the prior is appended as 3 extra input columns, exactly like `mag` is appended as 1.
- **Yes — the first `Linear` treats that concatenation as if it were NOT a concatenation.** Once concatenated, the
  layer sees one flat 260-vector; it has no structural knowledge of which columns came from `z`, from `mag`, or from
  the prior. Every output neuron computes a weighted sum over ALL 260 inputs: `a_j = ReLU( Σ_i W[j,i]·input_i + b_j )`.
  The concat seams are invisible to the math. What makes the concatenation *mean* something is only that the weights on
  the prior columns are LEARNED — training can lean on them, or ignore them, whichever lowers the loss. (Structurally
  blind to the concat, functionally able to use each segment. The same is true of `prior_fuse`'s flat `[z, prior]`.)
- **Two DIFFERENT injections of the prior into the loc path — do not conflate them:**
  - *As input features (the concat):* active whenever `external_prior` is on. The prior is 3 of ~260 inputs, so it can
    be **diluted** among many features — this is the ~7 m floor a perfect prior hits when used only this way.
  - *As an output anchor (the residual add):* active ONLY with `prior_residual`. Here the head's raw signed output `out`
    is added at the very end: `xy = (prior[:, :2] + out).clamp(0,1)`. This is a **second, undiluted** use of the prior,
    letting an accurate guess DOMINATE while the CSI supplies only a correction. So "the head outputs a delta that is
    added to the prior" describes the `prior_residual` case specifically; with plain `external_prior` (no residual) the
    head outputs the position directly (`xy = out`, `out_act=sigmoid`) and the prior is used only as an input feature.

### For-dummies: `external_prior` (#4) and `prior_residual` (#5), step by step

**`external_prior` — fusing an independent coarse position.** An external device (e.g. GPS) gives a rough
position guess, modeled as a 3-vector $\text{prior}=[x_g,y_g,c]$ with
$(x_g,y_g)=(x_{\text{true}},y_{\text{true}})+\text{noise}$, $\text{noise}\sim\mathcal N(0,\sigma_{\text{gps}}^2)$
per coordinate ($\sigma_{\text{gps}}=\texttt{gps\_sigma\_m}$ meters, converted to normalized $[0,1]$ coords by
dividing by the scene span), and $c=1$ = "a prior is present." It is injected at TWO points:
- **Into the decoder, as a zero-initialized residual:** $z_{\text{dec}} = z + \text{prior\_fuse}([z,\text{prior}])$,
  where `prior_fuse` is $\text{Linear}(d{+}3\to d)\to\text{ReLU}\to\text{Linear}(d\to d)$ with the LAST layer's
  weights and bias set to zero. So at the start `prior_fuse` outputs the zero vector and $z_{\text{dec}}=z$
  exactly — the augmented model is *identical* to the plain baseline, and training learns a nonzero correction
  from that safe start. (This "residual + zero-init" is the ResNet identity trick: a new module that begins as a
  no-op can only help, never hurt, the working baseline.)
- **Into the loc head:** the prior is concatenated onto the head input, so the head can read the guess directly.

*Why it works, and why self-aided did not — one line of information theory.* The value of a prior is how much
NEW information it carries about position beyond the codeword, i.e. $I(\text{prior};\text{position}\mid z)$. A
prior re-derived from the codeword (removed self-aided) has $I\approx 0$ → no gain; an INDEPENDENT external
prior (GPS) has $I>0$ → real gain. Origin: FLnet (Guo et al., IEEE TWC 2024). **POSITIVE at every**
$\sigma_{\text{gps}}$.

**`prior_residual` — letting an accurate prior dominate.** *Problem:* in plain `external_prior` the loc head
sees the prior as only 3 of $\sim 259$ input features; the MLP mixes everything and cannot perfectly reproduce
those 3 numbers at its output, so even a PERFECT prior is diluted and the error floors around $\sim 7$ m. *Fix:*
parameterize the output as prior + correction,
$$xy = \text{clamp}\big(\text{prior}[:, {:}2] + \text{head\_output},\ 0,\ 1\big),$$
with the head's FINAL layer zero-initialized so $\text{head\_output}=0$ at the start → $xy=\text{prior}$ exactly
(an untrained model is a pure pass-through of the prior). Training then learns only the *delta* (correction). In
this mode the output activation is `none` (no sigmoid), because prior + delta must be able to reach any
coordinate; the final `clamp` enforces the $[0,1]$ bounds. Now an accurate prior dominates BY CONSTRUCTION — the
prior is added straight to the output instead of being routed through the MLP and hoping it survives — which
removes the $\sim 7$ m dilution floor. Active only with `external_prior`, point head only. Cross-ref
[[self-aided-probabilistic-pareto]].

---

## Topic 22 — Utilities: `count_macs` (38.843 FLOPs), `count_params`, alias, `__main__`

- **`count_params`** — trainable parameter count (`sum p.numel() for requires_grad`).
- **`count_macs(module, *inputs)`** — multiply-accumulate count for ONE forward pass, via forward hooks on
  the only op types in CsiNet+: `Conv2d` ($\text{MACs} = |\text{out}| \cdot (C_{\text{in}}/\text{groups} \cdot k_H \cdot k_W)$) and `Linear`
  ($\text{MACs} = |\text{out}| \cdot \texttt{in\_features}$). Runs `module.eval()` under `no_grad`, sums via the hooks, restores the
  training flag, removes hooks. **Real-value FLOPs $\approx 2\cdot\text{MACs}$** (a multiply + an add each) = the TR 38.843
  sec 6.1 "number of real-value operations" complexity KPI, computed ANALYTICALLY (platform-independent;
  BatchNorm/activation costs negligible by the standard convention). This is the complexity axis reported
  alongside SGCS/NMSE in the 38.843 KPI stack.
- **`MultiTaskCsiNet`** — backward-compat alias that fixes `backbone="csinet"` (older call sites).
- **`__main__`** — smoke test: builds csinet + transformer, runs a dummy `(8,2,64,64)` + `mag`, prints
  `z/csi/xy` shapes and param counts (encoder/decoder split). Sanity that both backbones wire up.

=====================================================================================================
# FILE — `multignb_ae.py` (`MultiAnchorAE`: cooperative multi-gNB localization)
=====================================================================================================

## Topic 23 — `MultiAnchorAE`: shared encoder + masked-concat fusion (the first positive loc lever)

The MODEL side of the multi-gNB stack (the FEED side — `build_multignb_feeds` / `MultiAnchorDataFeed` /
reach mask / `keep_population` — is Topic 8). Reuses the single-gNB `CsiEncoder`/`CsiDecoder`/`LocHead`
VERBATIM; the single-gNB `MultiTaskAE` is untouched. Fixed design: **shared encoder + masked-concat fusion +
joint recon**. Driven by `exp/exp_multignb.py` (not `multitask_train.py`).

![MultiAnchorAE.forward data flow: the G per-UE anchor CSI images (channels, B,G,2,Nc,Nt) are folded onto the batch axis by a reshape, run through ONE shared encoder (narrowing block, "shared x G") into G codewords z (B,G,enc), then gated by an elementwise multiply with the reach mask (B,G) so the unreached third anchor's codeword goes hollow/zeroed. The gated codewords fork two ways: up through ONE shared decoder (widening block) that reconstructs each anchor's CSI (csi, B,G,2,Nc,Nt, the joint-ISAC recon deliverable); and down into a concatenate that glues the flattened codewords with the mask bits and the mask-gated magnitudes (mag times mask) into one loc_feat vector (B, G·enc + G + G), which the localization head maps to a position xy (B,2) plus an uncertainty sigma. A legend decodes the glyphs: reshape/fold, elementwise gate, concatenate, shared neural block, and the dashed "unreached → zeroed" box.](figures/multignb_forward.svg)

### The architecture (`__init__`)
- **ONE shared `CsiEncoder`** processes EVERY anchor's CSI (same weights) and **ONE shared `CsiDecoder`**
  reconstructs each anchor (joint ISAC — the multi-gNB arm keeps the CSI-feedback deliverable).
- **`loc_source`**: `codeword` (fuse the `encoded_dim` codewords) or `channel_conv` (fuse full-CIR through a
  shared conv front-end = the multi-gNB upper bound, mirroring single-gNB `channel_conv`, Topic 19).
  `per_anchor = encoded_dim` or `2*Nc*Nt`.
- **Loc-head input** = masked concatenation $[z_0 \dots z_{G-1} \mid \text{mask bits }(G) \mid (\text{mag}\cdot\text{mask})\text{ bits }(G)]$, so
  $\text{in\_dim} = G\cdot\text{per\_anchor} + G + (G \text{ if use\_magnitude})$. Note the `LocHead`'s OWN magnitude path is turned OFF
  (`use_magnitude=False`) because the per-anchor mags are folded directly into this concat. `sigma_detached`
  defaults True (the KEEPER carries over).

### The forward (fusion mechanics)
```python
x = channels.reshape(B*G, 2, Nc, Nt)            # flatten anchors into the batch
z = self.encoder(x).reshape(B, G, encoded_dim)  # SHARED encoder over all anchors (one weight set)
z = z * mask.unsqueeze(-1)                       # ZERO codewords of unreached anchors
feats = [z.reshape(B, G*encoded_dim), mask.float()]   # codewords + reach BITS
if use_magnitude: feats.append(mag * mask)      # per-anchor mag, 0 where unreached
loc_feat = torch.cat(feats, 1)                  # -> LocHead -> xy (+ logvar)
csi = self.decoder(z.reshape(B*G, encoded_dim)).reshape(B, G, 2, Nc, Nt)   # per-anchor recon
```

### For-dummies: `forward(channels, mag, mask)` line by line

Signature: `forward(self, channels, mag=None, mask=None) -> dict`. Inputs: `channels` `(B, G, 2, Nc, Nt)` (each
UE has `G` anchor images), `mag` `(B, G)` (per-anchor log-magnitude / path-loss cue), `mask` `(B, G)` bool (which
anchors this UE actually reaches). The idioms `reshape`, `cat(…, dim=1)`, the dict return, and the `loc_prob`
mean+log-variance branch are the same as the single-gNB forward — see Topic 16. What is NEW here is how ONE shared
encoder is run over many anchors, and how the anchors are fused.

- **`B, G = channels.shape[0], channels.shape[1]`** — read the batch size `B` and the anchor count `G` off the
  input shape.
- **`if mask is None: mask = channels.new_ones(B, G, dtype=torch.bool)`** — if no reach mask is passed, assume
  every UE reaches every anchor (all `True`). `new_ones` makes the tensor on the same device as `channels`.
- **`m = mask.float()`** — turn the boolean mask into `0.0`/`1.0` numbers so it can MULTIPLY tensors (a bool
  can't). Shape stays `(B, G)`.
- **`x = channels.reshape(B*G, *channels.shape[2:])`** — THE KEY TRICK. Fold the anchor axis into the batch axis:
  `(B, G, 2, Nc, Nt) -> (B*G, 2, Nc, Nt)`. Now every anchor's image is just another item in one big batch, so a
  SINGLE shared encoder processes all of them in one call — that is exactly what "one weight set for all anchors"
  means in code.
- **`z = self.encoder(x).reshape(B, G, self.encoded_dim)`** — run that shared encoder → `(B*G, encoded_dim)`, then
  un-fold back to `(B, G, encoded_dim)`: each UE now has `G` codewords, one per anchor.
- **`z = z * m.unsqueeze(-1)`** — erase the codewords of unreached anchors. `m` is `(B, G)`; `unsqueeze(-1)` makes
  it `(B, G, 1)` so it BROADCASTS across the `encoded_dim` axis — multiplying each length-`encoded_dim` codeword by
  1 (keep) or 0 (wipe). (Broadcasting = a size-1 axis is auto-repeated to match, so one mask bit scales a whole
  codeword.)
- **`loc_source` branch** — builds the list `feats` that will be fused:
  - `channel_conv` (the full-CIR upper bound): `cf = self.loc_conv(x).reshape(B, G, -1)` runs the conv front-end on
    the RAW images (no `fc` bottleneck), `cf = cf * m.unsqueeze(-1)` zeros unreached anchors, then
    `feats = [cf.reshape(B, -1), m]` = per-UE flattened CIR features + the reach bits.
  - `codeword` (default): `feats = [z.reshape(B, G*encoded_dim), m]` = the `G` codewords glued into one long vector
    per UE, plus the `G` reach BITS `m` as explicit inputs (so the head can tell "this slot is 0 because unreached"
    from "this slot is a genuinely near-zero channel").
- **`if self.use_magnitude: feats.append(mag * m)`** — append the per-anchor magnitudes, zeroed where unreached.
  (`LocHead`'s own magnitude path is OFF here; the mags are folded straight into this concat instead.)
- **`loc_feat = torch.cat(feats, dim=1)`** — concatenate the list along the feature axis into ONE flat vector per
  UE: `[codewords | mask bits | mags]`. This single vector IS the "masked-concat fusion."
- **`out = {"z": z}`** — start the result dict with the (masked) codewords.
- **`if self.do_recon:`** — reconstruct: `self.decoder(z.reshape(B*G, encoded_dim))` uses the SAME flatten-into-
  batch trick to run the shared decoder over all anchors, then `.reshape(B, G, 2, Nc, Nt)` gives per-anchor recon.
- **loc head:** `self.loc_head(loc_feat)` → `xy` (and `xy_logvar` when `loc_prob`). Note it is called with only
  `loc_feat` (no separate `mag`/`prior` args) because everything was already folded into that one vector.
- **`out["loc_emb"] = self.loc_head._emb`** — stash the loc head's penultimate embedding (`_emb`, set inside
  `LocHead`) for downstream charting/diagnostics.
- **`return out`** — the dict `{z, csi, xy[, xy_logvar, loc_emb]}`.

The two `reshape(B*G, …)` calls (encoder in, decoder in) plus their `reshape(B, G, …)` undo are the whole reason a
single backbone can serve `G = 1, 2, 3` anchors unchanged — only `loc_feat`'s width grows with `G`, which is why
the 1-vs-2-vs-3 sweep is architecture-controlled.

### Why these choices
- **Shared encoder** (all anchors, one weight set): (a) the model generalizes across anchors; (b) the
  BACKBONE is identical for G=1/2/3, so a 1-vs-2-vs-3-anchor sweep is ARCHITECTURE-CONTROLLED — only the
  loc-head input width grows, not the encoder. `n_gnb_use=1` reproduces the single-gNB control on this exact
  code path.
- **Masked concatenation** (not sum/average): concat PRESERVES per-anchor identity (which gNB saw what), so
  the loc head can TRIANGULATE across bearings. Summing would destroy the anchor-specific geometry. Zeroing
  unreached anchors + passing the explicit MASK BITS tells the head "this slot is empty because unreached"
  (vs a genuinely near-zero channel) — the clean way to fuse PARTIAL coverage (a UE seen by only 1 of 2
  gNBs). This pairs with the reach mask + NaN-safe zeroing from Topic 8.
- **Joint recon** via the shared decoder keeps the multi-gNB arm a full ISAC model (CSI feedback for every
  anchor + one fused position), not a positioning-only side model.

### The result (why this file matters)
Multi-gNB is the **FIRST clean positive localization lever**: p90 error **40.6 -> 25.0 -> 18.8 m** for
1 -> 2 -> 3 gNB (100k), tail-concentrated (helps the deep-NLOS/indoor UEs a single anchor can't
disambiguate), diminishing returns, and it SURVIVES at scale (unlike channel charting, which vanished at
100k). CONTINGENT on single-anchor AMBIGUITY: on high-LOS DeepMIMO scenes a single anchor is already
unambiguous, so multi-gNB is NULL there — the gain comes from disambiguating pathological deep-NLOS, not
from anchor count per se. Cross-ref [[thesis-roadmap]], [[deepmimo-cross-simulator]],
[[identifiability-diagnostic]]. `__main__` smoke-tests G in {1,2} x {codeword, channel_conv}.

=====================================================================================================
# FILE — `multitask_train.py` (training loop, losses, config)
=====================================================================================================

## Topic 24 — `train_multitask` overview: the execution flow

This is the biggest file and, importantly, **where the config lives** — there is NO top-level
`model_config.py`; every hyperparameter is a `train_multitask(...)` argument, exposed via the `__main__`
argparse and PERSISTED into each checkpoint as `ck["cfg"]` (so a saved model records exactly how it was
trained). Drill-down topics (24-27) cover the losses, weighting, SNR/denoising, and curriculum in detail;
this is the map.

### The four thesis mechanisms (from the module docstring)
1. **Denoising AE**: AWGN is added to the unit-Frobenius CSI BEFORE the encoder; the CLEAN CSI is the recon
   target. So Head A learns to recover denoised CSI from a noisy feedback observation, and SNR is a
   train/eval parameter (no noise baked into the stored dataset).
2. **NMSE recon loss** (not raw MSE) so $L_{\text{rec}}$ is $O(1)$ and comparable to $L_{\text{loc}}$ (else loc silently
   dominates).
3. **Homoscedastic uncertainty weighting** (Kendall) to balance the two tasks with learned per-task weights
   (fixed-lambda kept as an interpretable baseline).
4. **Curriculum**: reconstruction-only warm-up for `warmup_epochs` so the bottleneck is meaningful before
   Head B switches on.

### Execution flow (top to bottom)
1. **Validate + derive** (asserts on `task`/`snr_model`/`training_schedule`/`loc_loss`/`csi_repr`/
   `recon_loss`): derive `loc_prob = loc_loss in {nll,nll_decoupled}`, `loc_sigma_detached = loc_loss ==
   nll_decoupled`, `do_rec`/`do_loc`, `staged`. Self-aided forces `nll_decoupled`; beam/sgcs losses read
   the UPA grid from meta.
2. **Feeds** — `build_multitask_feeds(...)` -> tr/va/te (Topics 8-14), then DataLoaders (`shuffle=True,
   drop_last=True` on train; the shuffle matters for the beam loss's random co-scheduling).
3. **Link-budget SNR calibration** (`snr_model="linkbudget"`) -> a `snr_cal` dict (offset from a physical
   `tx_power_dbm` or a median-anchor). Topic 27.
4. **Model** — `MultiTaskAE(encoded_dim, Nc, Nt, ...)` with every configuration parameter wired through.
5. **Optimizer** — `AdamW` (+ `CosineAnnealingLR`); if joint + uncertainty weighting, the
   `UncertaintyWeighting` module's 2 log-vars are ADDED to the optimized params. Staged schedule instead
   rebuilds the optimizer per phase (`_phase_setup` freezes encoder/decoder as needed).
6. **Epoch loop**: pick `loc_on` (curriculum: joint warm-up gates Head B until `epoch >= warmup_epochs`;
   staged gates by phase). For each batch -> the training step (below). Then `scheduler.step()`, `evaluate`
   on val, track BEST by the task's primary metric (`loc_mae_m` if localizing else `nmse_db`), save the
   checkpoint (state_dict + `cfg`) on improvement, print a progress bar + write `*.progress.json`.
7. **Final test eval** + return `{net, history, best, test, feeds, snr_cal}`.

### The training STEP (the inner loop — the heart)
```
ch, xy, mag = batch                       # clean CSI, position target, log-mag cue
x_in = add_awgn(ch, snr)                  # DENOISING: noise the INPUT, target stays clean `ch`
out  = net(x_in, mag[, prior])            # forward (Topic 16)
l_rec  = nmse_per_sample(out.csi, ch).mean()   (or sgcs_loss)      # Head A
l_loc  = F.mse_loss(out.xy, xy)                (or gaussian_nll)   # Head B
[l_sigma, l_con, l_beam = optional auxiliary terms]
loss = combine(l_rec, l_loc, ...)   per task / weighting / curriculum   # Topic 26
loss.backward(); optimizer.step()
```
Key: the reconstruction TARGET is the clean `ch` even though the encoder sees the noisy `x_in` — that's the
denoising-AE setup. The loss ASSEMBLY (which terms, how weighted, warm-up gating) is the subtle part, its
own topic.

### Config persistence (the drift-note payoff)
On each best-epoch save, the full `cfg` dict (encoded_dim, Nc/Nt, angular_dft, use_magnitude, loc_source,
backbone, code_bits, loc_prob/loc_loss, split_mode, csi_repr, recon_loss, ...) is written into the
checkpoint. To recover how ANY checkpoint was trained: load it and read `ck["cfg"]` — that's the
authoritative config, not any external file.

### Drill-down map (pick an order)
- **Topic 25** — the loss functions (`nmse_per_sample`, `gaussian_nll`, the precoding-aware
  `mu_mimo_rate_loss`/`_rzf_sumrate_torch`/`_antenna_freq_torch`, `sgcs_loss`, `charting`/`triplet`).
- **Topic 26** — `UncertaintyWeighting` + the loss-assembly/curriculum logic in the loop.
- **Topic 27** — denoising + SNR models (`add_awgn`, `linkbudget_snr_db`, `_snr_from_batch`) + external prior.
- **Topic 28** — the staged (FLnet) 3-phase schedule (`_phase_setup` freezing) + `evaluate` (the CDF metrics).

### Reader Q&A: hyperparameters, weight initialization, and the SNR model

**(a) Are `lr`, `batch_size`, `weight_decay` optimized during training?**
No — these are FIXED at the values in the signature (`lr=1e-3`, `batch_size=32`, `weight_decay=1e-4`) and stay
constant for the whole run. Keep the two ideas separate:
- The **network weights ARE optimized** — that is exactly what `optimizer.step()` does, thousands of times.
- The **hyperparameters are NOT** — they are the *settings of the optimizer itself*, chosen by hand before
  training starts. The optimizer cannot tune its own learning rate the way it tunes the weights; the learning
  rate is *what it uses* to tune the weights.

Where the chosen values come from: (i) **standard good defaults** — AdamW with $\text{lr}=10^{-3}$,
$\text{batch}=32$, $\text{weight\_decay}=10^{-4}$ are well-tested starting points; and (ii) **manual sweeps in
`src/exp/`** (e.g. `exp_eta_sweep`, `exp_regularization`) that run `train_multitask` repeatedly with different
values, compare the *validation* metric, and keep the winner. That is hyperparameter search, done OUTSIDE
`train_multitask` by calling it many times. One subtlety: `lr` is not perfectly constant even though a single
number is passed — `CosineAnnealingLR` (the scheduler) smoothly decays the *effective* learning rate from
$10^{-3}$ toward $0$ over the `epochs`. But that decay curve is fixed in advance; it is a pre-planned schedule,
not the optimizer reacting to the data.

**(b) Is random initialization of the weights the best option?**
Yes, for a model trained **from scratch** — but "random" here is principled, not naive:
- **Not all-zeros:** if every weight in a layer were identical, every neuron would compute the same thing and
  receive the same gradient, so the neurons could never differentiate. Random values *break this symmetry*.
- **Scale matters:** too large → activations explode; too small → the signal vanishes layer by layer and
  gradients die. PyTorch uses **Kaiming/He** (for ReLU-type layers) or **Xavier/Glorot** initialization, which
  sets the random spread from each layer's input count so the signal variance stays roughly constant across
  layers. You get this automatically.

Random init is best when starting fresh; **pretrained init is better when a relevant prior model exists**
(transfer learning). That is exactly what the cross-scene few-shot runs do — Munich→Paris re-instantiates from
pretrained weights instead of from random. See [[cross-scene-generalization]].

**(c) The SNR model — why `linkbudget` is the realistic choice (mechanics in Topic 27).**
During training the loop deliberately ADDS noise to the CSI before the encoder (denoising augmentation), so the
model learns to work with imperfect feedback. The "SNR model" is the rule that assigns each UE its SNR:
- **`uniform`** — SNR drawn at random from a range (e.g. $0$–$20$ dB), *independent of the channel*. Physically
  wrong for a fixed geometry: it could hand a deep-indoor UE a higher SNR than a near-LOS UE. Useful only as a
  stress test or ablation.
- **`linkbudget`** — SNR *derived from physics* via the link budget (all in dB):
  $$\text{SNR}_i = P_{\text{tx}} + \text{gain}_i - \text{NoiseFloor}, \qquad \text{gain}_i = 10\log_{10}\lVert H_i\rVert^2 = 20\,\text{log\_mag}_i.$$
  Only $\text{gain}_i$ is per-UE; $P_{\text{tx}}$ and $\text{NoiseFloor}=-174+10\log_{10}(\text{BW})+\text{NF}$
  are common to all UEs. This respects the geometry — a shadowed UE genuinely gets a lower SNR — so it is the
  correct default for an ISAC experiment where **position is the signal**.

**What `gain_i` physically contains (a generalized Friis).** Because $H_i$ is the *ray-traced* channel from
Sionna RT, $\text{gain}_i$ already folds in: **path loss** (not idealized Friis $1/d^2$, but the real
attenuation of this geometry — distance spreading *plus* reflection, diffraction, and penetration losses),
**tx & rx antenna gains** (each element's radiation pattern), and **array gain** (because $\lVert H\rVert^2$
sums all 64 elements, the coherent-combining benefit is baked in). So it is the full Friis picture
(path loss × tx gain × rx gain) *generalized* by ray tracing to include multipath — everything **except the
transmit power itself**, which is deliberately excluded ($H$ is a normalized transfer function that does not
know how many watts you feed it). That clean split is why the equation separates $P_{\text{tx}}$ (level) from
$\text{gain}_i$ (geometry) from $\text{NoiseFloor}$ (level).

**The two ways to set `offset_db`** (both keep the physical *spread* in $\text{gain}_i$ untouched; they only
slide the whole distribution up/down):
- **Physical anchor** (`tx_power_dbm` given): $\text{offset\_db}=P_{\text{tx}}-\text{NoiseFloor}$ fixed by real
  radio numbers. The median UE lands wherever physics puts it.
- **Median anchor** (default, `snr_median_db` given): $\text{offset\_db}=\text{snr\_median\_db}-\text{median}(\text{gain}_i)$,
  which pins the *median* UE to a chosen SNR. Exactly half the UEs sit above and half below `snr_median_db`.

**Shape of the resulting distribution.** `snr_median_db` centers the **median**, not the mean. In dense-urban
ray tracing the channel-gain distribution (in dB) is **left-skewed**: a *long lower tail* (a deeply shadowed
NLOS UE can be 20–30 dB down — almost no floor) and a *short upper tail* (a near-LOS UE is near the physical
ceiling — you cannot do much better). So a sketch like $[\text{median}-15,\ \text{median}+5]$ has the right
asymmetry. One consequence: because of that left skew, the **mean SNR sits below the median**, so
`snr_median_db` centering is NOT the same as "average SNR = snr_median_db." The natural spread also overflows
any tidy 20-dB band, which is why the result is clamped to `snr_clip` (default $[-10,40]$ dB). The
`snr_train=(0,20)` range applies only to the `uniform` model, not to `linkbudget`. Full code walk in Topic 27.

---

## Topic 25 — The loss functions

### Head A (reconstruction): `nmse_per_sample`
```python
err = ((pred - target)**2).sum(dim=(1,2,3))         # per-sample squared error
sig = (target**2).sum(dim=(1,2,3)).clamp_min(1e-4)  # per-sample signal energy (~1, unit-norm targets)
return err / sig                                     # per-sample Frobenius NMSE
```
Normalized MSE per sample: error energy / signal energy. Because targets are unit-Frobenius (Topic 10),
`sig ~ 1`, and the `1e-4` floor just caps degenerate near-zero targets so one bad sample can't blow up the
mean. In training it's `.mean()`-ed; reported as `10*log10(mean)` dB. **Why NMSE not raw MSE:** it's
scale-invariant and O(1), so `L_rec` is comparable to `L_loc` (raw MSE would let localization silently
dominate the joint objective) — mechanism #2 from Topic 24.

### Head B (localization): `gaussian_nll`
$$\text{NLL} = \frac{1}{2}\, \operatorname*{mean}_d\!\left[\, s_d + (y_d - \mu_d)^2\, e^{-s_d} \,\right], \qquad s_d = \text{logvar}_d$$
Diagonal-Gaussian negative log-likelihood for the probabilistic head. The $(y_d - \mu_d)^2\, e^{-s_d}$
term is a variance-weighted squared error (down-weights hard NLOS/indoor UEs the head is unsure about),
and the $+s_d$ term penalizes over-large predicted variance -> together they make `logvar` a CALIBRATED
aleatoric uncertainty. `mean` (not sum) reduction so it stays $O(1)$ and matches `F.mse_loss`'s reduction in
the point-estimate path (so the two loc-loss modes are on the same scale).

### Precoding-aware recon losses (the sec-4c machinery)

These score the RECONSTRUCTION by the deployment metric (MU-MIMO geometry) instead of element-wise error —
the whole point of the "NMSE does not equal sum-rate" story. NMSE asks *"are the numbers close?"*; these ask
*"do the beams still cancel where they must?"*, and the §4c result is that **those are different questions**.

Written assuming no digital-comms and no linear-algebra background beyond "a matrix is a grid of numbers":
§A builds the physics, §B–E walk the four functions line by line on top of it.

---

#### A. The groundwork

**A.0 — The only two operations in all of this code.**

*Inner product*: multiply two equal-length lists entry-by-entry and add them up,

$$ \mathbf{a}^{H}\mathbf{b} \;=\; \sum_{i=1}^{N} a_i^{*}\, b_i . $$

The $^{*}$ is complex conjugation (flip the sign of the imaginary part); $^{H}$ means "conjugate, then lay
the column on its side so it lines up with the other one".

*Matrix product*: for $A\,(m\times n)$ and $B\,(n\times p)$,

$$ [AB]_{ij} \;=\; \sum_k A_{ik}B_{kj} \;=\; \text{(inner product of row $i$ of $A$ with column $j$ of $B$)} . $$

So a matrix product is just **"every row against every column"**. Every `@` below reads as "make a table of
all pairwise inner products".

**A.1 — What a channel is.** The gNB has $N_t=64$ antennas; a UE has one. When the gNB transmits, each
antenna's wave travels, reflects off buildings, and adds up at the UE's antenna. A radio wave needs two
numbers — an amplitude (how strong) and a phase (where it is in its up-down cycle) — and a *complex number*
packs exactly those two. So each antenna's contribution is one complex number $h_i$, and

$$ \mathbf{h} = [h_1,\dots,h_{64}]^{\!\top} \in \mathbb{C}^{64} $$

**is the channel**: it says exactly how each antenna reaches this UE. (There is also a frequency axis — the
channel differs slightly per subcarrier — which is why the code carries an $N_f$ dimension.)

**A.2 — What precoding (beamforming) is.** Before transmitting, the gNB multiplies each antenna by a chosen
weight $\mathbf{w}\in\mathbb{C}^{64}$ — the **precoder**. The UE then receives the weighted sum

$$ y = \sum_{i=1}^{64} w_i^{*} h_i = \mathbf{w}^{H}\mathbf{h}, \qquad \text{received power} = \bigl\lvert \mathbf{w}^{H}\mathbf{h}\bigr\rvert^{2}. $$

By choosing the *phases* in $\mathbf{w}$ you make all 64 waves arrive crest-on-crest at the UE instead of
cancelling — you have aimed a **beam** without moving anything physical.

*A worked example with four antennas.* Shrink to $N_t = 4$ so every number can be written out. Take a UE
whose path reaches all four elements with equal strength but with a constant phase step of $90^{\circ}$
between neighbours — the geometry of §Topic 8's steering vector, where the extra distance to each successive
element delays the wave a little more. Then $h_i = e^{-\mathrm{j}i\pi/2}$ for $i = 0,1,2,3$, i.e.

$$ \mathbf{h} = \bigl[\,1,\; -\mathrm{j},\; -1,\; \mathrm{j}\,\bigr]^{\!\top}, \qquad \lVert\mathbf{h}\rVert^{2} = 4 . $$

**Case 1 — no precoding** (drive all elements identically, $\mathbf{w} = \tfrac{1}{2}[1,1,1,1]^{\!\top}$,
the $\tfrac12$ making it unit-norm):

$$ y = \mathbf{w}^{H}\mathbf{h} = \tfrac{1}{2}\bigl(1 - \mathrm{j} - 1 + \mathrm{j}\bigr) = 0 . $$

The four waves arrive at $0^{\circ}, -90^{\circ}, -180^{\circ}, -270^{\circ}$; element 0 and element 2 are
exactly out of phase and annihilate, and so do elements 1 and 3. **Full transmit power, zero received
power.** This is "cancelling" in the literal sense.

**Case 2 — matched filter**, $\mathbf{w} = \mathbf{h}/\lVert\mathbf{h}\rVert = \tfrac12[1,-\mathrm{j},-1,\mathrm{j}]^{\!\top}$.
The conjugate in $\mathbf{w}^{H}$ pre-rotates each element by exactly the phase the channel will later
subtract, so every term becomes a positive real number, $w_i^{*}h_i = \tfrac12\lvert h_i\rvert^{2} = \tfrac12$:

$$ y = \mathbf{w}^{H}\mathbf{h} = \frac{\lVert\mathbf{h}\rVert^{2}}{\lVert\mathbf{h}\rVert} = \lVert\mathbf{h}\rVert = 2, \qquad \lvert y\rvert^{2} = 4 = N_t . $$

Nothing cancels; all four contributions add crest-on-crest. Note the same total transmit power was used in
both cases ($\lVert\mathbf{w}\rVert = 1$ either way) — only the phases changed, and the received power went
from $0$ to $4$.

**Case 3 — aimed at the wrong angle**, say a beam built for a $45^{\circ}$ phase step instead of $90^{\circ}$
($w_i = \tfrac12 e^{-\mathrm{j}i\pi/4}$). Now the residual phase step $\theta - \phi = 45^{\circ}$ survives and
the terms partly cancel:

$$ y = \tfrac12\sum_{i=0}^{3} e^{-\mathrm{j}i\pi/4} = \tfrac12\cdot\frac{1-e^{-\mathrm{j}\pi}}{1-e^{-\mathrm{j}\pi/4}}, \qquad \lvert y\rvert^{2} \approx 1.71 . $$

That is $1.71/4 \approx 0.43$ of the peak, i.e. **$-3.7$ dB for a $45^{\circ}$ pointing error** — the
quantitative version of "aiming error costs power", and the reason CSI feedback needs to preserve phase
accurately.

Scaling back up to the real array: with $N_t = 64$ the matched filter gives
$\lvert y\rvert^{2} = \lVert\mathbf{h}\rVert^{2} = 64$ against a per-element power of $1$, an **array gain of
$10\log_{10}64 \approx 18$ dB** bought purely by phase alignment. That power is largest when
$\mathbf{w}$ points the same way as $\mathbf{h}$, so the ideal single-user precoder is
$\mathbf{w}=\mathbf{h}/\lVert\mathbf{h}\rVert$ ("matched filter"). **Note what this implies: only the
*direction* of $\mathbf{h}$ matters to precoding, never its overall size.** Hold onto that — it is the entire
motivation for `sgcs_loss` (§E) and for the Option-1b representation (Topic 12).

**A.3 — Why serving many users at once makes reconstruction error expensive.** With one user, a small aiming
error just costs a little power — no drama. The drama is **MU-MIMO**: $K$ users served *simultaneously on the
same frequency* (reusing the same spectrum $K$ times over). Stack the users' channels side by side, **users
as columns**:

$$ H = \bigl[\,\mathbf{h}_1\;\mathbf{h}_2\;\cdots\;\mathbf{h}_K\,\bigr]\in\mathbb{C}^{64\times K}, \qquad
   W = \bigl[\,\mathbf{w}_1\;\cdots\;\mathbf{w}_K\,\bigr]\in\mathbb{C}^{64\times K}. $$

This is exactly the code's `(G, Nt, K)` layout — **rows = antennas, columns = users** (the $G$ is just "many
independent cells in parallel"). To send symbol $s_k$ to user $k$, the gNB physically emits the *single*
summed vector $\mathbf{x} = \sum_k \mathbf{w}_k s_k = W\mathbf{s}$: **all $K$ beams leave the array
superimposed**, because the air adds everything. User $j$ therefore receives

$$ y_j = \mathbf{h}_j^{H}\mathbf{x} + n_j = \underbrace{\mathbf{h}_j^{H}\mathbf{w}_j s_j}_{\text{wanted}} \;+\; \underbrace{\sum_{k\neq j}\mathbf{h}_j^{H}\mathbf{w}_k s_k}_{\textbf{interference}} \;+\; n_j . $$

Collecting all $K$ users' received scalars into one vector $\mathbf{y} = [y_1,\dots,y_K]^{\!\top}$ — each row
of $H^{H}$ being one user (§A.0) — the same statement becomes a single matrix equation:

$$ \boxed{\;\mathbf{y} \;=\; H^{H}W\mathbf{s} + \mathbf{n} \;=\; H_{\text{eff}}\,\mathbf{s} + \mathbf{n},\qquad H_{\text{eff}} \triangleq H^{H}W \in \mathbb{C}^{K\times K}.\;} $$

Everything in that equation is complex: $\mathbf{s},\mathbf{y},\mathbf{n} \in \mathbb{C}^{K}$ and
$H_{\text{eff}} \in \mathbb{C}^{K\times K}$. This is the standard **complex baseband** description of a radio
link. The physical signal on the antenna is of course a real waveform, $\sqrt{2}\,\Re\{y\,e^{\mathrm{j}2\pi
f_c t}\}$ at carrier $f_c$, but tracking that carrier oscillation adds nothing — what carries information is
the slowly varying amplitude and phase riding on it, and one complex number holds exactly that pair (its real
part the in-phase component $I$, its imaginary part the quadrature component $Q$). The same convention is
already in force everywhere upstream: $\mathbf{h}$ is complex (§A.1) because a propagation path scales *and*
delays a wave; $\mathbf{s}$ is complex because a QAM constellation point *is* a point in the $I/Q$ plane;
$\mathbf{n}$ is complex circularly-symmetric Gaussian, independent noise on $I$ and on $Q$. A real-valued
model could not even express a phase rotation, which is the one thing beamforming is built on (§A.2).
Receivers recover $\Re$ and $\Im$ separately by mixing with $\cos$ and $\sin$, so the complex sample is not a
mathematical convenience — it is what the hardware actually measures.

Two clarifications about $\mathbf{s} \in \mathbb{C}^{K}$ specifically, since its two properties come from
completely different places and are easy to merge by mistake:

- **"Complex" is not a consequence of QAM.** It is a consequence of *linear modulation in complex baseband*,
  which every practical constellation obeys — QPSK, $\pi/2$-BPSK, 16/64/256/1024-QAM alike are all just sets
  of points in the $I/Q$ plane, differing only in how many points and where. 5G NR does use QAM families
  (TS 38.211 §5.1: QPSK through 1024-QAM in DL, plus $\pi/2$-BPSK for DFT-s-OFDM in UL), so in *this* system
  $s_k$ is indeed a QAM point — but if you swapped the constellation the model would not change one symbol.
  What actually matters downstream is much weaker than "QAM": only that the symbols are zero-mean, unit-power
  and mutually uncorrelated, $\mathbb{E}[\mathbf{s}\mathbf{s}^{H}] = I$, which is what C.3's power
  normalization and the SINR expressions rely on.
- **"$K$ entries" is not an orthogonality statement.** $\mathbf{s}$ has $K$ components for the plain reason
  that there are $K$ users and each gets *one* symbol per resource element — $s_k$ is simply "the data
  intended for user $k$" on this subcarrier, in this OFDM symbol. The users are emphatically **not** placed
  in pre-existing orthogonal dimensions; that is precisely what makes MU-MIMO hard. They share the *same*
  time and the *same* frequency, and the only thing separating them is space — the fact that their channel
  vectors $\mathbf{h}_k$ point in different directions in $\mathbb{C}^{64}$. That separation is neither
  automatic nor exact: it must be *manufactured* by the precoder, and it succeeds only to the extent that
  $H_{\text{eff}}$ comes out diagonal. If two users' channels are nearly parallel, no choice of $W$ makes
  them orthogonal at full gain — the failure mode quantified in C.2.1. So orthogonality is the *goal* of the
  design, not a property of $\mathbf{s}$.

  (Contrast this with schemes where orthogonality really is built in: OFDMA gives each user a *different*
  subcarrier, TDMA a different time slot. Those are safe but spend $K$ times the resources. MU-MIMO's whole
  proposition is reusing one resource $K$ times over, paid for by needing accurate CSI — which is exactly why
  this thesis cares so much about what feedback error does to inter-user geometry.)

Read entry by entry, $y_j = \sum_k [H_{\text{eff}}]_{jk}\,s_k + n_j$: the **diagonal** entry
$[H_{\text{eff}}]_{jj} = \mathbf{h}_j^{H}\mathbf{w}_j$ multiplies user $j$'s own symbol (the wanted term)
while the **off-diagonal** entries of row $j$ multiply everybody else's symbols (the interference sum). So
the whole multi-user problem compresses to one sentence — *make $H_{\text{eff}}$ as diagonal as possible* —
and that $K\times K$ matrix is precisely what C.1 sets out to control and what the code computes as `Heff`
(l.107). Note the shapes: $H^{H}$ is $K\times 64$ and $W$ is $64\times K$, so the 64 antennas are summed away
and what survives is purely a user-to-user table.

**Where this sits in the whole system.** Equations (A.3) are one slice of a much longer chain, and the three
figures below place that slice in the complete 5G FDD massive MU-MIMO OFDM system — first as a block diagram
of the transmitter, channel and receiver; then as the signal structure those blocks operate on; then as the
spatial picture that explains why the precoder is the delicate part.

![Textbook-style block diagram of the downlink in which every arrow carries the name of the signal at that point and the number of the equation defining it. K user QAM streams s_k(f) enter the linear precoder W(f), whose output on antenna i is x_i(f), Eq. 1. Each of the 64 antenna branches then passes through an N_f-point IDFT giving the time samples x_i[n], Eq. 2; cyclic-prefix insertion with parallel-to-serial conversion giving x-tilde_i[n], Eq. 3; a digital-to-analogue converter giving the continuous complex baseband waveform x-tilde_i(t), Eq. 4; and an RF up-converter giving the real passband waveform p_i(t), Eq. 5, radiated by the 8 by 8 uniform planar array at 3.5 GHz. Dashed vertical lines mark the three domains: digital, analog baseband and passband. Rays cross the multipath channel h_k(f) to K single-antenna users, each receiving r_k(t), Eq. 6, then sampling, removing the cyclic prefix and applying the DFT to obtain the per-subcarrier scalar y_k(f), Eq. 7, and finally equalizing and detecting to obtain the symbol estimate s-hat_k, Eq. 8. A dashed feedback path runs right to left: the user estimates h-hat_k(f) from CSI-RS pilots, the encoder compresses it to a B-bit codeword z, the codeword is reported on the uplink carrier f_UL which differs from f_DL, the decoder at the gNB reconstructs H-hat, and regularized zero forcing produces W(f), Eq. 9, which feeds back into the precoder. The nine equations are listed in two columns beneath the diagram.](figures/mumimo_ofdm_blockdiagram.svg)

Read left to right, Figure 1 is the physical realization of Eq. (1)–(3): the precoder mixes the $K$ symbol
streams into $N_t$ antenna signals; everything downstream of it (IDFT, cyclic prefix, RF) is a *per-antenna*
operation, and everything upstream (coding, modulation) is *per-user*. **The precoder is the only stage in
the entire chain that couples the users to one another** — which is why the whole thesis lives there. Note
also that the receiver never sees $W$: the UE simply equalizes whatever effective scalar arrives, so a bad
precoder cannot be repaired downstream.

**The precoder as a multiplexer.** That reading is the right one, provided the word is qualified: $W$ is a
**spatial** multiplexer, and it multiplexes by *superposition* rather than by *partition*. A classical
multiplexer — TDM, FDM, the OFDMA scheduler one layer up — hands each user a disjoint slice of a shared
resource: your subcarriers are not my subcarriers, so nothing ever overlaps and demultiplexing is a matter of
picking the right slice back out. The linear precoder does the opposite. All $K$ users occupy the **same**
subcarrier, the same OFDM symbol, the same 64 antennas, at the same instant; what separates them is only the
direction their energy is steered in. In terms of the two indices of $W(f) \in \mathbb{C}^{N_t\times K}$ this
is a fan-out followed by a fan-in: reading down column $k$, the single symbol $s_k(f)$ is copied to all $N_t$
antennas with a different complex weight each (fan-out, $1 \to N_t$); reading across row $i$, antenna $i$ then
adds up the $K$ contributions destined for different users and radiates their **sum** as the one scalar
$x_i(f)$ (fan-in, $K \to 1$). The map is $\mathbb{C}^{K} \to \mathbb{C}^{N_t}$, so it is a $K$-to-$N_t$
multiplexer in the same sense that a matrix is a mixer, and it is a beamformer at the same time — the two are
not separate blocks, the weight that multiplexes user $k$ onto antenna $i$ *is* the phase that steers user
$k$'s beam.

Where a conventional multiplexer is paired with a demultiplexer at the far end, here **the channel performs the
demultiplexing** and it does so imperfectly. The UE cannot undo $W$; it never sees it. What it sees is
$H_{\text{eff}} = H^{H}W$, and the users come apart only to the extent that this $K\times K$ matrix is close to
diagonal — off-diagonal entries are the residue of an imperfect demultiplexing, and they arrive as
interference, not as recoverable signal. A TDM multiplexer is exact by construction; a spatial one is exact
only if the users' channels are orthogonal, which they never quite are. **That gap is the whole subject of
Topic 25**: $\mu$, the conditioning of $A$, and the eigenvalue spread of §C.2 are all statements about how
badly this particular multiplexer leaks.

**What the $N_t$ IDFT blocks are for, and what they compute.** Everything so far has been written for *one*
subcarrier, so the natural first guess — that the vector $\mathbf{x} = W\mathbf{s}$ is what enters an IDFT —
mixes up the two axes that the transmitter is juggling. Lay them out explicitly. There are two indices:
the **antenna** $i = 1,\dots,N_t$ and the **subcarrier** $f = 0,\dots,N_f-1$. Precoding happens
*independently on every subcarrier*, because the channel is different on each one:

$$ \mathbf{x}(f) \;=\; W(f)\,\mathbf{s}(f) \quad\Longleftrightarrow\quad x_i(f) \;=\; \sum_{k=1}^{K} W_{ik}(f)\,s_k(f), \qquad f = 0,\dots,N_f-1 . $$

There is **one precoding matrix per subcarrier, not one per antenna**: $W(f) \in \mathbb{C}^{N_t \times K}$,
so the family is $\{W(0),\dots,W(N_f-1)\}$ — $N_f$ matrices in total. In $W_{ik}(f)$ the index $i$ merely
selects the **row** of that single matrix, i.e. antenna $i$'s share of it, exactly as $k$ selects the column
(user $k$'s beam). Written the other way round, column $k$ of $W(f)$ is the beam $\mathbf{w}_k(f)\in
\mathbb{C}^{N_t}$ of §A.2, and row $i$ is "what antenna $i$ is told to do for each of the $K$ users on this
subcarrier". The per-antenna scalar $x_i(f)$ is then the inner product of that row with $\mathbf{s}(f)$,
which is just the $i$-th component of the matrix–vector product $\mathbf{x}(f) = W(f)\mathbf{s}(f)$ — the same
Eq. (1), read one entry at a time. (In a real gNB the frequency granularity is coarser: one $W$ is reused
across a subband of adjacent subcarriers, since the channel barely changes over a few hundred kHz. The code
mirrors this with `sc_stride`, evaluating the loss on a subsampled set of subcarriers rather than all $N_f$.)

**Notation for the three domains.** The frequency-domain sample, the time-domain sample and the analog
waveform all belong to antenna $i$, so they share the letter $x$ and are told apart by their argument:
**round brackets with $f$ mean frequency domain** ($x_i(f)$, one value per subcarrier), **square brackets
with $n$ mean discrete time** ($x_i[n]$, one value per sample), and **round brackets with $t$ mean continuous
time** ($\tilde x_i(t)$, an analog voltage defined at every instant). Many textbooks — Proakis among them — instead capitalize the
frequency-domain quantity, writing $X_k$ for the symbol on subcarrier $k$ and $x_n$ for the time sample; that
convention is avoided here only because capitals already denote matrices throughout this doc ($W$, $H$,
$H_{\text{eff}}$), and $\mathbf{x}(f) = W(f)\mathbf{s}(f)$ is a vector, not a matrix. Bold stays reserved for
vectors, so $\mathbf{x}(f) \in \mathbb{C}^{N_t}$ is the whole antenna vector on subcarrier $f$ and the plain
italic $x_i(f)$ is its $i$-th entry.

**In what sense a QAM point is a frequency-domain quantity.** The symbol $s_k(f)$ is a point of the
constellation of Figure 2d — a complex number $s = I + \mathrm{j}Q$ with $\mathbb{E}[|s|^2]=1$ — and it is
*already* a frequency-domain sample, not something that gets transformed into one later. Nothing was measured
and analysed to obtain it: the data is **born in the frequency domain**, and the IDFT that follows is a
*synthesis* step, not an *analysis* step. This is the one place where OFDM inverts the usual textbook order,
in which a waveform exists first and its spectrum is computed afterwards.

The meaning of the number is read off the IDFT itself. In
$x_i[n] = N_f^{-1/2}\sum_f x_i(f)e^{\mathrm{j}2\pi fn/N_f}$ the sample $x_i(f)$ is the **coefficient of the
complex sinusoid $e^{\mathrm{j}2\pi fn/N_f}$** — the discrete Fourier series coefficient of the waveform about
to be transmitted. So the I/Q plane and the frequency domain are the same picture with two labels:

$$ |s_k(f)| \;=\; \text{amplitude of the tone on subcarrier } f, \qquad \angle s_k(f) \;=\; \text{its starting phase.} $$

A 16-QAM point at $(I,Q)=(3,1)/\sqrt{10}$ is the instruction *"transmit the subcarrier-$f$ tone with relative
amplitude $|s| = \sqrt{3^2+1^2}/\sqrt{10} = 1$ and phase $\arctan(1/3) = 18.4^\circ$"*. Moving around the constellation moves the
tone's amplitude and phase; it does not move it in frequency. The frequency itself is fixed by the index $f$
alone — $f\,\Delta f$ hertz from the carrier, with $\Delta f = 30$ kHz — which is why the constellation and the
spectrum can be drawn as two separate panels of Figure 2 without contradiction: panel (d) says *how much and
with what phase*, panel (a) says *where*.

Panel (a) also shows what "the frequency domain" means here physically. The index $f$ is discrete, one value
per subcarrier, but the radiated waveform has a continuous spectrum: each subcarrier contributes a sinc
centred at $f\,\Delta f$, of width $1/T_u$, **scaled by its own complex QAM value**. Those sincs overlap
heavily, yet each is zero at every *other* subcarrier's centre, so sampling the received spectrum at
$f'\Delta f$ recovers $s_{k}(f')$ with no contribution from its neighbours. That is the orthogonality of OFDM,
and it is what allows the chain to be described subcarrier by subcarrier — one QAM point per user per
resource element, one $K\times K$ system per subcarrier, all of them independent.

**What enters the precoder is already a sequence.** Each user's $s_k$ is not one constellation point repeated
across the band: the QAM mapper emits **one QAM symbol per subcarrier**, so in a single OFDM symbol user $k$
supplies a whole vector $s_k(0), s_k(1),\dots,s_k(N_f-1)$, every entry a different point drawn from that
user's own bit stream. The unit of data is the **resource element** — one subcarrier $\times$ one OFDM symbol
$\times$ one layer — and every data RE of Figure 2c carries its own symbol. With 3276 usable subcarriers and
16-QAM this is $3276\times 4 \approx 13{,}100$ bits per user in one OFDM symbol; sending the *same* point on
every subcarrier would deliver 4 bits instead, which is a repetition code and throws away the whole benefit of
a wideband channel. Three qualifications keep the count honest: only the 3276 occupied subcarriers of the 4096
carry anything, and within those some REs are CSI-RS or DM-RS pilots rather than data; the vector is renewed
every OFDM symbol, so it is one *column* of the resource grid, not the grid; and strictly it is one symbol per
**layer**, which coincides with per user only because $n_{rx}=1$ here — with a two-antenna UE that user would
occupy two layers per RE, and the $K$ of these equations would count layers rather than users.

The precoder therefore neither creates nor consumes the frequency axis. It mixes **across users at one
frequency at a time**: fix $f$, gather the $K$ users' symbols *for that subcarrier* into
$\mathbf{s}(f) = [s_1(f),\dots,s_K(f)]^{\top}\in\mathbb{C}^{K}$, map it to
$\mathbf{x}(f) = W(f)\mathbf{s}(f)\in\mathbb{C}^{N_t}$, and repeat independently for every $f$ — with a
different $W(f)$ each time, since a frequency-selective channel wants different beams across the band. What
the precoder produces is a new set of sequences, one per *antenna* instead of one per user, each entry still
tied to a single subcarrier. Nothing in the transmit chain mixes across frequency at all until the IDFT.

Stated as a change of shape, the stage takes $K$ sequences of length $N_f$ to $N_t = 64$ sequences of length
$N_f$: the subcarrier axis is untouched and the *other* axis is the one that changes, independently at each
$f$. So the whole precoding stage is 4096 separate little matrix–vector products
$\mathbb{C}^{K}\to\mathbb{C}^{64}$, sharing nothing with one another except that their results are filed into
the same table — and each antenna's row of $N_f$ mixed values is then what enters that antenna's IDFT. One
consequence is worth naming, because it is easy to keep picturing constellations too far down the chain: a
mixed value $x_i(f)$ is **not** a QAM point. It is a weighted sum of $K$ of them, so it lands anywhere in the
complex plane, carries no bits of its own, and for large $K$ looks increasingly Gaussian — which is part of
why the time waveform has such a high peak-to-average ratio (Figure 3c). The constellation exists only at the
two ends of the link, at the mapper before the precoder and at the detector after the UE divides out
$[H_{\text{eff}}]_{kk}$; everything in between is arbitrary complex numbers.

Collect the results into one $N_t \times N_f$ table, antennas down, subcarriers across. Then the division
of labour is easy to state: **the precoder works down the columns (mixing users, one subcarrier at a time),
and each IDFT works along a row (turning one antenna's spectrum into that antenna's time waveform).** That is
why there are $N_t$ of them and not $K$ — the IDFT sits *after* the users have already been mixed, so it no
longer knows or cares that there were $K$ of them. Row $i$ is antenna $i$'s frequency-domain signal, and its
$N_f$-point inverse DFT is

$$ \boxed{\;x_i[n] \;=\; \frac{1}{\sqrt{N_f}}\sum_{f=0}^{N_f-1} x_i(f)\,e^{\,\mathrm{j}2\pi fn/N_f} \;=\; \frac{1}{\sqrt{N_f}}\sum_{f=0}^{N_f-1}\Bigl(\sum_{k=1}^{K} W_{ik}(f)\,s_k(f)\Bigr) e^{\,\mathrm{j}2\pi fn/N_f},\;}\qquad n = 0,\dots,N_f-1 $$

with $1/\sqrt{N_f}$ the usual unitary normalization (so the transform preserves energy, as in
Proakis Eq. 11.2-20).

> **📐 THEORY BOX — reading the DFT/IDFT, and where $\Delta f$, $T_u$ and $T_s$ come from.**
> *Standard signal-processing background. Nothing here is specific to this project; skip it if the
> transform pair is already familiar.* Everything below is shown at $N = 4$, because every mechanism that
> operates at $N_f = 4096$ already operates at $N = 4$, only with fewer terms to write down.
>
> **1. One number generates everything.** Let $w = e^{\mathrm{j}2\pi/N}$: the point one $N$-th of the way
> around the unit circle. Multiplying by $w$ *rotates* by that much, and after $N$ steps you are home,
> $w^{N}=1$. At $N=4$, $w = \mathrm{j}$ and its powers are $1,\ \mathrm{j},\ -1,\ -\mathrm{j}$, then repeat.
>
> **2. The $N$ tones.** Define tone $f$ as the sequence $e_f[n] = w^{fn}$, $n = 0\ldots N-1$: *take steps of
> $f$ slices, with $n$ counting the steps.* At $N=4$:
>
> | | $n=0$ | $n=1$ | $n=2$ | $n=3$ | laps across the window |
> |---|---|---|---|---|---|
> | $e_0$ | $1$ | $1$ | $1$ | $1$ | 0 (never moves — DC) |
> | $e_1$ | $1$ | $\mathrm{j}$ | $-1$ | $-\mathrm{j}$ | 1 |
> | $e_2$ | $1$ | $-1$ | $1$ | $-1$ | 2 |
> | $e_3$ | $1$ | $-\mathrm{j}$ | $-1$ | $\mathrm{j}$ | 3 |
>
> So **$f$ counts complete laps across the window**, and there are exactly $N$ distinct tones: $f=N$ would
> give $w^{Nn}=1$, the same sequence as $f=0$. That is why a length-$N$ signal has $N$ frequencies, no more.
>
> **3. The IDFT mixes them.** Given a recipe $X(f)$, scale each tone by its weight and add:
> $x[n] = \sum_f X(f)\,w^{fn}$. Take $X = (1,0,1,0)$ — one part tone 0, one part tone 2:
> $(1,1,1,1) + (1,-1,1,-1) = (2,0,2,0)$. Nothing is being *solved* in this direction; a recipe is being
> executed. This is the transmitter's direction: the QAM points *are* the recipe.
>
> **4. The DFT measures them.** To ask how much of tone $f$ is present, multiply the signal by that tone
> *run backwards* — the conjugate $w^{-fn}$ — and add up. Probing $x = (2,0,2,0)$ for tone 2, with
> $w^{-2n} = (1,-1,1,-1)$, gives $2+0+2+0 = 4 = N\cdot X(2)$. Probing the same $x$ for tone 1, with
> $w^{-n} = (1,-\mathrm{j},-1,\mathrm{j})$, gives $2+0-2+0 = 0$. The probe returns one ingredient and
> **exactly zero** for every other.
>
> **5. Why the others vanish.** Probing a signal made of tone $f'$ with tone $f$ produces
> $w^{f'n}w^{-fn} = w^{(f'-f)n}$ — again just a tone, of index $k = f'-f$. So the question reduces to: what
> is the sum of all $N$ samples of a tone? For $k=0$ every term is 1 and the sum is $N$. For any other $k$
> the samples are $N$ points spread evenly around the circle — at $N=4,k=1$: $1+\mathrm{j}-1-\mathrm{j}=0$ —
> and adding them is finding the centre of mass of equal weights placed symmetrically on a wheel: the centre,
> **zero**. That single fact is the orthogonality of the tones, and it is what lets the UE read subcarrier
> 2000 without subcarrier 2001 contaminating it, even though the two overlap completely on the air.
>
> **6. Reading the pair.** $x[n] = N^{-1/2}\sum_f X(f)w^{+fn}$ **builds** from tones;
> $X(f) = N^{-1/2}\sum_n x[n]w^{-fn}$ **measures** against tones. They differ only in the sign of the
> exponent (forwards vs backwards rotation) and in which index is summed. Since the tones are orthogonal and
> the $1/\sqrt{N}$ makes them unit-length, the matrix is unitary: the transform is a *rotation* of
> $\mathbb{C}^{N}$, so no information is created or lost and energy is preserved. $x[n]$ and $X(f)$ are the
> same $N$ numbers written twice — as *samples of a waveform*, and as *amounts of tones*.
>
> **7. Where the seconds and the hertz enter: $\Delta f\,T_u = 1$.** Steps 1–6 contain no physical units at
> all; $f$ and $n$ are step counts. Units appear only when we say the window lasts $T_u$ seconds. Then,
> since hertz means *laps per second* and tone $f$ makes $f$ laps in $T_u$ seconds, its frequency is
> $f/T_u$ Hz. Neighbouring tones are therefore always $1/T_u$ Hz apart, and that gap is what we call
> $\Delta f$:
> $$ \Delta f = \frac{1}{T_u} \qquad\Longleftrightarrow\qquad \Delta f\,T_u = 1 . $$
> Multiplying the units out, $\text{Hz}\times\text{s} = \text{laps}$, so the product being 1 says literally:
> **the lowest subcarrier completes exactly one lap in one symbol**, and every other completes a whole
> number of laps. Check it: $30\,000 \times 33.3\times10^{-6} = 1$; one cycle of a 30 kHz wave lasts
> $33.3\ \mu\text{s}$, precisely the symbol length. This is not a formula to memorize but the *fit condition* that
> step 5 needs — if the symbol lasted 40 $\mu\text{s}$ the 30 kHz tone would stop mid-lap, the points would no
> longer be spread evenly, the sum would not be zero, and every subcarrier would leak into its neighbours.
>
> **8. And therefore $T_s = 1/(N_f\Delta f)$.** The same reasoning applied to the other index. The IDFT
> assigns the term $(f,n)$ the phase $2\pi fn/N_f$; declaring that bin $f$ means $f\Delta f$ hertz and sample
> $n$ means $nT_s$ seconds makes its physical phase $2\pi(f\Delta f)(nT_s)$. The two must agree for every $f$
> and $n$:
> $$ fn\,\Delta f\,T_s = \frac{fn}{N_f} \quad\Longrightarrow\quad \Delta f\,T_s = \frac{1}{N_f} \quad\Longrightarrow\quad \boxed{\;T_s = \frac{1}{N_f\,\Delta f}\;} $$
> So $T_s$ is not something the IDFT *computes*; it is the one sample spacing under which the numbers the
> IDFT returned really are samples of the waveform that was asked for. Any other choice would make
> $e^{\mathrm{j}2\pi fn/N_f}$ something other than the tone $f\Delta f$ sampled at $nT_s$, and the antenna
> would radiate a time-scaled version of the intended symbol. With $N_f = 4096$ and $\Delta f = 30$ kHz,
> $\Delta f\,T_s = 1/4096$ and $T_s = 1/122.88$ MHz $= 8.14$ ns.
>
> **9. Why it is fast.** $w^{fn}$ depends only on $fn \bmod N$, so the $N^2$ products contain only $N$
> distinct values, endlessly repeated. The FFT is the bookkeeping that exploits that redundancy, taking
> $N^2$ down to $N\log N$ — for $N_f = 4096$, about 17 million operations down to roughly 49 000. That is
> what makes running one transform per antenna per symbol, $N_t = 64$ times every 33.3 $\mu\text{s}$, affordable.

The next block prepends the cyclic prefix, $\tilde x_i[n] = x_i[(n)_{N_f}]$ for
$n = -N_{\text{cp}},\dots,N_f-1$, i.e. it copies the last $N_{\text{cp}}$ samples to the front
(Figure 2b), and serializes. The block that leaves this stage — $N_f + N_{\text{cp}}$ samples, lasting
$T_{\text{cp}} + T_u$ — is one OFDM symbol as antenna $i$ will transmit it, and it holds *all $K$ users' data
on all $N_f$ subcarriers* blended together, every user's entire frequency sequence spread across every sample.
That is why one prefix protects the whole thing at once, and why it takes the receiver's DFT to pull it apart
into per-subcarrier scalars again. Everything to this point is still **discrete**: $x_i[n]$ and $\tilde x_i[n]$ are
finite lists of complex numbers held in the gNB's digital front end, not signals. The transition to continuous
time happens in the next block, the D/A converter, which interpolates the samples with a reconstruction
pulse $g(\cdot)$ at the sampling rate $1/T_s = N_f\Delta f$ (for $N_f = 4096$ and $\Delta f = 30$ kHz, about
$122.88$ Msample/s):

$$ \tilde x_i(t) \;=\; \sum_{n} \tilde x_i[n]\,g(t - nT_s), \qquad T_s = \frac{1}{N_f\,\Delta f}, $$

with $g$ ideally $\operatorname{sinc}(t/T_s)$ and in practice a shaped filter followed by the analog
reconstruction filter. Until this block the samples are only numbers; the pulse shape is what the converter
gives them. What the step does to the spectrum — where the image copies of Figure 3f come from, why the
sample rate is 122.88 MHz rather than 100, and why $g$ never has to be mentioned again afterwards — is worked
out in the box below.

Two converters run in parallel, one fed with $\Re\{\tilde x_i[n]\}$ and one with
$\Im\{\tilde x_i[n]\}$, producing the real and imaginary parts of the same complex baseband waveform
$\tilde x_i(t)$. The RF stage then up-converts it to the passband signal
$p_i(t) = \sqrt{2}\,\Re\{\tilde x_i(t)e^{\,\mathrm{j}2\pi f_{\text{DL}}t}\}$ that antenna $i$ radiates — the
only quantity in the whole chain that is a physical voltage, and the only one that is real-valued (Figure 3).

> **📐 THEORY BOX — the D/A step in the frequency domain: images, the reconstruction filter, and the
> spectrum of one OFDM symbol.** *Standard sampling theory; it justifies the two claims the main text uses —
> that $g$ multiplies every subcarrier by the same number, and that 122.88 MHz is fast enough.*
>
> **The interpolation, written as a convolution.** Eq. (4) can be split into a sampling step and a filtering
> step,
> $$ \tilde x_i(t) \;=\; \Bigl[\sum_n \tilde x_i[n]\,\delta(t - nT_s)\Bigr] * g(t), $$
> which is the form that explains the images: multiplying by an impulse train in time makes the spectrum
> periodic with period $1/T_s$, and convolving with $g$ in time multiplies by $G(f)$ in frequency, which is
> what removes the copies.
>
> **The same operation in frequency.** Transforming turns the convolution into a product, and because
> $\mathcal{F}\{\delta(t - nT_s)\} = e^{-\mathrm{j}2\pi f nT_s}$, each shifted pulse contributes that phase
> ramp times $G(f)$:
> $$ \boxed{\;\tilde X_i(f) \;=\; \underbrace{\Bigl(\sum_n \tilde x_i[n]\,e^{-\mathrm{j}2\pi f nT_s}\Bigr)}_{\text{periodic in } f \text{ with period } 1/T_s} \; G(f).\;} $$
> Reading the two factors is reading Figure 3f. The bracket is the discrete-time Fourier transform of the
> sample sequence, and it is **periodic with period $1/T_s$** — replacing $f$ by $f + 1/T_s$ multiplies every
> term by $e^{-\mathrm{j}2\pi n} = 1$. That periodicity *is* the train of images: sampling cannot produce a
> spectrum that dies away, only one that repeats. The second factor is the rectangle of width $1/T_s$, so the
> product keeps exactly one period and discards the rest; and since $|G(f)|$ is constant across the occupied
> band, inside that surviving period the shape is untouched. Two limits of the bracket connect the figures:
> the sum over $n$ is **finite in practice** — one OFDM symbol is $N_f + N_{\text{cp}}$ samples, not an
> endless stream — which is why each subcarrier appears smeared into a sinc of width $1/T_u$ (Figure 2a)
> rather than a spectral line and why Figure 3b is a ragged curve; and evaluating it on the grid
> $f = k\Delta f$ returns the numbers we started from, $x_i(k)$, since the DFT is the DTFT sampled at
> multiples of $\Delta f$. Those are the dots of Figure 3b, the only values the receiver's DFT reads back.
>
> **Poisson: the same thing as a sum over copies.** The periodicity above is implicit — it has to be checked
> rather than seen. Poisson's summation formula gives the identical quantity as a sum over *copies* instead
> of a sum over *samples*, and there the shifts are explicit:
> $$ \sum_n \tilde x_i[n]\,e^{-\mathrm{j}2\pi f nT_s} \;=\; \frac{1}{T_s}\sum_{m=-\infty}^{\infty} \tilde X_{i,c}\!\left(f - \frac{m}{T_s}\right), $$
> where $\tilde X_{i,c}$ is the spectrum of the continuous waveform the samples were taken from. The $m = 0$
> term is the curve of Figure 3b and every other $m$ is a replica of it at $f - m/T_s$ — the dashed images of
> Figure 3f. The two sides are the same function written from the two directions, and the second is the one
> to picture.
>
> The two summation ranges are not in conflict, although they look it: the left sum runs over all $n$ and the
> right over all $m$, while one OFDM symbol has only $N_f + N_{\text{cp}}$ samples. Take $\tilde x_{i,c}(t)$
> to be the waveform of that one symbol, already zero outside $[-T_{\text{cp}}, T_u)$. Its samples are then
> zero outside the finite range as well, so the infinite sum on the left *is* the finite one — the missing
> terms are zero rather than neglected, and the identity is exact. Finite support in time and an endless
> train of copies in frequency are statements about different axes; a signal of finite duration still repeats
> forever in $f$, because nothing stops the periodicity. What the finite support does control is the *shape*
> being replicated: $\tilde X_{i,c}$ is the transform of a time-limited waveform, hence the sinc smearing of
> width $1/T_u$ already present in Figure 3b, which Poisson then copies every $1/T_s$.
>
> **Computing $\tilde X_{i,c}(f)$ by hand.** The quantity being replicated is short enough to derive in three
> lines, and doing so shows where the sincs come from. Write the one-symbol waveform as a windowed sum of
> tones, with the time origin at the centre of the window — a choice that removes a linear phase and changes
> nothing physical — and with $c_m = x_i(m)$ the precoder output on subcarrier $m$:
> $$ \tilde x_{i,c}(t) \;=\; \Bigl(\sum_m c_m\,e^{\,\mathrm{j}2\pi m \Delta f\, t}\Bigr)\,\mathrm{rect}\!\left(\frac{t}{T_u}\right). $$
> Transform term by term. Each tone contributes an integral over the window,
> $\int_{-T_u/2}^{T_u/2} e^{-\mathrm{j}2\pi(f - m\Delta f)t}\,\mathrm{d}t = T_u\,\operatorname{sinc}\!\bigl((f - m\Delta f)T_u\bigr)$
> with $\operatorname{sinc}(x) = \sin(\pi x)/(\pi x)$, so
> $$ \boxed{\;\tilde X_{i,c}(f) \;=\; T_u\sum_m c_m\,\operatorname{sinc}\!\bigl((f - m\Delta f)\,T_u\bigr) \;=\; T_u\sum_m c_m\,\operatorname{sinc}(u - m),\qquad u = f/\Delta f.\;} $$
> Only two standard facts are used: a rectangular window of length $T_u$ transforms to a sinc of width
> $1/T_u$, and multiplying by $e^{\mathrm{j}2\pi m\Delta f t}$ shifts that sinc to $m\Delta f$. Linearity
> does the rest, and the result is precisely the weighted sinc sum plotted in Figure 3b.
>
> The consistency check closes the loop with Figure 2a. On a subcarrier centre $f = k\Delta f$ the argument
> $u - m$ is the integer $k - m$, and $\operatorname{sinc}$ of a non-zero integer is zero, so every term but
> one dies:
> $$ \tilde X_{i,c}(k\Delta f) \;=\; T_u\,c_k . $$
> Sampling the continuous spectrum on the subcarrier grid returns the precoder output itself — that is the
> orthogonality of Figure 2a and the dots of Figure 3b, obtained here as a consequence rather than assumed.
> If the derivation is repeated strictly, with the cyclic prefix included, the window is $T_{\text{cp}}+T_u$
> rather than $T_u$; the sincs become slightly narrower and their nulls no longer land on the subcarrier
> grid, so the clean collapse above is the statement for the useful part alone. That is the relevant one,
> since the receiver discards the prefix before its DFT.
>
> **The same thing read straight off the IFFT.** The derivation above transforms the continuous waveform,
> which is the physically honest route but hides how little the transmitter actually does. Starting instead
> from the samples the IFFT emits shows the sincs and the images arriving together, from one sum. Take
> $\tilde x_i[n] = \sum_k c_k\,e^{\mathrm{j}2\pi kn/N_f}$, note that $\Delta f\,T_s = 1/N_f$, and transform
> the finite sequence:
> $$ \sum_{n=0}^{N_f-1}\tilde x_i[n]\,e^{-\mathrm{j}2\pi f nT_s} \;=\; \sum_k c_k \sum_{n=0}^{N_f-1} e^{-\mathrm{j}2\pi (f - k\Delta f) nT_s} \;=\; \sum_k c_k\,e^{-\mathrm{j}\phi_k(f)}\,\frac{\sin\bigl(\pi (f - k\Delta f)\,T_u\bigr)}{\sin\bigl(\pi (f - k\Delta f)\,T_s\bigr)}, $$
> the inner sum being geometric, with $N_fT_s = T_u$ and $\phi_k$ a linear phase from the window's offset
> origin. That ratio is the **Dirichlet kernel**, and it carries both scales of this section at once. Its
> numerator vanishes whenever $(f - k\Delta f)T_u$ is a non-zero integer, i.e. at *every other subcarrier
> centre* — orthogonality, now visible as a property of the formula rather than a consequence checked
> afterwards. Near its own centre the denominator is small enough that $\sin(\pi x)\approx \pi x$, and the
> kernel becomes $N_f\operatorname{sinc}\bigl((f-k\Delta f)T_u\bigr)$, recovering the boxed result above up
> to the usual $T_s$ scaling between a DTFT and a CTFT. Meanwhile the denominator is periodic with period
> $1/T_s$, so the whole expression repeats every 122.88 MHz: the Dirichlet kernel is the periodic sinc, and
> the images are not a separate phenomenon added by the converter but the same formula continued past the
> band edge. One line therefore answers both questions this section raises — where the sincs come from, and
> where the copies come from — and it makes plain that no stage computes either: they are what the IFFT's
> own summation looks like when transformed.
>
> **What this idealizes, and what fixes the sample rate.** A strictly time-limited signal cannot be strictly
> band-limited, so the sinc tails of $\tilde X_{i,c}$ decay but never vanish, consecutive replicas overlap a
> little, and no $G(f)$ removes them perfectly; the residue is out-of-band emission. It is the reason NR
> occupies 3276 of the 4096 subcarriers rather than all of them — the unused edges are the guard band into
> which the tails are allowed to fall before the spectral mask applies, and the reason Figure 3f shows the
> curve falling away *before* the edge of $|G(f)|$ rather than reaching it. The rate itself follows from the
> same picture: the replicas are spaced $1/T_s = 122.88$ MHz apart while the occupied band is 100 MHz wide,
> so consecutive copies leave a 22.88 MHz gap and $G(f)$ can suppress them while still being flat across
> everything that carries data. Had the sample rate been lower than the occupied bandwidth the copies would
> overlap, no filter could separate them, and the reconstruction would be wrong — that is aliasing.

> **📐 THEORY BOX — three meanings of "symbol".** *Terminology only, but worth pinning down: the word is used
> for three different objects in this section and they are easy to conflate.* A **QAM symbol** is one
> constellation point $s_k(f)$, carrying $\log_2 M$ bits, occupying one subcarrier of one OFDM symbol. An
> **OFDM symbol** is the whole block of $N_f$ subcarriers over one $T_u$ interval — the unit that the IDFT
> produces and the cyclic prefix protects, and the column unit of the resource grid in Figure 2c. A
> **sample** $x_i[n]$ or $\tilde x_i[n]$ is neither: it is one number of the time sequence, a fixed-point
> value of typically 12–16 bits for $\Re$ and the same for $\Im$, with no bit-to-constellation mapping of its
> own. Bits become constellation points once, at the QAM mapper before the precoder; everything downstream of
> that moves numbers around.


Two things are worth making explicit about this transform, because both are easy to picture wrongly. The
first concerns its **input**. On a fixed subcarrier, $x_i(f) = \sum_k W_{ik}(f)s_k(f)$ is a sum of $K$
phasors: term $k$ is the constellation point $s_k(f)$ scaled in length by $|W_{ik}(f)|$ and rotated by
$\angle W_{ik}(f)$, and $x_i(f)$ is the tip of the resulting chain of arrows in the complex plane. Neither
$\mathbf{s}(f)\in\mathbb{C}^{K}$ nor $\mathbf{x}(f)\in\mathbb{C}^{N_t}$ can be drawn as a single picture once
$K>1$ or $N_t>1$ — but the *entries* can, one Argand diagram per user and per antenna, and that is enough to
see what $W$ does: it produces every antenna's transmit phasor as a weighted, rotated superposition of the $K$
user phasors. Sweeping $f$ across the band then gives antenna $i$ its input sequence
$\{x_i(0),\dots,x_i(N_f-1)\}$, which may be drawn as two real $N_f$-point sequences, one of the $\Re$ parts
and one of the $\Im$ parts.

The second concerns its **output**, and here the two sequences must not be thought of as travelling through
separately. The IDFT is a *complex* transform: it is one block with a complex input and a complex output, not
two real IDFTs running side by side. Writing $x_i(f) = I_f + \mathrm{j}Q_f$ and
$\theta = 2\pi fn/N_f$ and expanding $e^{\mathrm{j}\theta} = \cos\theta + \mathrm{j}\sin\theta$,

$$ \Re\{x_i[n]\} = \tfrac{1}{\sqrt{N_f}}\sum_{f}\bigl(I_f\cos\theta - Q_f\sin\theta\bigr), \qquad
   \Im\{x_i[n]\} = \tfrac{1}{\sqrt{N_f}}\sum_{f}\bigl(I_f\sin\theta + Q_f\cos\theta\bigr) . $$

**Each output part depends on both input parts** — the in-phase samples of the waveform are not the transform
of the in-phase samples of the spectrum. The two rails become separate paths only much later, at the D/A and
RF stage, where
$\Re\{\tilde x_i[n]\}$ drives the $\cos(2\pi f_{\text{DL}}t)$ branch and $\Im\{\tilde x_i[n]\}$ the
$-\sin(2\pi f_{\text{DL}}t)$ branch of the I/Q up-converter, which is precisely what
$\sqrt{2}\,\Re\{\tilde x_i(t)e^{\mathrm{j}2\pi f_{\text{DL}}t}\}$ expands to.

The output index $n$ is indeed a **time** axis: counting samples at the spacing $T_s$, the
$N_f$ points span the useful symbol duration $T_u = N_fT_s = 1/\Delta f = 33.3\ \mu\text{s}$ at $\Delta f = 30$ kHz
(Figure 2b).

> **📐 THEORY BOX — the two axes are reciprocal.** *Bookkeeping, but the source of most sign-and-factor
> confusion, since the same two numbers appear on both axes in swapped positions.* Both axes carry $N_f$
> points — the DFT is a change of basis, not a compression: the same complex numbers expressed once as
> *amplitudes of tones* and once as *samples of a waveform*. Which number plays which role:
>
> | | spacing | extent |
> |---|---|---|
> | **time** ($n$) | $T_s = 8.1$ ns | $T_u = N_f T_s = 33.3\ \mu\text{s}$ |
> | **frequency** ($f$) | $\Delta f = 1/T_u = 30$ kHz | $1/T_s = N_f\Delta f = 122.88$ MHz |
>
> The spacing on one axis is one over the extent of the other. So the subcarriers are spaced by $\Delta f$
> and the frequency axis *reaches* $1/T_s$; reading $1/T_s$ as the subcarrier spacing would inflate it by a
> factor of $N_f$.

*Why bother.* Read $x_i[n]$ again: it is a sum of $N_f$ complex sinusoids at frequencies $f/N_f$, each
weighted by the symbol we want to send on that subcarrier. The IDFT is simply **an efficient way to modulate
$N_f$ orthogonal carriers at once** — a bank of $N_f$ modulators collapsed into one $O(N_f\log N_f)$
operation (Proakis §11.2-5 makes exactly this argument). The pay-off is on the receiving side: because the
cyclic prefix makes the linear convolution with the channel look *circular*, and because the DFT diagonalizes
circular convolution, the UE's DFT undoes all of it and returns one scalar per subcarrier,
$y_k(f) = \mathbf{h}_k^{H}(f)\mathbf{x}(f) + n_k(f)$ — Eq. (7) of Figure 1. **The entire OFDM apparatus exists to make
that one-line, per-subcarrier equation true**, which is what lets the rest of Topic 25 reason about a single
$64\times K$ matrix and forget that a wideband, delay-spread channel was ever involved.

![Four-panel textbook figure of the OFDM signal structure. Panel a plots five overlapping sinc-shaped subcarrier spectra spaced by delta-f equal to one over the useful symbol duration, each peaking exactly where the others are zero, which is the orthogonality condition; delta-f is 30 kHz. Panel b shows one OFDM symbol in time: the last 2.3 microseconds of the 33.3-microsecond useful part are copied in front of it as a cyclic prefix, so any echo with delay shorter than the prefix still lands inside the same symbol and the channel becomes one complex multiplication per subcarrier. Panel c shows the time-frequency resource grid of one resource block, twelve subcarriers by fourteen OFDM symbols, with cells marked as CSI-RS pilots used for channel estimation, DM-RS demodulation pilots sent through the precoder, and data resource elements, each carrying one QAM symbol per user. Panel d shows a 16-QAM constellation in the in-phase and quadrature plane with dashed decision boundaries and a noisy cloud of received samples around one constellation point, normalized so the mean symbol energy is one.](figures/ofdm_qam_structure.svg)

Figure 2 fills in what "one subcarrier, one OFDM symbol" actually means. Panel (a) is why the frequency axis
can be sliced into $N_f$ independent channels at all; panel (b) is why each of those slices behaves like a
*single complex number* rather than a filter — the cyclic prefix absorbs the delay spread, which is exactly
what licenses the scalar Eq. (7); panel (c) shows where the pilots that produce $\hat{\mathbf h}_k$ live, and
therefore what the feedback loop is measuring; panel (d) is where the sum-rate becomes bits, since the SINR
the precoder achieves decides how dense a constellation the link can carry.

![Four-panel figure of what leaves one antenna. Panel a shows the complex baseband waveform x-tilde_i(t) of one OFDM symbol drawn as two real rails, the in-phase part solid and the quadrature part dashed, with the cyclic prefix shaded at the front and the identical tail samples shaded at the end. Panel b shows its spectrum: the coherent sum of the sinc-shaped subcarrier spectra of Figure 2a, each weighted by its own QAM symbol, giving a ragged curve that fills the 100 MHz occupied bandwidth and falls away outside it, with dots marking the subcarrier centres where every sinc but one is zero. The curve differs on the two sides of zero hertz, so the spectrum is asymmetric, which is only possible because the signal is complex. Panel c shows the real passband waveform p_i(t), a fast carrier oscillation confined inside the envelope given by the magnitude of x-tilde_i(t), drawn with 34 cycles instead of the roughly 117000 cycles per OFDM symbol at 3.5 GHz, its peaks illustrating the high peak-to-average power ratio of OFDM. Panel d shows its spectrum: the same curve reappears at plus f-DL and its mirror image at minus f-DL, because the spectrum of a real signal is Hermitian-symmetric, so the negative-frequency lobe carries no new information. Panel e zooms in on the digital-to-analogue step: twenty-two of the samples x-tilde_i[n] are drawn as stems with dots and the continuous waveform the converter produces is drawn through them, passing exactly through every dot, with the sample period T_s of 8.1 nanoseconds marked. Panel f shows the same step in frequency: a sampled signal has the panel-b spectrum repeated every one over T_s, drawn as dashed image copies on both sides, and the reconstruction filter G of f is the flat window that keeps the central copy and removes the images.](figures/passband_baseband.svg)

Figure 3 shows the two waveforms side by side, and the contrast between them is the point. In panel (a)
$\tilde x_i(t)$ is drawn as what it is — a pair of real waveforms, the I rail and the Q rail — and no antenna
could radiate it, because there is no such thing as a complex voltage. Panel (c) is what the antenna actually
carries: a single real oscillation at $f_{\text{DL}}$ whose amplitude and phase are being pushed around by
$\tilde x_i(t)$, so that $|\tilde x_i(t)|$ appears as its envelope. The drawing shows 34 carrier cycles per
symbol; the real ratio is $f_{\text{DL}}T_u \approx 117{,}000$, which is why the two time scales — nanoseconds
for the carrier, tens of microseconds for the symbol — can never appear in one honest picture.

Panel (b) is Figure 2a seen from far away. There the five sincs of five adjacent subcarriers were drawn
individually; here all of them are added coherently, each weighted by its own $s_k(f)$, which is what the
spectrum of one OFDM symbol actually looks like: a ragged curve rather than a line spectrum, ragged because
neighbouring sincs interfere everywhere *except* at the subcarrier centres, where all but one of them vanish.
Those centres are the dots, and they are the only points the receiver ever samples — which is why the rest of
the doc can speak of "the symbol on subcarrier $f$" as though the spectrum consisted of isolated values.

The frequency panels also say something the time panels only hint at. The baseband spectrum (b) is
**asymmetric**: the
subcarriers below DC carry different data from those above it, and a signal is allowed to have such a spectrum
only if it is complex. Taking the real part at up-conversion destroys that freedom. A real signal must satisfy
$P_i(-f) = P_i^{*}(f)$, so panel (d) shows the baseband shape translated to $+f_{\text{DL}}$ *together with*
its mirror image at $-f_{\text{DL}}$; the negative-frequency lobe is a consequence of realness and carries no
information that the positive one does not already have. This is exactly why the whole of §A.3 — and the whole
thesis — works with the complex baseband quantity and never with $p_i(t)$: one lobe holds all the information,
and the $\mathbb{C}^{64}$ channel vector $\mathbf{h}_k(f)$ is defined as the transfer function seen by that
lobe.

Panels (e) and (f) are the D/A step itself, which the other four panels take for granted. In (e) the stems
are the numbers $\tilde x_i[n]$ actually held in the digital front end and the curve through them is the
voltage they become; the curve passes exactly through every dot and is determined everywhere between them by
$g$, so the converter adds no information — it only chooses how to join points that were already fixed.
Panel (f) says the same in frequency, and explains why $g$ never appears again after Eq. (4). Sampling makes
the spectrum periodic: the panel-(b) shape repeats every $1/T_s$, and those extra copies (dashed) are pure
artefacts of having sampled. The reconstruction filter is the flat window that keeps the central copy and
deletes the images, and because $|G(f)|$ is constant across the occupied 100 MHz — the sample rate
$1/T_s = N_f\Delta f = 122.88$ MHz leaves ample room — it multiplies every subcarrier by the same number.
Anything the precoder wrote into $\mathbf{x}(f)$ therefore survives the converter untouched, which is the
licence for the rest of Topic 25 to reason about $\mathbf{h}_k(f)$ and $W(f)$ and never mention $g$ again.

> **📐 THEORY BOX — two rect/sinc pairs, at opposite ends of the transform.** *Reconciles the two sinc
> pictures in this section, which describe different objects and are easy to read as contradictory.* The
> sincs of Figure 2a come from a window in *time*: one OFDM symbol lasts $T_u = 33.3\ \mu\text{s}$, so each
> subcarrier is a tone truncated to a rectangle of that length, and a rectangle in time has a sinc spectrum
> of width $1/T_u = 30$ kHz — which is why those sincs are drawn on a frequency axis with exactly the
> subcarrier spacing. The filter $|G(f)|$ of Figure 3f is a window in *frequency*: it is rectangular in
> frequency, of width $1/T_s = 122.88$ MHz, and it is its impulse response $g(t)$ that is the sinc, in time,
> of width $T_s$. The two pairs are mirror images:
> $$ \underbrace{\text{rect in time } (T_u)}_{\text{one OFDM symbol}} \;\Longleftrightarrow\; \text{sinc in frequency } (1/T_u = 30\text{ kHz}), \qquad
>    \underbrace{\text{sinc in time } (T_s)}_{\text{the D/A pulse } g} \;\Longleftrightarrow\; \text{rect in frequency } (1/T_s = 122.88\text{ MHz}). $$
> The scales settle any remaining doubt: $1/T_s$ is $N_f = 4096$ times wider than $1/T_u$, so the whole of
> Figure 2a — indeed the whole of Figure 3b — lives inside the flat top of $|G(f)|$. They are not two
> competing descriptions of one axis; one is the fine structure that sits deep inside the other's passband.

![Four-panel textbook figure of spatial multiplexing. Panel a shows the array factor of an eight-element half-wavelength array steered simultaneously towards three users at different angles, each main lobe pointing at its own user, with a dashed arrow marking side-lobe leakage from beam 1 that lands on UE 3 and becomes one off-diagonal entry of H-effective. Panel b shows the K by K effective channel matrix H-effective equal to H Hermitian W, its shaded diagonal carrying the wanted signal and its off-diagonal entries the multiuser interference, with the per-user SINR expression and the sum-rate formula below it. Panel c shows two nearly parallel user channel vectors separated by a small angle, with the sum and difference patterns marked as the eigenvectors of A equal to H Hermitian H and eigenvalues one plus and one minus the magnitude of the correlation rho. Panel d plots the array-gain loss, ten log ten of one minus rho squared in decibels, against the correlation magnitude, marking minus 7 dB at rho equal to 0.9 and minus 17 dB at rho equal to 0.99.](figures/mumimo_spatial_geometry.svg)

Figure 4 is the one to keep in mind for the rest of Topic 25. Panel (a) is the physical meaning of a column
of $W$; panel (b) is the matrix this section keeps returning to, with the SINR and sum-rate built directly
from it; and panels (c)–(d) are the failure mode that C.2 spends its whole length on — two users whose
channels nearly coincide, the difference pattern that radiates almost nothing, and the array gain thrown away
if you insist on nulling anyway.

Stare at the middle term of the per-user form. The gNB **cannot** switch a beam off for one user. The only defence is to choose
the beams so that $\mathbf{h}_j^{H}\mathbf{w}_k\approx 0$ for every $j\neq k$ — each beam must land in a
**null** (blind spot) at every *other* user. Doing that requires knowing the users' channel **directions
precisely and relative to one another**. A reconstruction with small element-wise error but a *smeared
relative geometry* places the nulls wrong and every user drowns in interference. Element-wise NMSE does not
protect that geometry. These losses do.

---

#### B. `_antenna_freq_torch` (l.80) — the domain bridge

The net works in a compressed *angle–delay* representation (good for convolutions); precoding physically
happens in *antenna–frequency*. This function converts between them, and it is the torch mirror of
`beamforming_eval.to_antenna_freq`, so the loss is scored in the SAME domain the MU-MIMO eval uses. Every
transform is **unitary** (a lossless rotation), so it changes representation, never information.

- `Hc = torch.complex(csi[:,0], csi[:,1])` (l.84) — the tensor's 2 channels are real and imaginary parts;
  glue them into one complex tensor $(B,N_c,N_t)$.
- `reshape(B, n_rows, n_cols, Nt)` + `ifft2(dim=(1,2), norm="ortho")` (l.87–88) — the $N_c=64$ "angle" axis is
  really the $8\times8$ antenna panel flattened. Reshape it back to $8\times8$ and apply an **inverse 2-D
  DFT** to undo the forward angular DFT the data-feed applied → back to *physical antennas*. `norm="ortho"`
  is what makes the DFT unitary (energy-preserving).
- `torch.fft.fft(Hc, dim=2, norm="ortho")` (l.90) — an FFT along the delay axis converts *delay* → *frequency*
  (subcarriers). Output $(B,\,n_\text{ant}{=}N_c,\,N_f{=}N_t)$: for each of the 64 antennas, the channel at
  each frequency. That is the $\mathbf{h}$ of §A.1, per subcarrier.

---

#### C. `_rzf_sumrate_torch` (l.93) — build the beams from $\hat H$, score them through $H_\text{true}$

Inputs `Htrue, Hhat: (G, Nt, K)` — $G$ independent co-scheduled cells, each with $K$ users' channels as
columns (§A.3). Output: `(G,)`, one sum-rate per cell.

**C.1 — Zero-forcing, derived rather than quoted.** Collect all user–beam inner products into one $K\times K$
table, the **effective channel**:

$$ H_{\text{eff}} = H^{H}W, \qquad [H_{\text{eff}}]_{jk} = \mathbf{h}_j^{H}\mathbf{w}_k = \text{"how much of beam $k$ lands on user $j$"} $$

(rule A.0: rows of $H^H$ are users, columns of $W$ are beams). It carries an $H$ because it *is* a channel —
the true channel seen through the precoder, i.e. the end-to-end transmit-symbol-to-received-symbol gain — and
because $G$ already denotes the number of co-scheduled groups; in the code it is `Heff` (l.107).

Restating §A.3's goal in one line: the
**diagonal** (user hearing its own beam) should be large, the **off-diagonal** (leakage) should be zero — i.e.
we want $H^HW$ to be *diagonal*. Solving that for $W$ is a "divide by $H^H$" problem, and dividing by a matrix
is what an inverse does. The solution (a *pseudo*-inverse, since $H^H$ is $K\times64$, not square) is

$$ W_{\text{ZF}} = H\bigl(H^{H}H\bigr)^{-1} \qquad\Longrightarrow\qquad H^{H}W_{\text{ZF}} = H^{H}H\bigl(H^{H}H\bigr)^{-1} = I . $$

Perfectly diagonal: every user hears its own beam at strength 1 and every other beam at **exactly 0**. The
interference has been *forced* to zero — hence **zero-forcing**. Two things worth noticing: $H^HH$ is only
$K\times K$ (e.g. $4\times4$), so the inverse is cheap; and its entries
$[H^HH]_{jk}=\mathbf{h}_j^{H}\mathbf{h}_k$ are the pairwise **similarities between users' channels** — this
matrix quite literally *is* "the inter-user geometry" the thesis keeps saying MSE fails to preserve.

**C.2 — Why the "R" (regularized), l.101–104.** Zero-forcing has a failure mode: if two users lie in nearly
the same direction ($\mathbf{h}_1\approx\mathbf{h}_2$), two columns of $H$ are nearly identical, $H^HH$ is
nearly **singular**, and its inverse **explodes**. The fix is to add a small positive amount to the diagonal
before inverting:

$$ \boxed{\;W = \hat{H}\Bigl(\hat{H}^{H}\hat{H} + \tfrac{K}{\text{snr}}I\Bigr)^{-1}\;} \qquad \mu \triangleq \tfrac{K}{\text{snr}} $$

matching `HhH = Hhat.conj().transpose(-1,-2) @ Hhat` (l.103) and `W = Hhat @ inv(HhH + reg*eyeK)` (l.104),
with `reg = K/snr_lin + eps` (l.101; `eps=1e-6` is only numerical hygiene so $\mu$ is never exactly 0). The
RZF literature usually writes this regularizer as $\lambda$; here it is $\mu$, because the argument below
turns on how it interacts with the **eigenvalues** $\lambda_1,\dots,\lambda_K$ of $A$, and the two must stay
visually distinct. The four questions this raises are answered in C.2.1–C.2.4.

**Perspective before the machinery.** C.2.0–C.2.1 are a long stretch of linear algebra, so it is worth
saying up front what all of it buys, because it is *one term in one line of code*: the `reg` inside
`inv(HhH + reg*eyeK)` (l.104). The logic runs:

1. The precoder needs a matrix inverse (C.1). Sometimes that inverse does not exist, and near those cases it
   is enormous.
2. "Sometimes enormous" is too vague to act on. We need a single number measuring *how close to broken* a
   given channel matrix is — and that number is the smallest **eigenvalue** of $A = \hat H^{H}\hat H$.
   Everything below (Hermitian, PSD, spectral theorem, $A^{-1} = U\Lambda^{-1}U^{H}$) is the machinery that
   makes "the inverse blows up like $1/\lambda_K$" a precise statement rather than a slogan.
3. With that in hand, the fix and its guarantee are one line each: adding $\mu I$ moves every $\lambda_i$ to
   $\lambda_i + \mu$, so the worst case drops from $1/\lambda_K$ (unbounded, dictated by the channel) to
   $1/\mu$ (bounded, dictated by us). **`reg` is a floor under the smallest eigenvalue** — that is the entire
   practical content.

The reason this matters beyond numerical hygiene, and the reason it earns this much space in a thesis about
*losses*: $A$ is the table of pairwise similarities between users' channels (§C.1), so **its eigenvalues are
the inter-user geometry**, and a small eigenvalue means the users are nearly indistinguishable from the
array's point of view. That is the precise form of the thesis's recurring claim that NMSE is a poor proxy for
sum-rate. NMSE measures the *size* of the reconstruction error; the precoder cares about whether that error
landed on a small eigenvalue. A reconstruction can be excellent in NMSE and still corrupt exactly the
direction the inverse is most sensitive to — which is why §4c has to score reconstructions *through* a
precoder instead of by distance. Three facts carry the rest of the section: eigenvalues of $A$ measure how
distinguishable the users are; inverting takes reciprocals, so the small ones dominate; $\mu$ puts a floor
under them.

**C.2.0 — Why $A \triangleq \hat H^{H}\hat H$ is Hermitian and positive semi-definite, and why you should
care.** Both properties are *free* — they hold for any matrix of the form $M^{H}M$ — and together they are
what license everything in C.2.1.

*Hermitian* means the matrix equals its own conjugate transpose, $A^{H} = A$ (the complex version of
"symmetric"). The proof is one line, using $(XY)^{H} = Y^{H}X^{H}$ and $(X^{H})^{H} = X$:

$$ A^{H} = \bigl(\hat H^{H}\hat H\bigr)^{H} = \hat H^{H}\bigl(\hat H^{H}\bigr)^{H} = \hat H^{H}\hat H = A . $$

Concretely, entry $(j,k)$ is $\hat{\mathbf{h}}_j^{H}\hat{\mathbf{h}}_k$ and entry $(k,j)$ is
$\hat{\mathbf{h}}_k^{H}\hat{\mathbf{h}}_j$ — the same number conjugated, since swapping the order of an inner
product conjugates it. **Meaning:** $A$ is a table of pairwise user-channel similarities (§C.1), and
"how similar is user $j$ to user $k$" is inherently the same question as "how similar is $k$ to $j$". The
symmetry of the physics *is* the Hermitian property.

*Positive semi-definite (PSD)* means $\mathbf{a}^{H}A\mathbf{a} \ge 0$ for every vector
$\mathbf{a} \in \mathbb{C}^{K}$. Again one line:

$$ \mathbf{a}^{H}A\mathbf{a} = \mathbf{a}^{H}\hat H^{H}\hat H\mathbf{a} = \bigl(\hat H\mathbf{a}\bigr)^{H}\bigl(\hat H\mathbf{a}\bigr) = \bigl\lVert \hat H\mathbf{a}\bigr\rVert^{2} \;\ge\; 0 . $$

*Why $\mathbf{a}$ has exactly $K$ complex entries.* Two reasons, one formal and one physical. Formally, the
dimension is forced by the shapes: $\hat H$ is $N_t \times K$ (one column per user, §A.3), so in
$\hat H\mathbf{a}$ the vector $\mathbf{a}$ must have as many entries as $\hat H$ has columns — $K$ — and the
product then lives in $\mathbb{C}^{N_t}$, one entry per antenna. Equivalently $A$ is $K\times K$, so
$\mathbf{a}^{H}A\mathbf{a}$ only parses for $\mathbf{a}\in\mathbb{C}^{K}$. Physically, $\mathbf{a}$ is
**one complex weight per user** — how hard, and with what phase, you drive each user's beam — so

$$ \hat H\mathbf{a} \;=\; \sum_{k=1}^{K} a_k\,\hat{\mathbf{h}}_k $$

is a weighted mix of the $K$ user channels. **There are no data symbols anywhere in this expression, and
that is deliberate** — the quadratic form is a *probe*, not the transmit chain. We are asking a
what-if question about the matrix ("if the array were driven with pattern $\mathbf{a}$, how much energy would
come out?") in order to learn something about $A$; we are not describing what the base station actually sends
in a given symbol period. The real transmission is $\mathbf{x} = W\mathbf{s}$ of §A.3, where the
symbol vector $\mathbf{s}$ carries the users' data.

The two do connect, though, and the connection is worth seeing because it makes $A$'s eigenvalues physical
rather than abstract. Substitute the RZF precoder into the real transmit equation and regroup the product:

$$ \mathbf{x} \;=\; W\mathbf{s} \;=\; \underbrace{\hat H\bigl(A + \mu I\bigr)^{-1}}_{W}\mathbf{s} \;=\; \hat H\underbrace{\Bigl[\bigl(A+\mu I\bigr)^{-1}\mathbf{s}\Bigr]}_{\displaystyle \mathbf{a}} . $$

So the physically transmitted vector **is** of the form $\hat H\mathbf{a}$ after all, with the per-user
weights $\mathbf{a} = (A+\mu I)^{-1}\mathbf{s}$: the data symbols first pass through the inverse, which
converts "what each user should *receive*" into "how each user's beam should be *driven*", and only then get
mixed into antenna space by $\hat H$. This is exactly where the eigenvalue story becomes concrete — if
$\mathbf{s}$ happens to point along a near-null eigenvector $\mathbf{u}_K$, the inverse multiplies it by
$1/(\lambda_K + \mu)$, and the drive levels $\mathbf{a}$ become huge. Letting $\mathbf{a}$ range over *all*
of $\mathbb{C}^{K}$ in the PSD definition is what lets us bound that behaviour once and for all, for every
possible data symbol, instead of one $\mathbf{s}$ at a time.

The weights are complex because the entries of $\hat H$ are complex: a
channel coefficient carries an amplitude *and* a phase, and phase is what decides whether two users'
contributions add up or cancel. Restricting $\mathbf{a}$ to real numbers would exclude exactly the
anti-phase combinations that produce the near-cancellations this whole section is about. Note the two
different spaces in play, which is the usual source of confusion: $\mathbf{a}$ lives in **user space**
($\mathbb{C}^{K}$, one entry per co-scheduled user), while $\hat H\mathbf{a}$ lives in **antenna space**
($\mathbb{C}^{N_t} = \mathbb{C}^{64}$, one entry per array element). $A$ maps user space to user space, which
is why all its eigenvectors — including the $\mathbf{u}_i$ later — are recipes over *users*, not over
antennas.

**Meaning:** $\mathbf{a}$ is a set of per-user weights, $\hat H\mathbf{a}$ is the resulting transmitted
antenna vector, and $\mathbf{a}^{H}A\mathbf{a}$ is its **energy** — which obviously cannot be negative. The
"semi" (allowing $=0$) matters: the quadratic form hits exactly zero when $\hat H\mathbf{a} = \mathbf{0}$,
i.e. when some combination of users' channels cancels out completely — which is precisely the degenerate,
linearly-dependent case that makes $A$ singular. **So "PSD but not strictly positive definite" is the
mathematical name for the failure mode of C.2.1.**

Three consequences we rely on:

**1. A full eigendecomposition exists**, $A = U\Lambda U^{H}$ with $U$ unitary and
$\Lambda = \operatorname{diag}(\lambda_1,\dots,\lambda_K)$. Not every matrix can be diagonalized; Hermitian
ones always can, with mutually orthogonal eigenvectors. This is what makes the "inverting a matrix inverts
its eigenvalues" argument valid at all.

Realness and non-negativity are usually quoted together, but they come from different places: **Hermitian ⇒
real eigenvalues + an orthonormal eigenbasis (the spectral theorem); Hermitian *and* PSD ⇒ additionally
$\lambda_i \ge 0$.** The box separates the two.

> **📐 THEORY BOX — where realness and non-negativity actually come from.** *Standard linear algebra; both
> claims have one-line proofs and the first supplies an identity reused throughout C.2.*
>
> **The spectral theorem (Hermitian case)** states: if $A^{H}=A$ then there exist a unitary $U$ ($U^{H}U=I$)
> and a **real** diagonal $\Lambda$ with $A = U\Lambda U^{H}$. So *realness of the eigenvalues is indeed part
> of the spectral theorem's statement*, together with the existence of an orthonormal eigenbasis. Realness
> also has a short proof of its own. Start from the definition of an eigenpair, $A\mathbf{v} =
> \lambda\mathbf{v}$ with $\mathbf{v} \ne \mathbf{0}$; we may take $\lVert\mathbf{v}\rVert = 1$ without loss
> of generality, because if $\mathbf{v}$ is an eigenvector so is $\mathbf{v}/\lVert\mathbf{v}\rVert$ with the
> *same* $\lambda$ (scaling both sides of $A\mathbf{v}=\lambda\mathbf{v}$ by a constant changes nothing).
>
> The trick is to **turn the vector equation into a scalar equation** by multiplying both sides on the left
> by the row vector $\mathbf{v}^{H}$:
> $$ \mathbf{v}^{H}A\mathbf{v} \;=\; \mathbf{v}^{H}\bigl(\lambda\mathbf{v}\bigr) \;=\; \lambda\,\bigl(\mathbf{v}^{H}\mathbf{v}\bigr) \;=\; \lambda\,\lVert\mathbf{v}\rVert^{2} \;=\; \lambda . $$
> Three small facts are used, in order: $\lambda$ is a scalar so it slides out of the product; the inner
> product of a vector with itself is its squared norm, $\mathbf{v}^{H}\mathbf{v} = \sum_i \lvert v_i\rvert^{2}
> = \lVert\mathbf{v}\rVert^{2}$ (§A.0); and that squared norm is $1$ by the normalization. **So
> $\mathbf{v}^{H}A\mathbf{v}$ is not an approximation of the eigenvalue — for a unit eigenvector it equals it
> exactly**, and this identity is the workhorse used again just below and in consequence 2. (Had we not
> normalized, the same computation would give the *Rayleigh quotient*
> $\lambda = \mathbf{v}^{H}A\mathbf{v}/\mathbf{v}^{H}\mathbf{v}$; normalizing just clears the denominator.)
>
> Realness now follows by conjugate-transposing that scalar. Since $\mathbf{v}^{H}A\mathbf{v}$ is a
> $1\times1$ matrix, its conjugate transpose is just its complex conjugate, and $(XYZ)^{H} = Z^{H}Y^{H}X^{H}$
> gives
> $$ \lambda^{*} = \bigl(\mathbf{v}^{H}A\mathbf{v}\bigr)^{H} = \mathbf{v}^{H}A^{H}\mathbf{v} = \mathbf{v}^{H}A\mathbf{v} = \lambda, $$
> the third equality being Hermitian symmetry $A^{H} = A$. A number equal to its own conjugate has zero
> imaginary part, so $\lambda$ is real.
>
> **Non-negativity is *not* part of the spectral theorem** — it is the extra content of PSD. It follows in
> one line from the definition: with $A\mathbf{v}=\lambda\mathbf{v}$, $\lVert\mathbf{v}\rVert = 1$,
> $$ 0 \;\le\; \mathbf{v}^{H}A\mathbf{v} \;=\; \mathbf{v}^{H}(\lambda\mathbf{v}) \;=\; \lambda\lVert\mathbf{v}\rVert^{2} \;=\; \lambda , $$
> the first inequality being PSD applied to the particular vector $\mathbf{v}$.

**2. The eigenvalues are real and non-negative**, so they can be ordered
$\lambda_1 \ge \dots \ge \lambda_K \ge 0$ and "the smallest one going to zero" is a meaningful statement.

*Why $\lambda_i$ has units of energy, seen mathematically.* Recall the PSD line above: for **any**
$\mathbf{a}$, the quadratic form is a transmitted energy,
$\mathbf{a}^{H}A\mathbf{a} = \lVert\hat H\mathbf{a}\rVert^{2}$. Now evaluate it at the $i$-th unit
eigenvector $\mathbf{u}_i$ ($A\mathbf{u}_i = \lambda_i\mathbf{u}_i$, $\lVert\mathbf{u}_i\rVert = 1$):

$$ \bigl\lVert \hat H\mathbf{u}_i \bigr\rVert^{2} \;=\; \mathbf{u}_i^{H}A\mathbf{u}_i \;=\; \mathbf{u}_i^{H}\lambda_i\mathbf{u}_i \;=\; \lambda_i\lVert\mathbf{u}_i\rVert^{2} \;=\; \lambda_i . $$

Read that right-to-left: **$\lambda_i$ literally *is* the squared norm — the energy — of the antenna vector
$\hat H\mathbf{u}_i$ that the array would emit if you drove the $K$ users with the weight pattern
$\mathbf{u}_i$.** That is the whole content of the claim, and it also fixes the units: $\mathbf{u}_i$ is
dimensionless (unit norm), so $\lambda_i$ carries the units of $\lVert\hat H\mathbf{a}\rVert^2$, i.e. energy.

Two more words on that sentence. "**Combination of users**": $\mathbf{a} \in \mathbb{C}^{K}$ assigns one
complex weight per user, so $\hat H\mathbf{a} = \sum_k a_k\hat{\mathbf{h}}_k$ is a *linear combination of the
users' channel vectors*; $\mathbf{u}_i$ is one particular such recipe. "**Orthogonal**": the spectral theorem
gives $\mathbf{u}_i^{H}\mathbf{u}_j = 0$ for $i\ne j$, so the $K$ recipes are mutually orthogonal — they form
a complete, non-redundant set of independent ways to excite the group. Together: the eigendecomposition
splits the users into $K$ independent "virtual directions", and $\lambda_i$ says how much energy comes out of
direction $i$ per unit of drive. **Small $\lambda_i$ = a recipe in which the users' channels nearly cancel**
($\hat H\mathbf{u}_i \approx \mathbf{0}$): you push hard and almost nothing radiates. That is exactly the
direction the ZF inverse then multiplies by $1/\lambda_i$, and hence the explosion of C.2.1.

**3. $A + \mu I$ is strictly positive definite for any $\mu>0$**, so the regularized inverse in l.104
**can never fail** — the formal guarantee behind "the cliff is gone". Adding $\mu I$ leaves the eigenvectors
alone and lifts every eigenvalue to $\lambda_i + \mu \ge \mu > 0$, and a matrix with no zero eigenvalue is
invertible.

> **📐 THEORY BOX — why the shift works: eigenvalues of $A+\mu I$, and positive definite ⇒ invertible.**
> *Two textbook proofs, plus the determinant version of the same statement.*
>
> *Why the eigenvalues of $A + \mu I$ are $\lambda_i + \mu$.* Adding a multiple of the identity leaves every
> eigenvector untouched and simply shifts every eigenvalue. Take any eigenpair of $A$ and apply the new
> matrix to the same vector, using $I\mathbf{u}_i = \mathbf{u}_i$:
> $$ (A + \mu I)\,\mathbf{u}_i \;=\; A\mathbf{u}_i + \mu\,\mathbf{u}_i \;=\; \lambda_i\mathbf{u}_i + \mu\,\mathbf{u}_i \;=\; (\lambda_i + \mu)\,\mathbf{u}_i . $$
> That is the *definition* of "$\mathbf{u}_i$ is an eigenvector of $A + \mu I$ with eigenvalue
> $\lambda_i + \mu$". Since the $K$ vectors $\mathbf{u}_i$ are linearly independent (orthonormal), these are
> *all* $K$ eigenvalues, not just some of them. Equivalently in matrix form:
> $A + \mu I = U\Lambda U^{H} + \mu UU^{H} = U(\Lambda + \mu I)U^{H}$, which is again a diagonalization, with
> diagonal entries $\lambda_i + \mu$. Because $\lambda_i \ge 0$ and $\mu > 0$, every one of them satisfies
> $\lambda_i + \mu \ge \mu > 0$ — **strictly** positive.
>
> *Why a strictly positive-definite matrix is always invertible.* A square matrix fails to be invertible
> exactly when some non-zero vector is sent to zero (a non-trivial null space, equivalently a zero
> eigenvalue). Suppose $B$ is positive definite, i.e. $\mathbf{a}^{H}B\mathbf{a} > 0$ for all
> $\mathbf{a}\ne\mathbf{0}$, and suppose $B\mathbf{a} = \mathbf{0}$ for some $\mathbf{a}\ne\mathbf{0}$. Then
> $\mathbf{a}^{H}B\mathbf{a} = \mathbf{a}^{H}\mathbf{0} = 0$, contradicting the strict inequality. So no such
> $\mathbf{a}$ exists, the null space is trivial, and $B$ is invertible.
>
> In eigenvalue language the same fact reads
> $$ \det\bigl(A+\mu I\bigr) \;=\; \prod_{i=1}^{K}\bigl(\lambda_i+\mu\bigr) \;\ge\; \mu^{K} \;>\; 0, $$
> and a non-zero determinant is invertibility. Each piece:
>
> - **The determinant is the product of the eigenvalues.** Take determinants of the diagonalization
>   $A + \mu I = U(\Lambda+\mu I)U^{H}$ and use $\det(XY) = \det X\,\det Y$ together with
>   $\det U^{H} = (\det U)^{*}$ and $\lvert\det U\rvert = 1$ for unitary $U$ (which follows from
>   $\det(U^{H}U) = \det I = 1$):
>   $$ \det(A+\mu I) = \det U\,\det(\Lambda+\mu I)\,\det U^{H} = \lvert\det U\rvert^{2}\det(\Lambda+\mu I) = \det(\Lambda+\mu I). $$
>   The rotations cancel, leaving a **diagonal** matrix whose determinant is simply the product of its
>   diagonal entries — and those entries are the $\lambda_i + \mu$ established just above. (More generally,
>   for any square matrix $\det = \prod_i\lambda_i$ counted with multiplicity; the diagonalization just makes
>   it visible.)
> - **The product is at least $\mu^{K}$.** Every factor obeys $\lambda_i + \mu \ge \mu$, because
>   $\lambda_i \ge 0$ by PSD. All factors are positive, so multiplying $K$ such inequalities preserves the
>   direction: $\prod_i(\lambda_i+\mu) \ge \prod_i \mu = \mu^{K}$. (Positivity matters — multiplying
>   inequalities together is only valid for non-negative quantities, and PSD is exactly what supplies it.)
> - **$\mu^{K} > 0$** since $\mu > 0$, so the determinant can never reach zero, whatever the channel does.

Contrast with plain ZF, where $A$ is only PSD — $\lambda_K = 0$ is *allowed*, so one factor of the product
vanishes, $\det A = 0$, and the inverse genuinely does not exist. Note this determinant argument only
certifies that the inverse *exists*; it says nothing about how large it is. That is the separate job of the
norm bound $\lVert(A+\mu I)^{-1}\rVert_2 \le 1/\mu$ in C.2.1 — existence and boundedness are two different
guarantees, and RZF needs both.

**C.2.1 — What "explodes" means, and why, in one line of eigenvalues.** $A = \hat H^{H}\hat H$ is
Hermitian and positive semi-definite (C.2.0), so it has an eigendecomposition $A = U\Lambda U^{H}$ with real
eigenvalues $\lambda_1 \ge \dots \ge \lambda_K \ge 0$ and $U$ unitary. Inverting a matrix inverts its
eigenvalues while leaving its eigenvectors alone:

$$ A^{-1} = U\,\Lambda^{-1}U^{H}, \qquad \Lambda^{-1} = \operatorname{diag}\Bigl(\tfrac{1}{\lambda_1},\dots,\tfrac{1}{\lambda_K}\Bigr) . $$

*Where that comes from.* Verifying it is easier than deriving it: an inverse is *defined* by "the matrix that
multiplies back to $I$", so it is enough to multiply the two candidates together and watch everything cancel,
using unitarity of $U$ ($U^{H}U = UU^{H} = I$) and associativity:

$$ \bigl(U\Lambda U^{H}\bigr)\bigl(U\Lambda^{-1}U^{H}\bigr) = U\Lambda\underbrace{\bigl(U^{H}U\bigr)}_{=\,I}\Lambda^{-1}U^{H} = U\underbrace{\Lambda\Lambda^{-1}}_{=\,I}U^{H} = UU^{H} = I . $$

Since it works from both sides, $U\Lambda^{-1}U^{H}$ *is* $A^{-1}$. And inverting the diagonal $\Lambda$ is
trivial — a diagonal matrix just scales each coordinate independently by $\lambda_i$, so undoing it means
dividing each coordinate by $\lambda_i$, i.e. $\Lambda^{-1} = \operatorname{diag}(1/\lambda_i)$. This is the
only step where anything can go wrong, and it is exactly where the failure lives: if some $\lambda_i = 0$
that entry has no reciprocal and $A^{-1}$ does not exist.

*What it means.* A matrix only really shows its meaning when it acts on something, so apply $A^{-1}$ to an
arbitrary vector $\mathbf{a}$ and keep the three factors separate instead of multiplying them out:

$$ A^{-1}\mathbf{a} \;=\; U\,\Lambda^{-1}\,U^{H}\mathbf{a} \;=\; U\Bigl(\Lambda^{-1}\bigl(U^{H}\mathbf{a}\bigr)\Bigr) . $$

Matrix–vector products are evaluated **right to left** — the factor nearest $\mathbf{a}$ acts first — so this
one chain of three factors is three successive operations on $\mathbf{a}$:

1. $U^{H}\mathbf{a}$ — **rotate into the eigenbasis**: express $\mathbf{a}$ in the coordinate system of the
   orthonormal eigenvectors $\mathbf{u}_1,\dots,\mathbf{u}_K$, the $K$ independent "virtual user
   combinations" of C.2.0. Entry $i$ of the result is $\mathbf{u}_i^{H}\mathbf{a}$, how much of $\mathbf{a}$
   points along $\mathbf{u}_i$.
2. $\Lambda^{-1}$ — **rescale each of those coordinates independently**, coordinate $i$ by $1/\lambda_i$. In
   this basis the matrix is not a matrix at all, just $K$ separate divisions.
3. $U$ — **rotate back** to the original antenna/user coordinates.

So $A$ stretches direction $i$ by $\lambda_i$ and $A^{-1}$ must undo that by shrinking it by the same factor,
which means multiplying by $1/\lambda_i$. The eigenvectors are unchanged by inversion (a rotation and its
undo appear on both sides); **only the eigenvalues are transformed, and they are transformed by reciprocal**.
That single fact is what turns a small $\lambda_K$ into a huge $1/\lambda_K$, and it is also what makes the
regularizer's effect so easy to read off later: adding $\mu I$ changes step 2 from $1/\lambda_i$ to
$1/(\lambda_i + \mu)$ and touches nothing else.

"Nearly singular" means the smallest eigenvalue $\lambda_K \to 0$. Then $1/\lambda_K \to \infty$, so
$\lVert A^{-1}\rVert \to \infty$ and therefore $\lVert W\rVert_F \to \infty$: **"explodes" = the precoder
entries grow without bound**, i.e. the formula asks for arbitrarily large transmit weights. The standard
measure of how close to the cliff you are is the **condition number**
$\kappa(A) = \lambda_1/\lambda_K \to \infty$.

*Concrete two-user case.* Let both channels be unit-norm with correlation
$\rho = \mathbf{h}_1^{H}\mathbf{h}_2$. Then

$$ A = \begin{pmatrix} 1 & \rho \\ \rho^{*} & 1\end{pmatrix}, \qquad
\lambda_{1,2} = 1 \pm \lvert\rho\rvert, \qquad
A^{-1} = \frac{1}{1-\lvert\rho\rvert^{2}}\begin{pmatrix}1 & -\rho \\ -\rho^{*} & 1\end{pmatrix} . $$

*The matrix.* Just write out the four entries of $A = H^{H}H$ using $[A]_{jk} = \mathbf{h}_j^{H}\mathbf{h}_k$
(§C.1). The diagonal is $\mathbf{h}_1^{H}\mathbf{h}_1 = \lVert\mathbf{h}_1\rVert^{2} = 1$ and likewise for
user 2 (that is the unit-norm assumption). The off-diagonal is the correlation itself,
$[A]_{12} = \mathbf{h}_1^{H}\mathbf{h}_2 = \rho$, and $[A]_{21} = \mathbf{h}_2^{H}\mathbf{h}_1 = \rho^{*}$ —
the conjugate, which is the Hermitian symmetry of C.2.0 made concrete. Note $\lvert\rho\rvert \le 1$ by
Cauchy–Schwarz, with $\lvert\rho\rvert = 1$ exactly when the two channels are the same direction.

*The eigenvalues.* For any $2\times2$ matrix the two eigenvalues satisfy
$\lambda_1 + \lambda_2 = \operatorname{tr}A$ and $\lambda_1\lambda_2 = \det A$. Here
$\operatorname{tr}A = 1 + 1 = 2$ and $\det A = 1\cdot1 - \rho\rho^{*} = 1 - \lvert\rho\rvert^{2}$ (using
$\rho\rho^{*} = \lvert\rho\rvert^{2}$). Two numbers summing to $2$ and multiplying to
$1 - \lvert\rho\rvert^{2}$ are $1 \pm \lvert\rho\rvert$, since
$(1+\lvert\rho\rvert)(1-\lvert\rho\rvert) = 1 - \lvert\rho\rvert^{2}$. Sanity-check against C.2.0: both are
real and non-negative, as they must be. Their meaning is physical — writing $\rho = \lvert\rho\rvert
e^{\,\mathrm{j}\phi}$, the two eigenvectors are the **sum and difference** patterns
$\propto (1, \pm e^{-\mathrm{j}\phi})^{\!\top}$, i.e. driving the two users in phase or in anti-phase. In
phase the channels reinforce and radiate energy $1+\lvert\rho\rvert$; in anti-phase they cancel and radiate
only $1-\lvert\rho\rvert$, which $\to 0$ as the users align. That near-null difference pattern *is* the
$\lambda_K \to 0$ direction of the general argument.

*The inverse.* Use the standard $2\times2$ formula, "swap the diagonal, negate the off-diagonal, divide by
the determinant":

$$ \begin{pmatrix} a & b \\ c & d\end{pmatrix}^{-1} = \frac{1}{ad-bc}\begin{pmatrix} d & -b \\ -c & a\end{pmatrix}
\quad\Longrightarrow\quad
A^{-1} = \frac{1}{1-\lvert\rho\rvert^{2}}\begin{pmatrix}1 & -\rho \\ -\rho^{*} & 1\end{pmatrix} . $$

The prefactor is $1/\det A = 1/(\lambda_1\lambda_2)$, and every eigenvalue-based statement above is visible
in it directly: the divergence as $\lvert\rho\rvert \to 1$ is the determinant going to zero, which is the
small eigenvalue $1-\lvert\rho\rvert$ going to zero. Consistently with C.2.1, $A^{-1}$ has the same
eigenvectors (sum/difference patterns) and the reciprocal eigenvalues $1/(1\pm\lvert\rho\rvert)$; the
explosive one is $1/(1-\lvert\rho\rvert)$.

As the users align ($\lvert\rho\rvert\to1$) the factor $1/(1-\lvert\rho\rvert^{2})$ diverges. At
$\lvert\rho\rvert = 0.99$ it is already $\approx 50$; at $0.999$, $\approx 500$.

*Why that is bad even though the code normalizes the power anyway.* This is the subtle part, and it is
where the physical cost actually shows up. Because l.105–106 rescale $W$ to a **fixed** power budget
(C.3), the transmitter never literally emits infinite power. Instead the huge unnormalized $W$ is divided by
its own huge norm — and that shrinks *everything*, including the wanted diagonal of $H_{\text{eff}}$. For the
two-user case the useful received amplitude after normalization scales like
$\sqrt{1-\lvert\rho\rvert^{2}}$, so the desired **signal power is attenuated by the factor
$(1-\lvert\rho\rvert^{2})$**. At $\lvert\rho\rvert=0.99$ that is a $1-0.98 = 0.02$ factor, i.e. **−17 dB of
array gain thrown away** to buy a perfect null nobody needed. The interference is indeed zero, but the users
are now noise-limited and the sum-rate collapses. That is the real meaning of "you burn your power budget on
self-destruction".

*What the regularizer does to this.* Adding $\mu I$ shifts every eigenvalue up before inversion:

$$ (A + \mu I)^{-1} = U\operatorname{diag}\Bigl(\tfrac{1}{\lambda_1+\mu},\dots,\tfrac{1}{\lambda_K+\mu}\Bigr)U^{H}
\quad\Longrightarrow\quad \bigl\lVert (A+\mu I)^{-1}\bigr\rVert_2 \;=\; \frac{1}{\lambda_K+\mu} \;\le\; \frac{1}{\mu} . $$

Both halves are recycled from what is already established. The **left equality** is just consequence 3 of
C.2.0 fed into the inversion rule of C.2.1: $A + \mu I = U(\Lambda + \mu I)U^{H}$ is an eigendecomposition
with the *same* eigenvectors $U$ and eigenvalues $\lambda_i + \mu$, and inverting such a decomposition means
taking reciprocals of those eigenvalues — hence $1/(\lambda_i+\mu)$ in the middle factor, and nothing else in
the expression changes. Compared to the unregularized $1/\lambda_i$ of C.2.1, every division has had its
denominator pushed up by $\mu$; that is the whole intervention.

The **right-hand side** reads off how large the result can get, using the fact that for a Hermitian $B$ the
spectral norm — the worst stretching factor over all unit vectors — is simply its largest eigenvalue in
magnitude.

> **📐 THEORY BOX — the spectral norm of a Hermitian matrix is $\max_i\lvert\lambda_i\rvert$.** *Standard
> result; the proof is the three-stage eigenbasis picture of C.2.1 read quantitatively.* The norm is
> *defined* as $\lVert B\rVert_2 \triangleq \max_{\lVert\mathbf{x}\rVert = 1}\lVert B\mathbf{x}\rVert$.
> Expand any unit $\mathbf{x}$ in the orthonormal eigenbasis, $\mathbf{x} = \sum_i c_i\mathbf{u}_i$ with
> $c_i = \mathbf{u}_i^{H}\mathbf{x}$; orthonormality (Parseval) gives
> $\sum_i \lvert c_i\rvert^{2} = \lVert\mathbf{x}\rVert^{2} = 1$. Applying $B$ scales each coordinate by its
> own eigenvalue, $B\mathbf{x} = \sum_i \lambda_i c_i\mathbf{u}_i$, and measuring the result — again by
> orthonormality, so there are no cross terms — gives
> $$ \lVert B\mathbf{x}\rVert^{2} = \sum_i \lvert\lambda_i\rvert^{2}\lvert c_i\rvert^{2} \;\le\; \bigl(\max_i \lvert\lambda_i\rvert\bigr)^{2}\underbrace{\sum_i \lvert c_i\rvert^{2}}_{=\,1} = \bigl(\max_i \lvert\lambda_i\rvert\bigr)^{2}. $$
> So no unit vector can be stretched by more than $\max_i\lvert\lambda_i\rvert$ — the norm is at most that.
> It is also at least that, because the bound is *attained*: choose $\mathbf{x} = \mathbf{u}_{i^\star}$, the
> eigenvector of the largest eigenvalue, and then $\lVert B\mathbf{x}\rVert = \lvert\lambda_{i^\star}\rvert$
> exactly. Bounded above by it and reaching it ⇒ equal to it. Intuitively: a Hermitian matrix does nothing
> but scale $K$ orthogonal directions independently, so the most it can ever do to a vector is what it does
> to its most-stretched direction. (Hermitian-ness is what makes this clean — for a general matrix the
> eigenvectors need not be orthogonal and $\lVert B\rVert_2$ is the largest *singular* value instead, which
> can exceed the largest eigenvalue.)

Here $B = (A+\mu I)^{-1}$, whose eigenvalues are the $1/(\lambda_i+\mu)$, and a reciprocal is
largest where the denominator is smallest, i.e. at the smallest $\lambda_i$, namely $\lambda_K$. So the worst
stretch is exactly $1/(\lambda_K+\mu)$. Now use $\lambda_K \ge 0$ (PSD, C.2.0): the denominator is at least
$\mu$, so the whole thing is at most $1/\mu$. The inequality is written with $\le$ rather than $=$ precisely
because $\lambda_K$ is unknown and channel-dependent — $1/\mu$ is the **guarantee that holds for every
possible channel**, including the worst one.

That guarantee is the point. In C.2.1 the corresponding quantity was $1/\lambda_K$, with $\lambda_K$ free to
approach $0$ and the bound therefore infinite. The regularizer replaces an unbounded quantity with one capped
by a number **we choose**, so the inverse is now **bounded by $1/\mu$ no matter how aligned the users are** —
the cliff is gone. Large
eigenvalues are almost unaffected ($\lambda_1 + \mu \approx \lambda_1$ when $\lambda_1 \gg \mu$), so
regularization only damps the near-null directions, which are exactly the ones that were costing all the
power.

**C.2.2 — Why $K$ in the numerator.** Write the constraint properly. The gNB has a **total** power budget
$P$ shared by all $K$ streams, the data symbols are unit-power and uncorrelated
($\mathbb{E}[\mathbf{s}\mathbf{s}^{H}] = I$), and each user's noise has power $\sigma^{2}$. The optimal
regularizer (C.2.3) is

$$ \mu = \frac{K\sigma^{2}}{P} = \frac{\sigma^{2}}{P/K} = \frac{1}{\text{SNR per stream}} . $$

So $\mu$ is **the reciprocal of the per-user SNR**, and the $K$ appears purely because the budget is
*split $K$ ways*: with $K$ co-scheduled users each stream only gets $P/K$ of the power, so each stream's own
SNR is $K$ times worse than the total-power SNR. Doubling the number of users halves each one's power and so
doubles the regularization — you can afford *less* aggressive nulling. In this code the convention is
$\sigma^{2}=1$ and $P = \texttt{snr\_lin}$ (C.3), which gives exactly `reg = K / snr_lin` (l.101).

**C.2.3 — Which theorem says this is optimal (and how strong the claim is).** "SINR" is indeed
signal-to-interference-plus-noise ratio (§C.5). Two results, and it is worth being precise about what each
one actually proves:

- **Exactly MSE-optimal (transmit Wiener filter).** Choose $W$ to minimize the expected error between what
  the users receive and the symbols intended for them, $\min_W \mathbb{E}\lVert \mathbf{s} - H^{H}W\mathbf{s} - \mathbf{n}\rVert^{2}$
  subject to $\lVert W\rVert_F^{2}\le P$. This is a convex quadratic problem; setting the gradient to zero
  (with the power constraint's Lagrange multiplier) gives, **exactly**,

  $$ W_{\text{MMSE}} \;\propto\; \Bigl(HH^{H} + \tfrac{K\sigma^{2}}{P}I\Bigr)^{-1}H \;=\; H\Bigl(H^{H}H + \tfrac{K\sigma^{2}}{P}I\Bigr)^{-1}, $$

  the second equality by the **push-through identity** $(AB+\mu I)^{-1}A = A(BA+\mu I)^{-1}$. That
  identity is also why the code can invert the cheap $K\times K$ matrix instead of the $64\times64$ one — the
  two forms are algebraically identical. (Joham, Utschick & Nossek, *Linear transmit processing in MIMO
  communications systems*, IEEE Trans. Sig. Proc. 2005.)
- **SINR-optimal asymptotically.** Peel, Hochwald & Swindlehurst (*A vector-perturbation technique for
  near-capacity multiantenna multiuser communication — Part I*, IEEE Trans. Commun. 2005) derived
  $\mu = K\sigma^{2}/P$ as the value maximizing the **expected SINR**, exactly in the large-system limit
  ($N_t, K \to \infty$ at fixed ratio) and very accurately for finite sizes. For a *finite* $K$ the truly
  SINR-maximizing $\mu$ can differ slightly and has no closed form, so the honest statement is:
  **$\mu = K/\text{snr}$ is exactly the MMSE solution and the standard, asymptotically SINR-optimal
  choice — not a finite-$K$ optimality theorem.** Since this is a *training loss*, that is more than
  sufficient: it must be a fixed, sane, differentiable precoder, not the last 0.1% of SINR. Cross-ref
  [[code-vs-literature-audit]] (the RZF-vs-Peel-2005 verification).

The same result appears at textbook level in Proakis & Salehi, *Digital Communications* (5th ed.), §16.4-1,
which models exactly this system as $\mathbf{y} = HA_T\mathbf{s} + \boldsymbol{\eta}$ and gives the MMSE
precoder as Eq. (16.4-5),

$$ A_T = \alpha H^{H}\bigl(HH^{H} + \beta I\bigr)^{-1}, \qquad \beta = K/P, $$

with $\alpha$ the power-normalizing scale factor — our $\mu$ is their $\beta$, our C.3 rescaling is their
$\alpha$, and the push-through identity is what turns their $HH^{H}$ ($64\times64$) into the code's
$\hat H^{H}\hat H$ ($K\times K$). Two useful details from that section: it attributes the ill-conditioning
explicitly to "the large disparity between the smallest and largest eigenvalues of $(H^{H}H)^{-1}$" — the
condition number of C.2.1 — and its Figure 16.4-3 shows the resulting sum capacity of plain ZF *saturating*
with $K$ while the MMSE/regularized precoder keeps growing. Note their convention places users in the **rows**
of $H$ ($K\times N_t$), the transpose of ours, which is why the Hermitians sit on the other factor.

**C.2.4 — Why low SNR reduces the formula to $\hat H$, mathematically.** Low SNR means
$\mu = K/\text{snr} \to \infty$, so $\mu$ dominates $A = \hat H^{H}\hat H$. Factor $\mu$ out and
expand in a **Neumann series** (the matrix version of $\frac{1}{1+x} = 1 - x + x^{2}-\dots$, convergent
whenever $\lVert A\rVert_2/\mu < 1$):

$$ (A + \mu I)^{-1} = \frac{1}{\mu}\Bigl(I + \tfrac{A}{\mu}\Bigr)^{-1}
= \frac{1}{\mu}\Bigl(I - \tfrac{A}{\mu} + \tfrac{A^{2}}{\mu^{2}} - \dots\Bigr)
\;\xrightarrow[\mu\to\infty]{}\; \frac{1}{\mu}I . $$

Therefore

$$ W = \hat H (A+\mu I)^{-1} \;\longrightarrow\; \tfrac{1}{\mu}\hat H \;\propto\; \hat H, $$

and the scalar $1/\mu$ is then **completely erased by the power normalization** of C.3 (which divides by
$\lVert W\rVert_F$), leaving $W \propto \hat H$ exactly. Column $k$ of that is $\mathbf{w}_k \propto
\hat{\mathbf{h}}_k$ — precisely the matched filter of §A.2, "aim each beam straight at its own user and
ignore the others". The interpretation is physically right: when noise swamps everything, spending power to
null a neighbour is wasted; just maximize your own received power. At the other extreme $\mu \to 0$ the
expression returns to $W_{\text{ZF}} = \hat H(\hat H^{H}\hat H)^{-1}$ of C.1. **RZF is a one-parameter family
that interpolates between the two classical precoders, with $\mu$ set by the noise level.**

**C.3 — Power normalization, l.105–106.** `pw = (W.abs()**2).sum(dim=(1,2), keepdim=True) + 1e-12`, then
`W = W * torch.sqrt(snr_lin / pw)`:

$$ \widetilde{W} \;=\; W\,\sqrt{\frac{\text{snr}}{\lVert W\rVert_F^{2}}}
\qquad\Longrightarrow\qquad
\bigl\lVert \widetilde{W}\bigr\rVert_F^{2} \;=\; \frac{\text{snr}}{\lVert W\rVert_F^{2}}\,\bigl\lVert W\bigr\rVert_F^{2} \;=\; \text{snr}. $$

*Why $\lVert W\rVert_F^{2}$ is the transmitted power.* The array physically emits $\mathbf{x} = W\mathbf{s}$
(§A.3), so the average radiated power is

$$ \mathbb{E}\bigl[\lVert\mathbf{x}\rVert^{2}\bigr]
= \mathbb{E}\bigl[\mathbf{s}^{H}W^{H}W\mathbf{s}\bigr]
= \operatorname{tr}\!\bigl(W^{H}W\,\mathbb{E}[\mathbf{s}\mathbf{s}^{H}]\bigr)
= \operatorname{tr}\bigl(W^{H}W\bigr)
= \sum_{i,k}\lvert W_{ik}\rvert^{2}
= \lVert W\rVert_F^{2}, $$

using $\mathbb{E}[\mathbf{s}\mathbf{s}^{H}] = I$ (unit-power, uncorrelated symbols) and the cyclic property
of the trace. So the squared Frobenius norm **is** the average transmit power, exactly — not an analogy.

*Why rescale to `snr` specifically.* The code fixes the noise power at $\sigma^{2}=1$ (it is the `+1.0` in
the SINR denominator, l.110). With that convention, setting the total transmit power to $P=\texttt{snr\_lin}$
makes the transmit-power-to-noise-power ratio literally equal `snr_lin`, so the `snr_db` argument means what
its name says. Fixing $P$ is also what makes the whole comparison **well-posed**: SINR is *not* invariant to
scaling $W$ (numerator and interference both scale by $c^{2}$ while the noise stays at 1), so without pinning
the power there is no defined operating point — you could make the rate arbitrarily large by turning up $c$.

*Why this matters for the loss specifically.* Normalization makes the score **invariant to the overall scale
of the reconstruction**: if the decoder outputs $c\hat H$ instead of $\hat H$, the precoder direction is
unchanged and the rescaling removes $c$, so $\mathcal{L}_{\text{rate}}$ is identical. A reconstruction
therefore cannot "win" by hallucinating a louder channel — it can only win by getting the **geometry**
right, which is exactly what the loss is meant to measure (§C.4). It also puts $\hat R$ and
$R_{\text{perfect}}$ (§D.4) under the same power budget, so the ratio between them is a fair one.

**C.4 — The one line that turns physics into a loss, l.104 vs l.107.** The precoder is built from `Hhat`, but
the effective channel is formed with `Htrue`:

$$ H_{\text{eff}} = H_{\text{true}}^{H}\,W(\hat{H}) \qquad\texttt{Heff = Htrue.conj().transpose(-1,-2) @ W} $$

This mirrors reality exactly: the UE measures its channel, compresses it, sends the codeword up; the gNB
decodes $\hat H$ and **has nothing else to build beams from** — but the waves then propagate through the real
channel. Consequently:

- if $\hat H = H_{\text{true}}$, then $H_{\text{eff}} = I$ — diagonal, zero leakage;
- if $\hat H \neq H_{\text{true}}$, the cancellation was computed for the *wrong* geometry, so the
  off-diagonals **do not vanish**.

Residual off-diagonal energy is therefore a direct physical measurement of *how wrong the inter-user geometry
of the reconstruction is* — the docstring's "residual inter-user leakage is exactly the geometry error MSE
fails to control".

**C.5 — From leakage to bits, l.108–111.**

$$ \text{sig}_k = \bigl\lvert[H_{\text{eff}}]_{kk}\bigr\rvert^{2}, \qquad
\text{interf}_k = \sum_{j}\bigl\lvert[H_{\text{eff}}]_{kj}\bigr\rvert^{2} - \text{sig}_k, \qquad
\text{sinr}_k = \frac{\text{sig}_k}{\text{interf}_k + 1}, $$

$$ R = \sum_{k=1}^{K}\log_2\bigl(1+\text{sinr}_k\bigr) \quad [\text{bits/s/Hz}] . $$

Squared magnitude = **power**. The code takes the whole row sum and subtracts the diagonal (l.109) — cheaper
than masking, same result. The $+1$ in the denominator **is the noise power** (fixed to 1 in C.3), so the
denominator is "everything that is not your wanted signal": other users' leakage plus thermal noise.
$\log_2(1+\text{SINR})$ is **Shannon capacity** — the maximum bits per second per Hertz transmittable with
arbitrarily small error at that SINR. It is a log because doubling the bits requires *squaring* the SINR
(brutal diminishing returns): SINR $=1$ (0 dB) → 1 bit/s/Hz, SINR $=1023$ (30 dB) → 10 bits/s/Hz. Summing over
users gives the cell's total throughput, the **sum-rate** — the number an operator actually cares about and
the KPI the whole §4c comparison is judged on. Every operation here (inverse, `abs`, `log2`, division) is
differentiable, which is what lets this be a training loss at all.

**C.6 — Worked micro-example ($K=2$).** Suppose after normalization the effective channel is

$$ H_{\text{eff}} = \begin{pmatrix}3&0\\0&3\end{pmatrix}\ \text{(perfect recon)} \qquad\text{vs}\qquad
   H_{\text{eff}}' = \begin{pmatrix}3&1\\1&3\end{pmatrix}\ \text{(imperfect)} . $$

Perfect: $\text{sig}=9$, $\text{interf}=0$, $\text{sinr}=9$, rate $=\log_2 10=3.32$ per user, $R=6.64$.
Imperfect: $\text{sig}=9$, $\text{interf}=1$, $\text{sinr}=4.5$, rate $=\log_2 5.5=2.46$, $R=4.91$.
A leakage amplitude of 1 against a signal of 3 (about 11% of the power) costs **26% of the throughput** —
and the *wanted* signal was never touched; all the damage came from the off-diagonal. That asymmetry is
precisely why a loss that only tracks element-wise error under-weights the thing that actually hurts.

---

#### D. `mu_mimo_rate_loss` (l.114) — wrapping the physics into a trainable number

Four practical problems stand between "we can compute a sum-rate" and "we can train on it"; each one maps to
a few lines of the function.

**D.1 — The model doesn't output antenna-domain channels.** → `af_hat/af_true = _antenna_freq_torch(...)`
(l.127–128), i.e. §B. Unitary, so nothing is created or destroyed; the loss is simply moved to where
precoding is physical.

**D.2 — Sum-rate needs $K$ *co-scheduled* users, but a training batch is just $B$ unrelated samples.** →
*invent* the cells (l.130–134): `G = B // K`, reshape to `(G, K, Nt, Nf)` — chop the batch into groups of $K$
and declare each group a cell being served simultaneously. This is legitimate because the samples are i.i.d.
draws from the same scene, which is exactly what a random user drop *is*. And because the dataloader
shuffles, **the groupings differ every epoch**, so the model must make *every* reconstruction geometrically
faithful rather than tuning to one fixed set of neighbours. `if G < 1: return 0` (l.131–132) guards a batch
smaller than $K$. `snr_lin = 10**(snr_db/10)` (l.135) converts dB to a linear ratio (dB is a log scale;
20 dB $=100\times$).

**D.3 — Cost.** A matrix inverse per subcarrier per group per step is expensive, and neighbouring subcarriers
are strongly correlated anyway (coherence bandwidth). → `for f in range(0, Nf, sc_stride)` with
`sc_stride=8` (l.137) scores every 8th subcarrier: an unbiased, 8× cheaper estimate. `transpose(1,2)`
(l.138–139) rearranges each slice from $(G,K,N_t)$ into the $(G,N_t,K)$ users-as-columns layout §A.3 requires.

**D.4 — A rate is not a loss.** Rates are maximized, unbounded, and scene-dependent (a rich-scattering group
supports far more bits than a blocked one), so a raw $-R$ objective would be dominated by whichever groups
happen to be easy. → normalize against **that group's own ceiling** (l.140–142):

$$ R_{\text{perfect}} = \texttt{\_rzf\_sumrate\_torch(Ht, Ht)}\texttt{.detach()}, \qquad
\mathcal{L}_{\text{rate}} = \Bigl\langle\bigl(1 - \hat R/R_{\text{perfect}}\bigr)^{+}\Bigr\rangle \in [0,1] . $$

- $R_{\text{perfect}}$ feeds the **true** channel in as its own CSI — the best any precoder could do with this
  geometry. It measures the *difficulty of the group*, not the quality of the model.
- `.detach()` cuts it out of the computation graph: a *constant target*, so gradients flow only through
  $\hat R$. Without it the optimizer could cheat by lowering the ceiling.
- The ratio makes the score **relative** — "you achieved 87% of what was achievable here" is comparable
  across easy and hard groups, so every group contributes usefully to the gradient.
- `.clamp(min=0)` kills the rare negative gap (a reconstruction can occasionally get *lucky* and beat the
  ceiling via favourable regularization); we don't want to reward noise.
- The result is dimensionless and in $[0,1]$ — the **same scale as NMSE**, which is what lets it be summed
  into the joint objective sensibly (mechanism #2, Topic 24).

`torch.stack(gaps).mean()` (l.143) averages over the sampled subcarriers. `loss.backward()` then propagates
"this beam was mis-aimed" back through the decoder, the codeword, and into the encoder's weights.

**D.5 — Rationale and result.** Park et al. (arXiv 2605.08628): an MSE/NMSE objective yields "centroid-like"
reconstructions that collapse the inter-user geometry RZF nulling depends on, so a faithful eType-II codebook
(orthogonal beams by construction) can match or beat MSE-DL on sum-rate. **Result: NEGATIVE.** This loss
shrank the **train** sum-rate gap ~$20\times$ — the machinery works and is differentiable end-to-end — but
the **test** gap stayed $\approx$ MSE. The interpretation: the bottleneck is not the objective but the
**architecture**. Given a compressed codeword, many distinct true channels are consistent with it; a
deterministic decoder must emit *one* answer, and the rate-optimal single answer is still a centroid sitting
between the plausible geometries. Averaging directions is exactly what destroys null placement. No
reweighting of the loss can make a point estimate represent a posterior — you need a decoder that can express
uncertainty. Cross-ref [[matched-overhead-classical-vs-dl]] and Topic 45.

---

#### E. `sgcs_loss` (l.146) — the direction-only cousin

§A.2 established that precoding only ever uses the channel's **direction**, never its magnitude. SGCS scores
exactly that and nothing else. It is the TR 38.843 §6.2.1 intermediate KPI, so optimizing it directly *is*
the Option-1b objective.

- `af_h/af_t = _antenna_freq_torch(...)`, then `a = af_t.transpose(1,2)`, `b = af_h.transpose(1,2)`
  (l.159–162) — reshape to $(B, N_f, n_\text{ant})$ so each row is one subcarrier's spatial vector.
  (`sc_stride>1` subsamples subcarriers, l.163–164.)
- `ip = (a.conj()*b).sum(-1)` (l.165) — the inner product $\mathbf{a}^{H}\mathbf{b}$ per subcarrier.
- `num = ip.real**2 + ip.imag**2` (l.166) — $\lvert\mathbf{a}^{H}\mathbf{b}\rvert^{2}$. Real/imag kept
  explicit for stable autograd.
- `den = (|a|^2).sum(-1) * (|b|^2).sum(-1) + eps` (l.167) — $\lVert\mathbf{a}\rVert^{2}\lVert\mathbf{b}\rVert^{2}$.
- `return 1.0 - (num/den).mean()` (l.168):

$$ \text{SGCS} = \frac{\lvert\mathbf{a}^{H}\mathbf{b}\rvert^{2}}{\lVert\mathbf{a}\rVert^{2}\lVert\mathbf{b}\rVert^{2}}, \qquad \mathcal{L}_{\text{sgcs}} = 1 - \overline{\text{SGCS}} \in [0,1] . $$

SGCS is the **squared cosine of the angle** between the true and reconstructed spatial vectors: 1 = perfectly
aligned aim, 0 = perpendicular (completely wrong aim). Dividing by both norms makes it **scale- and
phase-invariant**, so it scores *only* the precoding DIRECTION RZF actually uses and ignores the
full-channel magnitude NMSE chases. Pairs naturally with `csi_repr="precoding"` (Topic 12) for the faithful
Option-1b autoencoder; it also works on the explicit target (= a precoding-aware loss on Option 2b).

**Result:** SGCS-as-loss is the wrong lever (negative everywhere). The subtle but important distinction the
thesis draws: the **representation** switch (Option-1b precoding target) *did* lift the 5%-cell-edge SE — the
**loss** switch did not.


### Charting / contrastive (loc-embedding regularizers, both NULL at scale)
**`charting_loss(emb, xy_norm)`** — makes the loc-embedding's pairwise geometry match physical space:
$d_e = \text{pdist}(\text{emb})$, $d_x = \text{pdist}(\text{xy\_norm})$, each scale-normalized to unit mean (so only RELATIVE distances
matter -> compatible with the regression head, no tunable margin), then $\text{mse\_loss}(d_e, d_x)$. Aims to make the
representation EXTRAPOLATE off the training grid (attacks the geographic-generalization gap from
[[identifiability-diagnostic]]).

**`triplet_charting_loss(emb, xy_norm, margin)`** — batch-hard alternative: for each anchor, its spatially
NEAREST batch member (positive) must be closer in unit-norm embedding space than the hardest FAR negative (a
spatially-far but embedding-close member = the off-grid confuser that breaks generalization). Spends the
gradient on LOCAL structure (unlike global distance-matching, dominated by easy far pairs). **Both charting
losses helped at 10k but VANISHED at 100k** — the MSE regression already learns a near-floor map from 84k
samples (confirms the identifiability diagnostic: the lever is new information, not a cleverer loss).

---

## Topic 26 — `UncertaintyWeighting` + how the losses are assembled per step

### `UncertaintyWeighting` (Kendall et al., homoscedastic task weighting)
```python
self.log_var = nn.Parameter(torch.zeros(n_tasks))     # learned s_i = log variance per task
```
$$\text{total} = \sum_i \left[\, \tfrac{1}{2} e^{-s_i} L_i + \tfrac{1}{2} s_i \,\right]$$
Instead of a hand-tuned $\lambda$, the model LEARNS the recon-vs-loc balance. $\tfrac{1}{2}e^{-s_i} L_i$ weights each
task by its PRECISION (inverse variance): a noisier/harder task gets a larger $s_i$ -> smaller weight. The
$+\tfrac{1}{2}s_i$ regularizer stops it from cheating by sending all $s_i \to +\infty$ (which would zero every weight).
So the weighting self-adjusts each step, no $\lambda$ sweep. `weights()` reports $e^{-0.5 s_i}$ (the
effective per-task weight) for logging. Its 2 log-vars are added to the optimizer's params (Topic 24 step 5).

### Loss assembly in the training step (the subtle part)
1. **`l_rec`** = `sgcs_loss(...)` if `recon_loss="sgcs"` else `nmse_per_sample(...).mean()`.
2. **`l_loc` (+ `l_sigma`)** by `loc_loss`:
   - `mse` -> `l_loc = F.mse_loss(xy, target)` (point estimate).
   - `nll` -> `l_loc = gaussian_nll(xy, logvar, target)` (COUPLED: mean+sigma share the head).
   - `nll_decoupled` -> `l_loc = F.mse_loss(xy, target)` AND `l_sigma = gaussian_nll(xy.detach(), logvar,
     target)` (the KEEPER: MSE balances recon<->loc; sigma fit on a DETACHED mean so it can't reshape the rep).
3. **Combine** by task / curriculum / weighting:
   - `task="recon"` -> `l_rec`; `task="loc"` -> `l_loc`.
   - staged P1 -> `l_rec`; staged P2 -> `l_loc`.
   - joint but NOT `loc_on` (warm-up) -> `l_rec`.
   - joint + `weighting="uncertainty"` -> `uw([l_rec, l_loc])`; else fixed -> $\lambda_{\text{rec}}\, l_{\text{rec}} + l_{\text{loc}}$.
4. **Auxiliary terms added OUTSIDE the uncertainty weighting** (this is the important design choice):
   - `+ loc_sigma_weight * l_sigma` (only when `loc_on`) — trains ONLY the detached logvar head, zero effect
     on the recon<->loc balance. THIS is the gradient isolation that makes the calibrated sigma "free"
     (Topic 18's rule: the sigma-NLL term must stay outside the weighting, or recon collapses).
   - `+ loc_contrast_weight * l_con` (charting/triplet) — auxiliary spatial regularizer.
   - `+ beam_loss_weight * l_beam` (MU-MIMO sum-rate) — skipped in staged P2 (encoder/decoder frozen).

### Curriculum (the warm-up gate)
`loc_on = do_loc and (task != "joint" or epoch >= warmup_epochs)`. For the JOINT task, Head B is OFF for the
first `warmup_epochs` (default 15): the encoder+decoder learn a meaningful codeword FIRST, then localization
switches on over a stable representation, avoiding early loc gradients disrupting recon. Single-task `loc`
has the head on from epoch 0; staged gates by `phase >= 2`. The best-checkpoint tracker only starts once
`loc_on` (for loc tasks), so warm-up epochs don't count as "best."

---

## Topic 27 — Denoising + SNR models (`add_awgn`, `linkbudget_snr_db`) + external prior

### `add_awgn(ch, snr_db)` — the denoising-AE noise injection
Adds complex AWGN to `(B,2,Nc,Nt)` at a target SNR. $\text{sig\_p}$ = mean per-complex-element signal power per
sample; $\text{noise\_var} = \text{sig\_p} / \text{snr\_lin} / 2$ (the $/2$ splits noise power over the real+imag components);
returns $\text{ch} + \text{randn}\cdot\sqrt{\text{noise\_var}}$. `snr_db` is flexible:
- **scalar** -> fixed SNR (e.g. eval at `snr_val`);
- **(min,max) tuple** -> sampled per-sample uniformly (SNR-ROBUST training, `snr_train=(0,20)`);
- **(B,) tensor** -> an explicit per-sample SNR (from the link-budget model).
Noise is computed from each sample's ACTUAL signal power, so the realized SNR is exact per sample. Recall
the AE is DENOISING: this noise hits the encoder INPUT, but the recon TARGET stays the clean `ch`.

### `linkbudget_snr_db` / `_snr_from_batch` — physical per-UE SNR
The subtle, thesis-relevant one. Because the stored channels keep ABSOLUTE path gain (`normalize_cfr=False`),
each UE's Frobenius norm carries its true path gain — but per-sample normalization (Topic 10) then hides it,
imposing a UNIFORM SNR on every UE. This restores the physical spread: the channel power gain is
$10\log_{10}\lVert H\rVert^2 = 20\,\text{log\_mag}$, so against a fixed noise floor
$$\text{SNR}_i(\text{dB}) = \text{offset\_db} + 20\,\text{log\_mag}_i \qquad (\text{clamped to snr\_clip, default } [-10, 40])$$
(`log_mag` recovered by de-standardizing the batch `mag` side-info). Effect: near/LOS UEs are clean, far/
indoor UEs are noisy = a realistic urban-macro operating point. **`offset_db` is set two ways** (in
`train_multitask`): PHYSICAL ($\text{tx\_power\_dbm} - \text{noise\_floor}$, with `noise_floor` auto $= -174 + 10\log_{10}(\text{BW}) + \text{noise\_figure}$) to quote a real radio point; or MEDIAN-ANCHOR (default: $\text{offset} = \text{snr\_median\_db} - \text{median}(20\,\text{log\_mag}_{\text{train}})$) to pin the train-median UE to a chosen SNR using only Sionna's RELATIVE gains.
`snr_model="uniform"` vs `"linkbudget"` selects flat-vs-physical SNR.

### The calibration block in `train_multitask` (lines 456–478), line by line
This is where the `snr_cal` recipe above is actually built. It runs ONLY under `snr_model="linkbudget"`.

- **456** `snr_cal = None` — initialize the calibration record to nothing; it stays `None` in `uniform` mode
  and is otherwise populated with a dict describing exactly how per-UE SNR was computed. It is RETURNED from
  `train_multitask` so the calibration is reproducible and auditable.
- **457** `if snr_model == "linkbudget":` — gate the whole block; in `uniform` mode it is skipped entirely and
  noise is later drawn from a flat range instead.
- **458** `assert use_magnitude, ...` — safety guard: the physical SNR needs each UE's channel power gain,
  carried by the stored log-magnitude side-info (`mag`). If `use_magnitude=False` that side-info was never
  loaded, so the assertion stops the run early with a clear message.
- **459** `raw_tr = tr.mag[tr.indices] * tr.mag_std + tr.mag_mean` — recover the ORIGINAL log-magnitude for the
  training UEs. Inside the feed `mag` is stored standardized (zero-mean/unit-var) for stable training; this
  line inverts that standardization. `tr.indices` selects only the training split. Result: $\log_{10}\lVert H\rVert$
  per training UE, in physical units.
- **460** `gain_db_tr = 20.0 * raw_tr` — convert to channel power gain in dB, using
  $20\log_{10}\lVert H\rVert = 10\log_{10}\lVert H\rVert^2$. This is the per-UE $\text{gain}_i$ (path loss +
  antenna gains + 64-element array gain all folded in).
- **461** `if tx_power_dbm is not None:` — select the anchoring mode: PHYSICAL if a real transmit power was
  supplied (462–467), else MEDIAN anchor (468–470).
- **462** `if noise_floor_dbm is None:` — within the physical branch, compute the noise floor from first
  principles only if it was not passed explicitly.
- **463–464** open `meta.json`, read `bandwidth` — the thermal floor depends on bandwidth, so read the
  dataset's TRUE bandwidth (Hz) from its sidecar rather than hard-coding it.
- **465** `noise_floor_dbm = -174.0 + 10.0 * np.log10(bw) + noise_figure_db` — the standard thermal-noise-floor
  formula in dBm: $-174$ dBm/Hz (kT density at room temperature) $+\,10\log_{10}(\text{BW})$ (spread over the
  band) $+\,\text{NF}$ (receiver noise figure, default $7$ dB).
- **466** `offset_db = float(tx_power_dbm - noise_floor_dbm)` — bundle the two per-UE-INDEPENDENT level terms
  of $\text{SNR}_i = P_{\text{tx}} + \text{gain}_i - \text{NoiseFloor}$ into one offset, so any UE's SNR is
  simply $\text{offset\_db} + \text{gain}_i$.
- **467** `anchor = f"physical P_tx=... Nfloor=..."` — human-readable label recording that the physical anchor
  was used, with its numbers, for logging/audit.
- **468** `else:` — the MEDIAN anchor (the default), taken when no `tx_power_dbm` is given.
- **469** `offset_db = float(snr_median_db - np.median(gain_db_tr))` — solve for the offset that places the
  MEDIAN training UE exactly at `snr_median_db` (from $\text{snr\_median\_db} = \text{offset\_db} + \text{median}(\text{gain}_i)$).
  The physical SPREAD between UEs still comes entirely from the real $\text{gain}_i$; only the overall level is
  calibrated.
- **470** `anchor = f"median UE->...dB (implied Nfloor-P_tx=...)"` — label for the median-anchor case;
  $-\text{offset\_db}$ is the IMPLIED $\text{NoiseFloor}-P_{\text{tx}}$, shown for transparency.
- **471–472** build the `snr_cal` dict — package everything needed to reproduce per-UE SNR at eval/test time:
  the standardization constants (`mag_mean`, `mag_std`), `offset_db`, `snr_clip`, and the `anchor` label.
- **473** `if verbose:` — the remainder is DIAGNOSTIC ONLY; it does not affect training.
- **474** `s = np.clip(offset_db + gain_db_tr, snr_clip[0], snr_clip[1])` — compute the realized per-UE training
  SNR distribution and clamp to `snr_clip` (default $[-10,40]$ dB) to keep extreme shadowed / near-LOS UEs in a
  sane range. **Why this line sits inside `if verbose`:** `s` exists SOLELY to feed the summary print on
  475–478 — it is never consumed by training. The SNR values that actually noise the batches are recomputed
  per-batch from `snr_cal` (using each batch's own `mag`), not from `s`. So when `verbose=False`, computing `s`
  over the whole training array would be wasted work with no consumer; guarding it under `verbose` skips that
  cost. It is a pure diagnostic, correctly scoped to the branch that uses it.
- **475–478** print the SNR summary (p10 / median / p90 / min / max + clip range) — lets you sanity-check that
  the median really landed on `snr_median_db` and that the tails match a realistic urban-macro spread (long
  lower tail, short upper tail).

### `_make_external_prior(xy, sigma_norm, lo, hi, generator)` — the noisy-GPS prior
For the `external_prior` experiment: builds `[x, y, conf=1]` from the GROUND-TRUTH normalized `xy` plus
Gaussian noise of per-coord std $\text{sigma\_norm} = \text{gps\_sigma\_m} / \text{span\_m}$ (so the perturbation is `gps_sigma_m`
METERS), clamped to the coord range. `conf=1` flags "prior present"; the network learns how much to trust it
at the trained sigma. `generator!=None` -> reproducible noise (used at eval so the reported MAE is stable).
This is the INDEPENDENT side-info the `_forward_external_prior` path (Topic 21) fuses in — a simulated coarse
GPS fix, not something derived from the codeword.

---

## Topic 28 — Staged (FLnet) schedule + `evaluate` (CDF metrics) + best-checkpoint save

### The staged 3-phase schedule (`training_schedule="staged"`, FLnet / Guo et al. TWC 2024)
An alternative to joint-with-warmup, designed to avoid CONFLICTING-UPDATE negative transfer (joint-from-
scratch gradients fight):
- **P1** (`epoch < p2_start`): train encoder+decoder on RECON only -> a stable codeword.
- **P2** (`< p3_start`): FREEZE encoder+decoder, train the loc head on the frozen codeword (same LR) -> loc
  fits without disturbing recon.
- **P3**: unfreeze ALL, joint fine-tune at `lr * staged_ft_lr_factor` (gentle) -> reconcile the two.
`staged_splits=(0.4,0.2,0.4)` = epoch fractions per phase; `p2_start = round(0.4*epochs)`, etc.
**`_phase_setup(phase)`** implements the freezing: reset all `requires_grad=True`, then for P2 set
`encoder`/`decoder` params `requires_grad=False` and build a fresh `AdamW` over just the loc-head params;
P3 optimizes everything (+ uncertainty-weighting params) at the reduced LR; P1 optimizes encoder+decoder.
The epoch loop rebuilds the optimizer whenever the phase changes and sets `loc_on = phase >= 2`. (Default
`"joint"` = the single-step warm-up path instead.)

### `evaluate` (@torch.no_grad) — the reported metrics
Per batch: apply the eval noise (per-UE `snr_cal`, or scalar `snr_db`, or clean), forward, then:
- **recon:** `nmse_per_sample(out.csi, ch)` — scored against the CLEAN `ch` even under eval noise (denoising).
- **loc:** always on the predicted MEAN `out["xy"]`, de-normalized to METERS via `denorm_xy(feed bounds)`;
  `errs = ||pred - true||` per UE (horizontal position error, m).
- optional: $\text{sigma\_m} = e^{0.5\,\text{logvar}}\cdot\text{span\_m}$ (probabilistic head, meters).
Aggregates into: $\text{nmse\_db} = 10\log_{10}(\overline{\text{NMSE}})$, `loc_mae_m`, and the **CDF percentiles `loc_p50/67/80/90_m`**
— the TR 38.857/38.843 sec 6.4.1 positioning KPI (horizontal-error CDF at {50,67,80}% + the 90% baseline),
NOT just the mean. $\text{span\_m} = (\text{xy\_max} - \text{xy\_min})/(hi-lo)$ converts normalized sigma to meters.

### Best-checkpoint selection + config persistence
`best_key = "loc_mae_m"` if localizing else `"nmse_db"`. Each epoch, `improved = track and val[best_key] <
best[best_key]` (where `track` waits for `loc_on`, so warm-up epochs don't win). On improvement it saves
`{"model": state_dict, "epoch", "cfg": {...}}` — the `cfg` being the FULL training configuration (Topic 24's
persistence: the authoritative record of how the checkpoint was made). Each epoch also prints the progress
bar and writes `*.progress.json` (checkable ETA from another process, like the data-gen sidecar). After all
epochs, a final TEST `evaluate` runs and `train_multitask` returns `{net, history, best, test, feeds,
snr_cal}`.

**That closes `multitask_train.py`** (Topics 24-27): the config surface, the denoising + NMSE + uncertainty-
weighting + curriculum machinery from the module docstring, both single-step and staged schedules, and the
38.843-aligned CDF evaluation.

=====================================================================================================
# FILE — `beamforming_baselines.py` (the classical CSI-feedback references)
=====================================================================================================

## Topic 29 — eType-II codebook + CS-OMP (the sec-4c comparison anchors)

Two NON-LEARNED CSI-feedback references, scored in the SAME single-UE MRT framework as `beamforming_eval`
($\rho$ = squared cosine similarity -> $\text{SE} = \log_2(1 + \gamma\rho)$). Both consume the UE's NOISY channel estimate
(same feedback SNR the DL encoder sees), so the fair contrast is "classical compression of a noisy estimate"
vs "DL denoise+compress". Standalone (no trained model needed); `--dl_ckpt` overlays the DL curve.

### `dft_beam_grid` — the Type-II beam codebook
An OVERSAMPLED 2D-DFT beam grid over the UPA -> `(n_ant, n_beams)` unit columns, $\text{n\_beams} = (n_{\text{rows}} o_1)(n_{\text{cols}} o_2)$ (default $o_1=o_2=4$ -> 4x oversampling per axis). Built as the Kronecker product of an
oversampled row-DFT and col-DFT. Each column is a candidate BEAM (a plane-wave steering vector); Type-II
feeds back a few of these plus coefficients. This IS the 3GPP spatial codebook.

### `etype2_reconstruct` — SIMPLIFIED Type-II (secondary)
Project each subcarrier onto the beam grid ($C = B_g^H g$), pick the $L$ strongest beams by wideband power
(common across subbands), split subcarriers into `n_sb` subbands, average + quantize (uniform amplitude +
$2^b$-PSK phase) the $L$ coeffs per subband, reconstruct $\hat{g} = \text{beams} \cdot c_q$. **DRIFT NOTE:** this is a
simplified stand-in (uniform amplitude, no FD compression). Use the FAITHFUL one below as the primary
baseline — the faithfulness materially changed the sec-4c result.

### `etype2_r16_reconstruct` — FAITHFUL Rel-16 enhanced Type-II (the sec-4c anchor)
Implements TS 38.214 5.2.2.2.5 with the ACTUAL 3GPP tables: `_AMP1` (reference amplitude p1, Table
5.2.2.2.5-2), `_AMP2` (differential p2, Table 5.2.2.2.5-3), `_PARAMCOMB` (`(L, pv, beta)` per paramCombination,
Table 5.2.2.2.5-1). Per-UE pipeline:
1. **Orthogonal-group L-beam selection** (`_ortho_groups`): among the o1*o2 ORTHONORMAL beam groups, pick the
   group + its `L` strongest beams -> `W1` (n_ant x L). (Orthonormal beams = the geometry-preserving property.)
2. **Per-subband beam coefficients** $C$ ($L \times N_3$), $N_3$ = # frequency-domain units.
3. **Frequency-domain DFT-basis compression**: $C_f = C\, F_{\text{dft}}$, keep the $M_v = \lceil p_v N_3\rceil$ strongest common
   DFT components -> sparse FD representation.
4. **Strongest-coeff normalization + K0 bitmap**: keep only the $K_0 = \lceil\beta L M_v\rceil$ largest coefficients.
5. **Amplitude quantization** = reference $p_1$ per beam (Table-2) $\times$ differential $p_2$ per coeff (Table-3);
   **phase** = `n_phase`-PSK. (Single-pol gNB -> the usual $2L$ polarization factor becomes $L$.)
6. **Inverse FD basis** -> per-subband precoder $\hat{g} = W_1 \hat{C}$.
`bits_per_ue` is a faithful-ISH overhead tally (rotation + beam-combination + FD selection + bitmap + k1 +
per-nonzero k2/phase). **Why it's THE anchor:** the orthonormal-beam structure preserves the inter-user
channel geometry, so at matched bits it reaches ~90% of perfect MU-MIMO sum-rate and TIES/BEATS MSE-DL —
the sec-4c headline (NMSE does not equal sum-rate; the MSE decoder's centroid recon breaks the geometry the
codebook keeps).

### `omp_complex` / `cs_reconstruct` — the CS-OMP baseline (explicit-H classical)
`cs_reconstruct`: random Gaussian measurement matrix $\Phi$ ($M \times N$), compressed feedback $y = \Phi x$ of the
VECTORIZED angular-delay channel (sparse), recovered per sample by **Orthogonal Matching Pursuit**. $M$ = the
compression dimension (set = the DL codeword dim for a matched comparison). `omp_complex(Phi, y, K)` is
textbook greedy CS: repeatedly (a) pick the atom most correlated with the current residual
($\arg\max |\Phi^H \text{res}|$), (b) least-squares fit over the active atom set, (c) update the residual — up to $K$
nonzeros. Exploits angular-delay sparsity but is NON-LEARNED and sees only the noisy estimate. **Result:**
DL clearly beats CS-OMP (the explicit-H classical baseline), especially at aggressive compression / scale /
low-rate / low feedback-SNR — the CLEAN positive for DL on the CSI side.

### Scoring plumbing
`_true_and_noisy` builds clean + noisy CSI in both angular-delay and antenna-freq domains (`add_awgn` at the
feedback SNR); baselines reconstruct from the NOISY input and are scored vs the CLEAN channel by `_score`
(wideband + per-subcarrier rho, from `beamforming_eval`). `main`/`_figure` sweep the baselines (+ optional DL
overlay) into one rho/SE table + figure. **Two-line takeaway for the thesis:** DL > CS-OMP (explicit
classical) always; DL does NOT beat the FAITHFUL eType-II on matched-overhead sum-rate — so claim the CS win,
not a codebook win.

=====================================================================================================
# FILE — `beamforming_eval.py` (single-UE MRT gain rho; the fidelity metric)
=====================================================================================================

## Topic 30 — rho (squared cosine similarity) -> spectral efficiency

The single-UE HEADLINE metric, and the scoring framework the baselines (Topic 29) plug into. For a downlink
channel $h$ and an MRT (conjugate/matched-filter) beamformer $w = \hat{h}^* / \lVert\hat{h}\rVert$ built from the RECONSTRUCTED
CSI, the beamforming gain relative to perfect CSI is the **squared cosine similarity**:
$$\rho = \frac{|h^H \hat{h}|^2}{\lVert h\rVert^2 \lVert\hat{h}\rVert^2} \in [0,1]$$
i.e. imperfect CSI scales the post-beamforming SNR by $\rho$, and
$$\text{SE}(\gamma) = \log_2(1 + \gamma\,\rho), \qquad \text{SE}_{\text{perfect}} = \log_2(1 + \gamma).$$
So $\rho$ is the bridge that turns "better reconstruction" into "higher beamforming RATE" — the standard
CsiNet-lineage fidelity metric. `rho` is scale- and global-phase-INVARIANT, which is exactly why the feed's
Frobenius+phase normalization (Topic 10) is harmless here.

### The functions
- **`cosine_sim(h, hhat)`** — wideband `rho` over the full vectorized CSI (one beamformer for the whole band).
  Because every pipeline transform is UNITARY, this angular-delay value equals the antenna-frequency one.
- **`to_antenna_freq(Hc, angular_dft, n_rows, n_cols)`** — maps angular-delay `(B,Nc,Nt)` -> antenna-frequency
  `(B,n_ant,Nf)`: invert the UPA angular DFT (`ifft2`) then FFT delay->freq. This is the SAME transform
  `mu_mimo_eval` and the precoding loss (`_antenna_freq_torch`) use — one shared domain for all beamforming
  scoring.
- **`cosine_sim_persc(h_af, g_af)`** — the physically-correct OFDM metric: one MRT beamformer PER subcarrier,
  `rho` computed per subcarrier and averaged. (Wideband is the narrowband approximation; per-subcarrier is the
  true frequency-selective value. Both are reported.)
- **`se_curve(rho, gammas_db)`** — $\mathbb{E}[\log_2(1 + \gamma\,\rho)]$ over UEs, swept across operating SNRs $\gamma$ -> the
  rate curve that makes $\rho$ interpretable as throughput.

### Model I/O + collection
- **`load_model(ckpt)`** — rebuilds `MultiTaskAE` from `ck["cfg"]` (the config-persistence payoff, Topic 24):
  the loc-head arch flags MUST match the trained head or `load_state_dict` fails. Then `eval()`.
- **`collect_rho`** — per batch: `add_awgn(ch, feedback_snr)` -> `recon = net(noisy)["csi"]` -> `rho` for
  **DL recon** and the **raw-noisy** baseline (no denoise), both wideband and per-subcarrier. The CLEAN `ch`
  is the beamforming ground truth (denoising eval).
- `main`/reporting sweep perfect / DL / raw-noisy (+ the eType-II / CS baselines that IMPORT `cosine_sim`,
  `to_antenna_freq`, `cosine_sim_persc`, `se_curve` from here) into one rho/SE table + figure.

**Why it matters:** this is the single-UE deliverable (rho ~0.86 at 100k, DL >> raw-noisy = the denoising
gain, approaching perfect); the MULTI-user generalization — where MSE-DL's centroid recon loses to eType-II —
is the RZF sum-rate in `mu_mimo_eval` (next). Same `to_antenna_freq` domain throughout, so the single-UE and
multi-user numbers are consistent.

=====================================================================================================
# FILE — `mu_mimo_eval.py` (MU-MIMO RZF sum-rate + TR 38.843 CSI KPIs; the headline)
=====================================================================================================

## Topic 31 — RZF sum-rate + SGCS/NMSE KPI stack (why eType-II ties/beats MSE-DL)

The MULTI-user deliverable and the sec-4c headline. Single-UE MRT (Topic 30) is FORGIVING of CSI error;
here the gNB co-schedules K users with a regularized zero-forcing precoder built from the RECONSTRUCTED CSI.
The catch: residual inter-user interference is set by CSI ACCURACY and does NOT vanish with power -> an
interference-limited sum-rate ceiling = the regime where the DL-vs-eType-II gap actually shows.

### `rzf_sumrate(Htrue, Hhat, snr_lin)` — the headline metric (numpy twin of the training loss)
$$W = \hat{H}\,(\hat{H}^H \hat{H} + (K/P) I)^{-1}, \quad \text{scaled to } \lVert W\rVert_F^2 = P \ \ (\text{noise} = 1)$$
$$\text{SINR}_k = \frac{|h_k^H w_k|^2}{\sum_{j\ne k} |h_k^H w_j|^2 + 1}, \qquad R = \sum_k \log_2(1 + \text{SINR}_k)$$
The precoder $W$ is built from the reconstructed $\hat{H}$ but SCORED on the TRUE $H_{\text{true}}$, so the off-diagonal
$h_k^H w_j$ terms (inter-user leakage) are exactly the geometry error. Even under PERFECT CSI the
off-diagonals are not zero: the regularizer deliberately leaves a floor, and $W \to$ ZF (exact nulling) only
as $P \to \infty$, where $\text{reg} = K/P \to 0$. That floor is the price paid for stability when two users
are nearly parallel. What imperfect CSI adds on top is leakage that scales with $P$ exactly as the wanted
signal does — so unlike the regularization floor it does NOT wash out at high power, and it is what sets the
interference-limited ceiling. $\text{reg} = K/\text{snr}$ is the MMSE/RZF regularization; users are normalized
to equal average power so the metric isolates CSI-error, not near/far imbalance. This is the identical
computation as the training-time `_rzf_sumrate_torch` (Topic 25) — the loss and the eval agree.
`sumrate_vs_snr` sweeps transmit SNR (mean over user groups + subcarriers).

### The sec-4c result this produces
At MATCHED overhead the faithful Rel-16 eType-II hits **~90% of perfect sum-rate** and **ties/beats MSE-DL**,
and it holds across feedback SNR (0-5 dB) and across K (8-64), the lead slightly WIDENING with K. Mechanism:
RZF nulling needs the inter-user channel GEOMETRY, which the MSE decoder's centroid-like reconstruction
collapses, while the codebook's orthonormal beams preserve it. So the sum-rate ranking INVERTS the NMSE
ranking (NMSE does not equal sum-rate). `--code_bits` puts DL on a fair bit budget (post-hoc codeword
quantization -> $\text{encoded\_dim}\times b$ bits) for the matched comparison.

### TR 38.843 sec 6.2.1 CSI KPI stack (`sgcs_nmse`, `per_layer_sgcs`)
- **Intermediate KPIs** = "SGCS and/or NMSE". `sgcs_nmse`: **SGCS** = squared generalized cosine similarity
  $|a^H b|^2/(\lVert a\rVert^2\lVert b\rVert^2)$ pooled over UEs+subcarriers (scale/phase-INVARIANT -> the spec's primary,
  cross-method-fair metric); **NMSE** in dB with the per-vector OPTIMAL complex scalar
  $\alpha = b^{H}a / b^{H}b$ removed — the minimiser of $\lVert a - \alpha b\rVert^{2}$, so the convention is
  $\langle a,b\rangle = b^{H}a$ (linear in the first argument) — so a method that gets the DIRECTION right at
  a different SCALE (eType-II/CS) is scored fairly.
  Rank-1 here (n_rx=1) -> a single SGCS value. `per_layer_sgcs` is the rank-R (Tier-4) per-layer version.
- **Eventual KPI shape** = per-user SE reported as **mean + cell-edge (5%-ile) + CDF**, mirroring the spec's
  "average UPT + 5%-ile UPT + CDF of UPT". **HONEST CAVEAT (in the docstring):** this is a FULL-BUFFER
  spectral-efficiency PROXY, NOT true 3GPP UPT — real UPT needs a finite-buffer FTP traffic model + scheduler
  + link-adaptation/HARQ (the link-to-system mapping in `phy_abstraction.py`, wired into the Tier-3 UPT
  harness). Worth disclosing to a reviewer.
- **Benchmark** = the faithful Rel-16 eType-II codebook + reported overhead-reduction %.

### `rank2_mu_sumrate` / `per_layer_sgcs` — Tier-4 rank>1 (infra, negative result)
The rank>1 generalization: dual-pol users (n_rx=2), per-layer precoders `V` fed back (Option-1b), an RZF
precoder over the RK reported beams, evaluated on the true channel with an MMSE receiver per user
($\text{SINR}_j = a_j^H (R_{\text{full}} - a_j a_j^H)^{-1} a_j$). Rank-2 HURTS at MU load on Munich (effectively rank-1;
2nd eigenmode ~1.5% energy) — the code path is live and transfers to richer scenes. `rank1=True` gives the
matched rank-1 baseline on the same 2-antenna users.

### Shared domain + imports
Everything runs in antenna-frequency via `to_antenna_freq` (imported from `beamforming_eval`), and the
baselines come from `beamforming_baselines` (`etype2_r16_reconstruct`, `cs_reconstruct`) — so single-UE rho,
MU-MIMO sum-rate, and the classical baselines are all scored in ONE consistent domain. `--selftest` sanity-
checks the RZF math.

**That closes the eval deliverables** (Topics 29-31): the classical anchors (eType-II/CS), the single-UE
fidelity metric (rho -> SE), and the multi-user headline (RZF sum-rate + 38.843 KPIs) that carries the sec-4c
"NMSE != sum-rate, eType-II >= MSE-DL at matched overhead" story.

=====================================================================================================
# FILE — `phy_abstraction.py` + `phy_upt.py` (the E2E application layer)
=====================================================================================================

## Topic 32 — `phy_abstraction.py`: EESM link-to-system mapping (SINR -> delivered goodput)

Closes the gap the `mu_mimo_eval` caveat named: turns the per-user post-precoding SINR that
`rzf_sumrate` already produces into an APPLICATION-visible delivered goodput (with real modulation/coding
+ BLER), the way a system-level simulator (ns-3 5G-LENA `NrEesmErrorModel`) abstracts the PHY — but as a
few lines of numpy, no simulator dependency ("PHY abstraction is a formula, not a framework"). Two stages:

**Stage 1 — EESM effective SINR** (`eesm`): combine a transport block's per-resource (subcarrier/RB) SINRs
into ONE effective SINR via 3GPP's single-beta Exponential ESM:
$$\text{SINR}_{\text{eff}} = -\beta \ln\!\left( \operatorname*{mean}_i e^{-\text{SINR}_i / \beta} \right)$$
It correctly reduces to the common value when all SINRs are equal and toward the MIN when they're spread
(a frequency-selective TB is limited by its worst resources — the two sanity bounds the self-test checks).

**Stage 2 — link adaptation** (`select_cqi` -> `bler` -> `goodput`): pick the highest CQI/MCS whose required
SINR $\le \text{SINR}_{\text{eff}}$ (from the TS 38.214 CQI table = "highest MCS with TB BLER <= 10%"), then
$$\text{goodput} = \text{SE(CQI)} \cdot (1 - \text{BLER}(\text{SINR}_{\text{eff}}, \text{CQI})) \quad [\text{bits/s/Hz}]$$
`CQI_TABLE_64QAM` = TS 38.214 Table 5.2.2.1-2 (15 rows: modulation order, code rate x1024, SE 0.1523..5.5547).
$\text{\_req\_sinr} = \text{gap}\cdot(2^{\text{SE}} - 1)$ is the per-CQI required SINR from an SINR-GAP model; `bler` is a sigmoid centered
so BLER = `target_bler` exactly at the selection threshold (self-consistent with the CQI rule).

**Honest fidelity parameters (disclose these):** the MCS table is the canonical 64QAM one (swap `CQI_TABLE_64QAM`
for 256/1024QAM); the required-SINR + BLER are a defensible SINR-gap APPROXIMATION, NOT spec BLER — for
NR-exact BLER pass measured per-MCS curves via `bler_curves=` (e.g. 5G-LENA's NrEesm LUTs; the interface is
open so it's a DATA change, not a code change); `beta` is one global EESM constant (per-MCS in a fully
calibrated model, but a global value is fine for a COMPARATIVE study reporting rates RELATIVE to perfect CSI).

## Topic 33 — `phy_upt.py`: FTP-1 UPT (the TR 38.843 eventual KPI, done honestly)

The Tier-3 upgrade that replaces the full-buffer SE proxy (`mu_mimo_eval.peruser_se_stats`, a plain
`log2(1+SINR)` average with no traffic/queue) with the real 38.843 sec 6.2.1 eventual-KPI SHAPE: **average /
5%-ile / CDF of User-Perceived Throughput** under bursty traffic. Full pipeline, all numpy:
```
reconstructed CSI -> RZF per-user SINR (mu_mimo_eval; interference-coupled, so recon quality flows through)
  -> EESM eff-SINR -> CQI/MCS -> BLER -> per-user goodput (phy_abstraction)
  -> served bit-rate g_k = bandwidth * goodput_k
  -> FTP-1 traffic (fixed 0.5 MB files, Poisson arrivals) + proportional-fair MU-MIMO scheduler (<=K/slot)
     + per-user queue -> UPT_file = file_bits / (completion - arrival) -> avg / 5% / CDF
```

- **`peruser_goodput`** — per-user delivered goodput [b/s/Hz]: compute the per-subcarrier RZF SINR
  (`rzf_sumrate`), treat each user's strided subcarriers as ONE transport block, EESM over them, `phy.goodput`.
  This is the SINR->goodput bridge (mirrors the SE-proxy path but emits link-to-system goodput).
- **`FTP1Config`** — FTP model 1 (TR 36.814 A.2.1.3.1): `file_bytes=0.5MB`, `K=8` co-scheduled, 1 ms slot,
  `offered_load=0.5` (moderate cell utilization — the regime where UPT is meaningful; a full buffer would
  collapse UPT to the served rate), horizon cap for robustness.
- **`simulate_upt`** — the discrete-slot loop: Poisson file arrivals per user; each slot a PROPORTIONAL-FAIR
  scheduler picks up to K backlogged users maximizing $r_k / R_{\text{avg},k}$, drains $r_k \cdot \text{slot}$ bits, completes
  files; $\text{UPT} = \text{file\_bits} / \text{sojourn}$. **The key design choice:** `ref_rate_bps_hz` (the PERFECT-CSI mean
  goodput) sets the arrival process so EVERY method sees the SAME offered load -> a worse reconstruction shows
  lower UPT via QUEUE BUILDUP (the physical mechanism), not via a degenerate arrival rate. Floored + hard
  slot cap so a near-outage recon can't explode the horizon.
- **`upt_stats`** — drop-in eventual-KPI wrapper (signature parallels `mu_mimo_eval.peruser_se_stats` so
  `csi_matrix` can swap UPT for the SE proxy); returns UPT avg / p5 / p50 / CDF (Mbit/s).

**Honest scope (disclose):** a COMPARATIVE system-level UPT, not a calibrated absolute. Per-slot achievable
rate = the RZF+PHY goodput of a STATIC channel snapshot; the scheduler/queue add traffic dynamics. No HARQ
retransmission delay (BLER already discounts goodput), no fast fading across slots (snapshot dataset).
Reported RELATIVE to Perfect CSI, the Perfect >= DL >= eType-II ordering is fair. This is the honest,
ns-3-free realization of the eventual KPI the `mu_mimo_eval` caveat pointed to — the "trace-driven
semi-analytic E2E" the roadmap chose over building an ns-3 stack.

---

# Part 2 — the `src/exp/` folder (experiments, diagnostics, validation)

Topics 34+ walk `src/exp/` (65 self-contained scripts). Order: the headline deliverables first
(positioning/CSI/multi-gNB/frontier), then the CSI/§4c drivers, loc levers, diagnostics, generalization,
and finally the trivial launchers/tests batched together. Each topic records the numbers, the result sign
(POSITIVE / NEGATIVE / NULL), the artifact path, and the memory cross-reference. Result signs are already
banked in the memory ledger — the code is explained WITH the answer in hand.

## Topic 34 — `classical_loc_baseline.py`: the textbook 5G positioning control (RESULT: DL dominates; classical excellent in LOS, breaks in NLOS)

**The question.** The deep net reads the WHOLE angle-delay CSI codeword to place a UE. A reviewer will ask
the deployment-relevant control: how far do the *textbook* 5G positioning primitives (the ones 3GPP actually
standardizes — UL-AoA, DL-AoD, Multi-RTT, DL/UL-TDOA, E-CID) get on the SAME UEs and the SAME geographic test
split? This 686-line CPU/numpy script (no GPU, no Sionna at run time) answers that, so the thesis can frame
"classical vs learned" honestly. Memory: [[classical-loc-baseline]] (+ [[thesis-roadmap]], [[identifiability-diagnostic]]).

**Pipeline, tier by tier.**
- **Tier 1 — UL-AoA (angle).** Per gNB, take each UE's antenna snapshot at its strongest delay tap (`snapshot`,
  L117) and run a **vectorized Bartlett beamformer** (`aoa_directions`, L124) over a world-frame az/el grid:
  the estimated bearing $= \arg\max_\theta |a(\theta)^H x|^2$. The steering manifold is *exact*, reconstructed from the known
  gNB pose — `upa_elem_positions` (L69) rebuilds the 8×8 UPA element coordinates (the stored antenna index is
  TRANSPOSED: i=r·8+c → slow index maps to horizontal y, fast to vertical z) and rotates by Rz(az)Ry(el) with
  zero roll (the Sionna look_at convention). Two gotchas solved: (1) a planar array is FRONT/BACK ambiguous, so
  the search is restricted to the front hemisphere $d\cdot\text{boresight} > \cos(88^\circ)$; (2) the only remaining freedom, the
  global phase sign, is auto-calibrated on pooled LOS UEs (`pooled_err`, L416). Result: **pooled LOS angular
  error 0.7°.** A DeepMIMO UPA-ordering convention is also supported (`convention="deepmimo"`, axis swap +
  y-flip, L86) so the same estimator runs on the cross-simulator data.
  - single gNB → bearing ray ∩ UE-height plane (`ray_plane_xy`, elevation+height give range);
  - multi gNB → least-squares intersection of the bearing rays (`ray_ls_intersect`, L148).
- **Tier 2 — ToA / Multi-RTT (range).** Needs the ABSOLUTE first-path delay, carried by the opt-in `toa` shard
  key (`load_with_toa`, L44; emitted by the 3gnb data-gen with SAVE_TOA=1). range = c·τ with finite-bandwidth
  quantization (round to the C/BW range bin) + timing noise. Fused three ways: along each AoA bearing
  (`aoa_toa`/E-CID at 1 anchor), absolute-ToA trilateration (`_toa_trilaterate`), and Multi-RTT multilateration
  (`range_solve_xy`, L197, weighted Gauss-Newton).
- **DL-AoD** (`beam_quantize`, L292): the same bearings but snapped to a coarse DFT beam codebook (16 az × 4 el
  across the sector) — DL-AoD only sees the gNB's beam-sweep granularity, not the fine UL-AoA spectrum.
- **DL/UL-TDOA** (`tdoa_solve_xy` L218 + `tdoa_mitigated_xy` L242): hyperbolic RSTD positioning relative to
  anchor 0, with four NLOS-mitigation modes — `raw` (the §8.4 strawman), `rwls` (iteratively reweighted LS
  down-weighting outliers), `genie` (Sionna LOS-oracle + re-reference, a RANSAC-lite idealized bound), and `tri`
  (BLADE-style largest-residual drop).
- **38.855 timing model** (`apply_timing`, L177): two independent truncated-Gaussian components (std=T1, trunc
  [-2T1,2T1]) — a per-gNB *network-sync* offset (constant over UEs, the gNB clock) and a per-link *Rx/Tx* error.
  Multi-RTT/E-CID pull from the **sync-invariant** view (the round-trip cancels the per-anchor clock bias), while
  abs-ToA and TDOA use the sync-sensitive view. Swept perfect (T1=0) vs T1=50 ns.

**CRLB floor** (`crlb_block`, L526): a per-UE position Cramér-Rao bound whose Fisher information *mirrors the
estimator's info sources* — azimuth $(1/d)[-\sin\phi,\cos\phi]$, elevation $(-dz/r^2)[\cos\phi,\sin\phi]$, and the ToA-range term
with the CORRECTED 3D-range Jacobian $(d/r)[\cos\phi,\sin\phi]$ (L563; the earlier horizontal-range gradient was fixed in
a code-vs-theory audit — impact negligible, p50 3.884→3.888 m, but now it rests on the right Jacobian). Sensor
noise is grounded in the MEASURED LOS errors via a ROBUST (MAD) scale, not std, because a few gross
sidelobe/ambiguity AoA outliers corrupt plain std and produce impossible "eff>1" bound violations. Accumulated
only over LOS anchors — NLOS has NO standard CRLB (biased first path violates unbiasedness), which is the FORMAL
statement of why classical breaks in NLOS. $\text{bound} = \sqrt{\operatorname{tr}(\text{FIM}^{-1})}$.

**Results (authoritative TRIANGLE 10k, geo test n=406; `results/positioning_matrix/positioning_matrix_tri.json`).**
Note the legacy 3gnb shard was EXACTLY collinear (anchor-triangle area 0 m²) so all range/TDOA methods were
degenerate (~140–230 m) — an unfair strawman; the `munich_3gnb_tri_config` preset (gNB1/gNB2 at +120°/+240°,
area 35366 m²) fixes the GDOP trap and makes classical TDOA/RTT a FAIR baseline that matches the literature.
3gNB p90 head-to-head, perfect timing: **DL-TDOA-genie 8.2 (idealized oracle) < codeword DL 23.7 < Multi-RTT 40.0
< ToA-trilat 49.6 < AoA+ToA 62.6 << UL-AoA 125.9 / DL-AoD 128.2 / raw-DL-TDOA 144.7.**
- **Classical is EXCELLENT in clean LOS** (1-gNB AoA+ToA LOS p50 3.5 m, CRLB-efficient at ratio 0.89 — NOT a
  strawman, the key committee defense) and **BREAKS in NLOS** (1-gNB AoA+ToA NLOS p50 ~60 m: first-path
  reflection biases both bearing and range).
- **DL is far more robust:** the learned codeword beats every SYNC-HONEST classical method (Multi-RTT, AoA+ToA)
  and the realistic raw/timing-error DL-TDOA at ZERO incremental PRS; only the genie-LOS-oracle NLOS-mitigated
  DL-TDOA edges it, and that uses a perfect LOS oracle + dedicated DL-PRS the codeword spends nothing on.
- **ToA-only is formally UNOBSERVABLE** on the collinear layout (FIM singular for all UEs at 1/2 gNB) — the
  Fisher-information GDOP statement. **RESULT: NEGATIVE for classical / POSITIVE for the learned contribution.**

**Run:** `mamba run -n venv python exp/classical_loc_baseline.py [--data_dir … --smoke --t50_ns 50 --nlos_mitig all]`
→ `results/multignb/10k/classical_baseline.json` (default) or the triangle path via `positioning_matrix.py`.

## Topic 35 — `positioning_matrix.py`: the ONE consolidated positioning table (classical vs DL) + σ-head Protection Level

**What it is.** A thin *consolidation driver*: it does no new estimation of its own — it calls
`classical_loc_baseline.run()` (Topic 34) for the full classical menu and ingests the trained DL net's
per-UE predictions, then flattens both into one TR 38.843 §6.4.1 horizontal-accuracy table (CDF p50/67/80/90)
over the grid **LOS/NLOS × perfect/50-ns timing × 1/2/3 gNB**, writes JSON+CSV, and prints reference
conventional CDFs beside our rows. This is the single artifact the thesis §6.4 positioning section cites.
Memory: [[classical-loc-baseline]] (the "FULL POSITIONING MATRIX" + "consolidation drivers" blocks), [[38843-csi-alignment]].

**How the DL arms get in.** Two ingestion paths:
- `dl_from_cached` (L103): reads a cached `multignb_ab_*.json` → only p50/p90 (+mae), no p67/p80, no LOS/NLOS
  split — those fields are `None` and the row is flagged `partial`. This is the "codeword (DL, zero-RS)" arm.
- `dl_from_pred_npz` (L151): reads a per-UE export (`xy_true`, `xy_pred_{N}gNB`, optional `xy_sigma_{N}gNB`) and
  computes the FULL CDF + LOS/NLOS split. `--dl_pred_npz` accepts MULTIPLE exports so the zero-RS **codeword**
  arm and the full-CIR **channel_conv** ceiling sit in one matrix. LOS/NLOS is recovered order-independently by
  matching exported true-xy to dataset coords (`_los_by_xy_match`, L125 — rounded-coordinate lookup, robust to
  test-split reordering / feed filtering; needs ≥90% hit rate or it returns None).

**The σ-head → 38.857 §9 Protection Level** (`protection_level_report`, L53) — the conceptually important bit.
The decoupled-σ head emits a per-UE predicted positional std. Treat $\text{PL}_i = k\,\sigma_i$ as an integrity Protection
Level. The PL equation is *implementation-defined* (§9.1.1.3) — it only has to upper-bound the error at the
target confidence. So two k's are reported: raw **k=1.645** (nominal Gaussian 95%, exposes the σ-head's native
scale — which UNDER-covers on the geo-split test set, coverage ~0.43, because test error exceeds train σ) and
a **split-conformal k_cal** = the target-quantile of the residual ratio err/σ, which covers EXACTLY the target
(0.90) by construction. Framing: the σ-head supplies the informative per-UE RELATIVE uncertainty (its
err-correlation, +0.36), conformal sets the absolute scale. Per Alert Limit it reports the Stanford-diagram
quadrants — $\text{integrity\_avail} = P(\text{PL}<\text{AL})$ and the hazardous $\text{misleading\_info} = P(\text{err}>\text{AL} \ \&\ \text{PL}\le\text{AL})$.

**Honesty scaffolding baked into the output** — two flags that keep the comparison fair:
- `_ORACLE_METHODS = {"dltdoa_genie"}` (L197): the genie DL-TDOA row is suffixed `*` and documented as an
  IDEALIZED UPPER BOUND, not a deployable peer — it uses a perfect ground-truth LOS oracle (a real system must
  *estimate* LOS, 38.857 §9.4.4 label error) and scores only the ≥3-LOS-anchor subpopulation (small, LOS-rich n).
  Kept only to prove the classical baseline is not a strawman.
- `anchoring_note` / `dl_note` (L228): states the gNB→TRP framing gap (our 1–3 gNB, legacy shard ~collinear →
  GDOP-degenerate, vs the spec's 19-site/57-sector hex) and that DL is TIMING-FREE (reads the angle-delay
  codeword → sidesteps network-sync + NLOS-timing bias at zero PRS).

**Result (consolidation, no new sign of its own — inherits Topic 34's).** On the authoritative triangle 10k it
produces the head-to-head banked in memory: DL codeword (zero-RS) 3gNB p50 12.0 / p90 23.7 beats every
sync-honest classical method and the realistic DL-TDOA; only the genie oracle (8.2, flagged `*`) edges it; the
channel_conv full-CIR ceiling (p90 20.1 @3gNB) shows the price of compression is small (~3.6 m p90) and
monotonic → the compressed codeword is positioning-info-near-sufficient. σ-head PL: conformal k=4.25 → exactly
0.90 coverage, PL_med 21.7 m. **POSITIVE (DL) — the same conclusion as Topic 34, now in one publishable table.**

**Run:** `mamba run -n venv python exp/positioning_matrix.py --data_dir <…_toa> --dl_json <multignb_ab.json>
[--dl_pred_npz codeword.npz channel_conv.npz] --out results/positioning_matrix/positioning_matrix.json` (+ `.csv`).

## Topic 36 — `exp_multignb.py`: the multi-gNB A/B (RESULT: POSITIVE — the first working localization lever)

**The question / why it matters.** Every other localization lever the thesis tried (charting, self-aided,
contrastive) came back NULL or NEGATIVE at scale — the [[identifiability-diagnostic]] showed the single-gNB loc
floor is *representation generalization*, not missing information, so throwing capacity or clever losses at ONE
anchor cannot help. The one thing that adds genuinely NEW information is a SECOND (and third) spatially separated
anchor. This script is the controlled A/B that proves it, and it is the **first positive loc lever** in the whole
project. Memory: [[thesis-roadmap]] (multi-gNB DONE+POSITIVE), [[identifiability-diagnostic]], [[self-aided-probabilistic-pareto]].

**The controlled design.** It trains N arms (1…`max_gnb` anchors) on the SAME dataset, SAME geographic split,
SAME seed, SAME architecture (shared CsiNet+ enc256, masked-concat fusion via `MultiAnchorAE`), SAME joint
uncertainty-weighted loss + SNR schedule — the ONLY variable is the anchor count. Critically all arms keep the
same gNB0-reachable UE population (`build_multignb_feeds` with `n_gnb_use` selecting anchors, the `keep = mask[:,0]`
primary filter), so it's a true apples-to-apples comparison, not a change of test set. Reports MAE / p50 / **p90**
and the delta vs the 1-gNB control. **p90 is the headline metric** — the honest expectation (from the
identifiability diagnostic) is that a 2nd anchor rescues the TAIL (deep-NLOS UEs a single anchor cannot
disambiguate) far more than the median.

**Design details worth noting (they connect to earlier topics):**
- `_recon_nmse_masked` (L48) + the `mask` everywhere: unreached (anchor,UE) pairs carry meaningless ~unit-norm
  noise, so they're excluded from both loss and reported NMSE — the [[recon-nmse-zero-norm-bug]] fix at multi-gNB scale.
- **Decoupled-σ head** (`loc_prob`, L178): when probabilistic, the Gaussian NLL term is added OUTSIDE the
  uncertainty-weighting, with the mean detached (`out["xy"].detach()`). The comment records the bug this fixes —
  folding σ into the uncertainty-weighting made the 3gNB logvar diverge to ∞. The mean stays MSE-trained; σ is a
  free read-out. This is the [[self-aided-probabilistic-pareto]] KEEPER head. `predict_xy` (L92) converts logvar →
  per-UE positional σ in METERS $= \sqrt{\sum_{\text{coord}} (e^{0.5\cdot\text{logvar}}\cdot\text{span}_{\text{coord}})^2}$, clamped to guard exp() overflow —
  that's the 38.857 §9 Protection-Level input consumed by Topic 35.
- `--export_pos` writes per-arm `xy_pred_{N}gNB` / `xy_true` / `xy_sigma_{N}gNB` (.npz, aligned by true-xy) — the
  feed into `positioning_matrix.py` (Topic 35) and `beam_mgmt_eval.py`.
- `--loc_source {codeword|channel_conv}`: the zero-incremental-RS fused codeword arm vs the full-CIR ceiling.

**Result (POSITIVE).** 1→2→3 gNB **p90 = 65 → 37 → 25 m** (legacy shard) — a large, monotonic tail collapse with
diminishing returns (the 2nd anchor buys the most). On the authoritative triangle 10k the codeword arm lands
1/2/3gNB p90 65.5/31.3/23.7, NMSE −5.2/−5.9/−5.8 dB; the p50 lever is smaller than the p90 lever, exactly as the
identifiability story predicted (the median UE was already near-identifiable; the tail was not). This is the
project's first lever that adds real information rather than re-encoding what one anchor already saw. **POSITIVE.**

**Run:** `mamba run -n venv python exp/exp_multignb.py [--max_gnb 3 --task joint --loc_prob --export_pos <…>.npz --smoke]`
→ `results/multignb/10k/multignb_ab.json` (+ optional position export).

## Topic 37 — `beam_mgmt_eval.py`: position-aided beam management, the sensing→comms PAYBACK (RESULT: LOS ceiling — the net's xy captures the full beam-mgmt payoff, but multi-gNB accuracy does NOT translate to beams)

**The question.** The whole thesis mostly proves ONE ISAC direction — comms→sensing (the CSI codeword yields the
UE position for free). This script measures the OTHER direction, the **payback**: use the predicted [X,Y] to
PRE-SELECT downlink beams so the gNB sweeps only the k beams near the predicted AoD instead of the whole N-beam
codebook — an N/k cut in beam-management overhead. This closes the ISAC loop (#2 on the roadmap). CPU/numpy, no
GPU/Sionna. Memory: [[beam-management-eval]], [[classical-loc-baseline]] (shares its exact manifold).

**Mechanism (one serving cell, gNB0, no CoMP):**
- `build_codebook` (L51): a grid of MRT beams over gNB0's front sector, reusing the EXACT Sionna steering
  manifold from `classical_loc_baseline` (beam $n = a(\text{dir}_n)/\sqrt{N_a}$). The phase sign is re-calibrated on pooled LOS.
- **genie beam** $= \arg\max$ over the codebook of wideband beam power $w^H R w$ ($R = \sum_{\text{tap}} h\,h^H$) from the TRUE channel
  (`beam_power`, L67). Exhaustive-sweep cost $= N$ (the thing we want to avoid).
- **aided** = position estimate → geometric AoD (`aod_from_xy`) → rank codebook by angular proximity
  (`topk_beams`) → "sweep" only the top-k → take the best.

**Position sources compared:** genie (true xy, the ceiling), classical UL-AoA pointing (1 gNB — note this
tracks the DOMINANT-PATH angle so it sidesteps the NLOS *position* ceiling but needs UL sounding), and, in a
second pass, the multi-gNB NET positions (1 vs 3 anchors) loaded from `exp_multignb --export_pos` and aligned by
nearest true-xy (L264). **Metrics vs sweep budget k, split LOS/NLOS:** realized gain ratio $10\log_{10}(g_{\text{aided}}/g_{\text{exhaustive}})$ [dB], top-1 hit rate (genie-best beam inside the selected top-k), and MU-MIMO sum-rate for K
co-scheduled users — both **analog** (beam = precoder) and **hybrid** (analog beam + digital RZF on the $K\times K$
effective channel, `mu_sumrate`, L112). Channels are per-user/subcarrier power-normalized (== `mu_mimo_eval`) to
isolate beam-selection from RT path-loss imbalance.

**The physics baked in (and the result).** Position-aiding has an intrinsic NLOS ceiling: in LOS the best beam
points AT the UE so geometric AoD ≈ optimal beam and a tiny k suffices; in deep NLOS the best beam points at a
REFLECTOR, not the UE, so even a PERFECT position picks a suboptimal beam — the genie-position-vs-exhaustive gap
quantifies this directly. **RESULT (LOS-ceiling-limited):**
1. In LOS the net's learned xy captures the FULL beam-management ceiling — **k=1 (single beam) ≈ exhaustive**, a
   ~430× overhead cut vs the full codebook.
2. The multi-gNB accuracy gain (Topic 36's real p90 lever) does NOT translate into better beams — beam selection
   is beamwidth-forgiving, so once the AoD is within a beamwidth, extra positional precision buys nothing.
3. In NLOS ALL position sources (genie included) are reflector-ceiling-limited — the payoff is a property of the
   geometry, not the estimator. **So: POSITIVE that ISAC payback exists and is large in LOS, but NULL for the
   accuracy lever → the payback rides on LOS availability, not on shaving positional error.**

**Run:** `mamba run -n venv python exp/beam_mgmt_eval.py [--data_dir <…_toa> --net_export <exp_multignb .npz> --k_list 1,2,4,8,16,32]`
→ `results/beamforming/beam_mgmt.json`.

## Topic 38 — `isac_frontier.py`: THE headline deliverable — the standards-faithful joint-ISAC frontier (RESULT: POSITIVE — only DL-ISAC is high-rate AND localizing at zero dedicated RS)

**What it is / why it's the headline.** Every other experiment isolates one axis; THIS one puts every feedback
method on the two KPI families 3GPP says to maximize simultaneously and shows the thesis's central claim in one
plot: **DL-ISAC is the ONLY method that is near-top on throughput AND provides positioning AND spends zero
dedicated positioning resources.** eType-II/CS do reconstruction only (no loc); classical positioning does loc
only and needs dedicated DL-PRS + UL-SRS + ≥3 anchors. Memory: [[thesis-roadmap]] (#1 frontier), [[3gpp-kpi-targets]],
[[matched-overhead-classical-vs-dl]], [[classical-loc-baseline]] (latency), [[38843-csi-alignment]].

**The three axes it scores (all firsthand from the specs):**
1. **THROUGHPUT** — MU-MIMO RZF sum-rate as mean + cell-edge (5%-ile) per-user SE (`peruser_se`, L43, via
   `rzf_sumrate`), reported as % of perfect CSI, plus **SGCS** (`sgcs`, L61 — the TR 38.843 §6.2.1 intermediate
   CSI-accuracy KPI, squared generalized cosine similarity on per-subcarrier precoding vectors).
2. **POSITIONING** — horizontal-error CDF p50/67/80/90 (§6.4.1 main KPI), checked against the 38.857 outdoor
   target (<10 m @80% Rel-16) and TS 22.261 service Level 1 (10 m). The script explicitly prints whether p80 MEETS
   the <10 m@80% target.
3. **POSITIONING RESOURCE COST** — the differentiator: DL-ISAC localizes from the comms feedback codeword →
   `DL_RS = "zero (reuses CSI-RS)"`; classical needs dedicated PRS/SRS + anchors. Plus a **latency axis**
   (`latency_pareto.assemble`, Topic to come) — DL-ISAC skips the dedicated DL-PRS phase (saves T_DL-Meas 88.5 ms +
   assistance/meas-gap) so E2E sits far below conventional positioning.

**How it runs.** Loads a joint los15 recon+loc checkpoint, does ONE feedback-noisy forward pass (`run_joint`, L75)
to get clean X, DL angle-delay recon, and per-UE loc errors; converts to antenna-freq; then `add_recon` scores
each arm's SE-mean%/edge%/SGCS/loc-CDF: **Perfect CSI** (ceiling), **DL-ISAC** (the star — loc + comms, zero RS),
optionally a **matched-overhead QAT DL-ISAC** point (`--dl_match_ckpt`; note the guard — post-hoc quantizing a
continuous model is invalid, so the matched point MUST come from a QAT-trained ckpt), **eType-II** and **CS-OMP**
(recon-only), and **Classical pos (AoA+ToA)** pulled from `classical_baseline.json` (loc-only, se=0, dedicated RS).
Also reports 38.843 §6.1 complexity (real-value params). The figure plots loc-p90 (x, log) vs SE-mean% (y):
green star = DL-ISAC (loc+comms, zero RS), red X = classical (loc only, dedicated RS), blue o = recon-only (parked
at the right edge = no positioning), with the 10 m target line.

**Result (POSITIVE — the thesis thesis).** The frontier is exactly as claimed: DL-ISAC sits high on the
throughput axis (near perfect-CSI %) AND to the left on positioning (meeting/approaching the <10 m@80% outdoor
target) at ZERO incremental positioning RS and the lowest E2E latency, while every competing method occupies only
one axis. Recon-only methods (eType-II/CS) have no positioning; classical positioning has no throughput and pays
dedicated PRS/SRS. **This is the headline standards-grounded ISAC result of the thesis.**

**Run:** `mamba run -n venv python exp/isac_frontier.py --ckpt <joint los15 ckpt> --data_dir <…los15>
[--K 8 --dl_match_ckpt <QAT ckpt> --split_mode geographic]` → `results/isac_frontier/isac_frontier.{json,png}`.

## Topic 39 — `latency_pareto.py`: the analytical positioning-latency Pareto (RESULT: POSITIVE — DL-ISAC skips the dedicated DL-PRS phase → E2E 45–109 ms cold / 2–30 ms incremental)

**What it is.** A pure lookup/assembly module (no data, no model) that builds the per-method END-TO-END and L1
positioning latency by summing the *verbatim* TR 38.857 V17.0.0 latency-component tables, and contrasts the
conventional methods with the thesis's **codeword DL-ISAC reframe**. Latency in 38.857 is a REPORTED KPI (target
§5.1: E2E < 100 ms, PHY < 10 ms), distinct from the ns-scale timing-*error* model in `classical_loc_baseline`.
This feeds the latency axis of `isac_frontier` (Topic 38). Memory: [[classical-loc-baseline]] (Tier-3 + latency block),
[[3gpp-kpi-targets]], [[spec-scenario-grounding]].

**The numbers are all firsthand from the spec** (transcribed as constants): `COMP` = Table 5.2.3.1.2-1 latency
components; `E2E` = the per-method §8.1.3 higher-layer totals (DL-TDOA/DL-AoD 222.5–353, UL 149–322, Multi-RTT
288.5–486 the largest, E-CID 88–198 ms); `L1` = Table 8.1.2.11-1 physical-layer latency (only UL-TDOA meets PHY
<10 ms); and `DL_TDOA_STEPS` = the 9-step Table 8.1.3.1-1 breakdown used to DERIVE the reframe.

**The reframe (`assemble`, L74) — the whole point.** DL-ISAC positions from the comms CSI feedback codeword
already on PUSCH, so the dedicated DL-PRS steps are dropped: `_CODEWORD_SKIP = {3,5,6,7}` (PRS assistance,
meas-indication, meas-gap, and the dominant Step 7 T_DL-Meas = 88.5 ms) and `_CODEWORD_ONETIME = {1,2}`
(capabilities, amortized). Two derived rows: **cold E2E** = the remaining LPP/LMF steps (~45–109 ms), and
**incremental** = LMF inference only (T_LMF-Calc, ~2–30 ms, L1≈0 — meets the <10 ms PHY target), since the
feedback + its report are already part of the comms loop. `main` then pulls accuracy (p90) from a
`positioning_matrix` JSON (`_ACCURACY_KEY` maps each latency method to its matrix row) and emits the
accuracy × latency × RS-overhead Pareto (JSON + CSV + printed table).

**Result (POSITIVE).** The Pareto shows codeword DL-ISAC dominating on latency AND RS overhead: E2E 222.5–353 ms
(conventional DL-TDOA) → 45–109 ms cold / 2–30 ms incremental, at ZERO incremental RS, while conventional methods
pay the dedicated DL-PRS/UL-SRS phases. The incremental case even meets the PHY <10 ms target. This is the
latency leg of the frontier story. **POSITIVE.**

**Run:** `mamba run -n venv python exp/latency_pareto.py [--matrix_json results/positioning_matrix/positioning_matrix_tri.json]`
→ `results/latency_pareto/latency_pareto.{json,csv}`.

## Topic 40 — `csi_matrix.py`: the ONE consolidated CSI/beamforming table (RESULT: consolidation — headline Option-1b +cell-edge)

**What it is.** The CSI-axis twin of `positioning_matrix` (Topic 35): a pure aggregator that runs no new
computation — it reads the already-validated per-experiment result JSONs (`exp_csi_repr`, `sumrate_vs_k`,
`beamforming_baselines`, `mu_mimo_eval`) and normalizes them into ONE provenance-tagged TR 38.843 §6.2 table
(JSON + CSV). Fills the "single consolidated deliverable" gap, not a new finding. Memory: [[38843-csi-alignment]]
(bit1/bit2 done), [[matched-overhead-classical-vs-dl]], [[references-and-prior-art]].

**How it works.** Each source has a `from_*` normalizer selected by a signature-key sniff in `normalize` (L142):
`from_csi_repr` (has `rows`+`complexity`), `from_sumrate_vs_k` (`curves`+`k_list`), `from_baselines`
(`table`+`se_gammas`), `from_mu_mimo` (`sumrate`+`snr_sweep`). `_canon` (L51) maps each experiment's idiosyncratic
labels to canonical method+config (e.g. `precoding:sgcs` → "DL Option-1b precoding"). The design principle: the
**matched-overhead CORE** is `exp_csi_repr` alone (one data_dir / K / feedback-SNR / 1024-bit budget, all KPIs +
complexity, internally consistent); rows from other experiments (different data_dir/K/metric) are kept WITH
explicit provenance rather than silently merged — the honesty rule. KPIs per row: SGCS, scale-inv NMSE, per-user
SE (mean / 5%-cell-edge / CDF), FTP-1 UPT (the §6.2.1 eventual KPI), sum-rate-vs-K %-of-perfect, overhead bits +
reduction %, enc/dec params + FLOPs.

**Result (consolidation — carries the CSI-axis findings).** Headline preserved through the table: the **Option-1b
precoding target lifts the 5%-cell-edge SE** vs Option-2b explicit (1024b: 0.261/79% vs 0.194/59% = +20 pp
cell-edge — the one positive on the CSI axis); sum-rate-vs-K shows eType-II 684b ≈ DL 87–88% @K8/16 and CS-OMP
worse. rank-1 (n_rx=1) = §6.2.2.19 low end; rank>1 = Tier-4, out of scope. No new sign — it's the presentation
layer for [[matched-overhead-classical-vs-dl]] and the 38.843 alignment work.

**Run:** `mamba run -n venv python exp/csi_matrix.py [--sources a.json b.json …] --out results/csi_matrix/csi_matrix.json` (+ `.csv`).

**— End of Batch E (headline deliverables). Next: Batch B (CSI feedback / §4c drivers).**

## Topic 41 — `overhead_matched_pareto.py`: the §4c driver — DL vs eType-II vs CS on ONE bits axis (RESULT: faithful eType-II MATCHES/BEATS MSE-DL at matched overhead)

**The confound it removes.** The naive beamforming tables compare a *continuous* 256-float DL codeword (~8192
bits) against Rel-16 eType-II (~232 bits) and CS — a ~35× overhead gap that makes any DL "win" meaningless. This
script scores EVERY method by the SAME MU-MIMO RZF sum-rate (as % of perfect CSI), on the SAME held-out test set
and the SAME single noisy feedback realization, across a RANGE of feedback overheads — so the honest question
becomes "at equal bits/UE, which method wins?". This is the core of the thesis's §4c "matched-overhead
classical-vs-DL" arc. Memory: [[matched-overhead-classical-vs-dl]], [[baselines-requirement-and-theory]], [[references-and-prior-art]].

**The four method families, each swept to overlap on the bits axis:**
- **DL (QAT):** the 5 quantization-aware models from `exp_overhead_pareto` (continuous, 2/3/4/6-bit). Crucially
  the recon runs through the TRAINED forward (`_net_af`, L80) so each model's own sigmoid+STE quantizer is applied
  exactly as trained — NOT post-hoc (the same validity guard flagged in Topic 38). overhead $= \text{encoded\_dim}\cdot\text{code\_bits}$.
- **Rel-16 eType-II (faithful, TS 38.214 5.2.2.2.5):** swept over (param_comb, N3); FD-compressed so bit-efficient,
  peaks at fewer bits. This is the credible standard baseline.
- **Type-II (simplified, per-subband):** the cruder per-subband codebook, swept over (L, n_sb, amp/phase bits).
- **CS-OMP:** two lines — FAIR (quantized measurements, real bit budget $2 M \cdot \text{cs\_bits}$, `cs_reconstruct_q` L58) and
  an UNQUANTIZED reference plotted at $2M$ reals = an OPTIMISTIC lower bound that steel-mans the baseline.

The `main` prints a matched-bit table (nearest point per family at 256/512/1024/1536 bits) and plots the Pareto
(sum-rate% vs bits, log-x).

**Result (NEGATIVE for the naive "DL wins" claim; the honest headline).** At MATCHED overhead the faithful Rel-16
eType-II **matches or beats** the MSE-trained DL codeword on MU-MIMO sum-rate — the 35× gap, not model quality,
drove the earlier apparent DL advantage. This is the finding that motivated the whole §4c reframing and the
downstream Option-1b precoding-loss work (`exp_csi_repr`, Topic to come) — i.e. an MSE/NMSE objective is the wrong
target for beamforming; NMSE↛sum-rate. **A crucial negative/controlled result, not a failure — it sharpens the
thesis's real CSI contribution.**

**Run:** `mamba run -n venv python exp/overhead_matched_pareto.py --data_dir <…los15> --dl_dir results/overhead_pareto/10k_los15 --out_dir results/overhead_pareto/matched_10k`
→ `overhead_matched.{json,png}`.

## Topic 42 — `exp_overhead_pareto.py`: trains the QAT bit-budget sweep (RESULT: bits drive recon/rate; loc is decoupled/flat)

**What it is.** The GPU training job that PRODUCES the 5 quantization-aware DL models (`pareto_ed256_cb{cont,2,3,4,6}.pt`)
that Topic 41 consumes. It sweeps the CSI-feedback bit budget $= \text{encoded\_dim}\cdot\text{code\_bits}$ and, per operating point,
trains ONE `MultiTaskAE` (via `train_multitask`, so `code_bits` is set at TRAIN time = genuine QAT) and collects the
three deliverable metrics on the held-out test set: reconstruction NMSE (Head A), localization MAE (Head B), and
MU-MIMO RZF sum-rate (`sumrate_at`, L60, same recon-through-trained-forward path as `mu_mimo_eval`). Draws one
3-panel figure sharing the overhead x-axis. Memory: [[matched-overhead-classical-vs-dl]], [[realistic-impairments-scope]] (codeword quantization), [[localization-analysis]].

**The key structural finding (baked into the docstring and the flat loc panel).** The sweep is mostly *bits vs
{recon, rate}*: the codeword size sets reconstruction fidelity, which the beamforming sum-rate rides on directly.
But **localization is DECOUPLED** — loc MAE is dominated by the NLOS CSI→position ambiguity, not the bit budget, so
it plots as a near-flat reference rather than a Pareto curve. This is the same decoupling the identifiability and
localization-analysis work established: you cannot buy loc accuracy with more feedback bits (nor with capacity);
only new information (multi-gNB, Topic 36) moves it.

**Result (NULL for loc-vs-bits; monotone for recon/rate).** recon NMSE and sum-rate improve monotonically with
overhead (diminishing past ~1024b, the knee); loc MAE stays flat across the whole bit range. This is a build-only
producer script — its finding is the shape of the trade-off, and it supplies the models the §4c matched-overhead
comparison needs. **NULL (loc) / monotone-POSITIVE (recon+rate).**

**Run (GPU):** `mamba run -n venv python exp/exp_overhead_pareto.py --data_dir <…los15> --encoded_dims 256 --code_bits 2,3,4,6 --epochs 80`
→ `results/overhead_pareto/…/{pareto_*.pt, overhead_pareto.json, .png}`.

## Topic 43 — `exp_csi_repr.py`: Option-1b (precoding) vs Option-2b (explicit-channel) feedback (RESULT: POSITIVE — precoding target lifts the 5%-cell-edge SE)

**The question.** The matched-overhead result (Topic 41) showed an MSE/NMSE objective on the *explicit channel* is
the wrong target — NMSE↛sum-rate. TR 38.843 §7.1.2 / §6.2.2.19 say feeding back the *precoding matrix* (Option-1b)
beats the *explicit channel* (Option-2b). This is the controlled A/B that tests it: each arm is a (csi_repr,
recon_loss) pair trained at the SAME bit budget, all scored against the SAME true explicit channel with the §6.2.1
KPI stack — so the question is purely "which feedback hands the gNB the better precoder?". Memory:
[[38843-csi-alignment]] (Option-2b finding + this workstream), [[matched-overhead-classical-vs-dl]], [[references-and-prior-art]].

**The three arms** (default): `explicit:nmse` (the current model, Option-2b explicit channel + NMSE = baseline),
`precoding:sgcs` (the faithful Option-1b autoencoder: precoding target + SGCS loss = the move), and
`precoding:nmse` (precoding target with NMSE loss = a control that isolates *target* from *loss*). Each is trained
recon-only via `train_multitask` with identical encoder/bit-budget; then reconstructed from its own rep and scored
vs the common true explicit channel.

**The KPI stack** (the §6.2.1 alignment work): **SGCS** (per-subcarrier precoder-direction accuracy = intermediate
KPI), scale-invariant **NMSE** (reported for context — §4c: NMSE≠sum-rate), MU-MIMO RZF per-user SE mean + cell-edge
(5%) + CDF (the eventual-PROXY), and the **FTP-1 UPT** eventual KPI (`upt_stats` from `phy_upt`, Topic 33 — the real
link-to-system avg/5%-edge/CDF, with the Perfect-CSI UPT as the shared offered-load reference so a worse recon
shows lower UPT via queue buildup, not via a rigged arrival rate). Named benchmark = faithful Rel-16 eType-II;
ceiling = Perfect CSI; also reports §6.1 complexity (enc/dec params + FLOPs) and overhead-reduction % vs eType-II.

**The honest expectation and result.** The docstring is upfront: at **rank-1 (n_rx=1)** the precoding rep differs
from explicit by only ~4–15% (the comms direction is identical, $\text{SGCS}\approx 1$), so the A/B effect is expected to be SMALL
here — the big payoff is a rank>1 follow-up (Tier-4, out of scope). **RESULT (POSITIVE, modest):** at 1024b the
Option-1b precoding target lifts the **5%-cell-edge SE** — 0.261 / 79% of perfect vs Option-2b explicit 0.194 /
59% = **+20 pp cell-edge**. This is *the one positive on the CSI axis*: the mean SE barely moves, but the
cell-edge users (where precoder direction matters most) benefit. Confirms the spec's "precoding > explicit" claim
even at rank-1. **POSITIVE (cell-edge).**

**Run:** `mamba run -n venv python exp/exp_csi_repr.py --data_dir <…> --code_bits 4 --K 8 [--epochs 80 --split_mode geographic --smoke]`
→ `results/csi_repr/csi_repr_results.json` (the matched-overhead CORE consumed by `csi_matrix`, Topic 40).

## Topic 44 — `sumrate_vs_k.py`: spatial-multiplexing sweep (RESULT: Munich useful K≈8–16; eType-II ≥ DL at every K; DL≫CS-OMP grows with K)

**Two questions for the Munich scene.** (1) CAPACITY — how many single-antenna users does this 64-port gNB
usefully serve? (perfect-CSI sum-rate vs K + per-user rate vs K saturation). (2) DOES THE eType-II ≥ DL ORDERING
HOLD / GROW WITH K? — each feedback method's sum-rate as % of perfect, swept over K; if the interference-limited
story is right, eType-II's lead over MSE-DL WIDENS with more co-scheduled users, and if DL's compression edge wins
at scale it NARROWS. Memory: [[matched-overhead-classical-vs-dl]] (the sum-rate-vs-K addendum), [[realistic-impairments-scope]].

**Method (cheap & clean).** Reconstructions are feedback-method outputs and K-INDEPENDENT, so they're built ONCE
(one DL forward pass + eType-II + CS-OMP on the shared noisy realization); the K-sweep only regroups the same UEs
into K-user co-scheduling groups and runs pure-numpy RZF (`sumrate_vs_snr`), reusing `mu_mimo_eval` /
`beamforming_baselines` verbatim. A subtlety (L114): each method is scored vs perfect on its OWN eval length, so
CS-OMP's smaller subset doesn't shrink the DL/eType-II group count at high K. Methods: Perfect CSI, Raw noisy, DL
continuous + DL{4,2}-bit, Rel-16 eType-II (pc8/N3=64 ≈ 684 b, the §4c headline config), CS-OMP.

**Result (confirms the interference-limited story).**
- Capacity: per-user rate saturates and sum-rate peaks in the **K ≈ 8–16** range — that's the useful spatial-
  multiplexing regime for this 64-port Munich gNB (beyond it, added users mostly add interference).
- **eType-II ≥ DL at every K** (684 b ≈ DL 87–88% of perfect at K=8/16) — the matched-overhead ordering from
  Topic 41 holds and does not reverse at scale; the faithful standard baseline is not beaten by MSE-DL.
- **DL ≫ CS-OMP, and the gap GROWS with K** — DL's structured compression pulls further ahead of generic CS as
  co-scheduling makes precoder direction more interference-sensitive. **NEGATIVE for "DL beats eType-II" / POSITIVE
  for "DL beats classical CS", quantified across K.**

**Run:** `mamba run -n venv python exp/sumrate_vs_k.py --ckpt <recon ckpt> --data_dir <…los15> [--k_list 1,2,4,8,…,64]`
→ `results/sumrate_vs_k/…/sumrate_vs_k.{json,png}` (consumed by `csi_matrix`, Topic 40).

## Topic 45 — `exp_beam_loss.py`: THE loss-fix attempt — precoding-aware training vs MSE-only (RESULT: NEGATIVE, and it CONFIRMS the collapse is architectural)

**The hypothesis.** Topic 41 found faithful eType-II matches/beats MSE-DL at matched overhead. The predicted
*mechanism* (Park et al., arXiv 2605.08628) is that an MSE objective yields centroid-like reconstructions that
collapse the inter-user geometry RZF nulling needs — NMSE↛sum-rate. If so, training the SAME CsiNet+ backbone with
a geometry-preserving **precoding-aware loss** (`mu_mimo_rate_loss` in `multitask_train`, a differentiable
per-subcarrier RZF sum-rate GAP) should close/reverse the gap WITHOUT changing data scale or architecture —
isolating the training-objective lever. Memory: [[matched-overhead-classical-vs-dl]] (the loss-fix NEGATIVE block),
[[code-vs-literature-audit]], [[references-and-prior-art]].

**Design.** Two recon models trained identically except the loss: **DL-MSE** (`beam_loss_weight=0`, NMSE only, the
§4c baseline) and **DL-beam** (`beam_loss_weight=W`, NMSE + precoding-aware sum-rate gap). Both share the same seed
→ identical test split; both evaluated final-epoch on the SAME noisy feedback realization at full codeword +
post-hoc-quantized (matched-bit) budgets, against Perfect / Raw / two faithful eType-II points, by MU-MIMO RZF
sum-rate (% of perfect). It even prints an automated VERDICT string.

**Result (NEGATIVE — the informative kind).** DL-beam **80.2%** ≈ DL-MSE **80.3%** (Δ ≈ 0.1 pp at *every* budget)
— even though the training beam-gap fell 0.536→0.028 (20×, so the loss optimized fine). The conclusion: a loss
change on a DETERMINISTIC decoder cannot fix geometry collapse, because a sum-rate-WEIGHTED conditional mean is
STILL a centroid. So the collapse is **ARCHITECTURAL** (point estimate), not a loss problem → the fix has to be a
GENERATIVE posterior decoder (the flow-matching cluster, Topics in Batch D, which came back complete-negative in
turn). This is a clean chain of controlled negatives that pinpoints *why* MSE-DL underperforms. **NEGATIVE
(confirms mechanism).**

**Run (GPU):** `mamba run -n venv python exp/exp_beam_loss.py --epochs 100 --beam_weight 1.0`
→ `results/beam_loss/10k_los15/beam_loss.json`.

## Topic 46 — `exp_csi_rank2.py`: Tier-4 rank-2 (dual-pol) CSI feedback — AI per-layer vs Rel-16 Type-II rank-2 (RESULT: NEGATIVE ×2 — Munich is effectively rank-1; AI ≈ eType-II)

**The question.** The §6.2.2.19 headline test extended to rank>1: on DUAL-POL (rank-2) Munich data, does AI
per-layer precoding feedback beat Rel-16 Type-II rank-2, and does the 2nd spatial layer actually pay? The
docstring is upfront that rank-2 only pays at HIGH SNR (from `diag_rank2_feasibility`: rank-2-vs-rank-1 capacity
gain is +22% NLOS @30 dB but ~0/negative ≤20 dB), so the DL rate SNR defaults to 30 dB — the only regime where
rank-2 is even beneficial. Memory: [[38843-csi-alignment]] (Tier-4 block, the NEGATIVE result).

**Self-contained pipeline** (`build_multitask_feeds` assumes rank-1, so it's not retrofitted): load dual-pol H
(M,2,64,64) → per-layer SVD precoders V = `precoding_layers_repr` (M,R,64,64) → angular-DFT + per-(UE,layer)
normalize → train ONE shared CsiNet+ AE (`PrecoderAE`) over the per-layer precoders (layers as samples, matched
code_bits, denoising at feedback_snr) = Option-1b rank-R AI feedback → reconstruct v̂_r (with an inverse-angular
transform `_inv_angular` back to antenna domain) → benchmark = Rel-16 Type-II applied PER LAYER at matched-ish
bits. Metrics: per-layer SGCS (`per_layer_sgcs`) + rank-2 MU-MIMO sum-rate (`rank2_mu_sumrate`, K dual-layer users,
the PRIMARY metric) + single-user rank-2 rate ceiling (`rank2_rate`), each vs Perfect-V and the rank-1 baseline.

**Result (TWO negatives — the honest closure of Tier-4).** On 10k dual-pol (az-235, 99.6% NLOS = the *favorable*
regime for rank-2), geo split, K=8 @30 dB:
1. **Rank-2 HURTS at MU load** — rank-2-vs-rank-1 gain is Perfect −34.6% / AI −41.8% / eType −39.8% @K=8. Eight
   users × two weak 2nd layers spend power on a marginal layer while adding MU interference; with rank ADAPTATION
   this floors at 0 (just pick rank-1), so rank-2 is neutral-to-harmful here — the single-user +22% ceiling does
   NOT survive multi-user scheduling.
2. **AI ≈ eType-II at rank-2** (MU r2 6.23 vs 6.37, eType nominally AHEAD at ~4.3× fewer bits) — the same rank-1
   verdict (AI-CSI neutral vs a faithful standard baseline) carries to rank-2.

Interpretation: **Munich macro-NLOS + a 2-port UE vs a 64-antenna gNB is EFFECTIVELY RANK-1** — the marginal 2nd
layer ($\sigma_2/\sigma_1$ median ~0.12) plus MU interference make rank-2 counterproductive. This is a physical finding (verified
not a modeling artifact), not a bug. The infra (dual-pol data-gen, `precoding_layers_repr`, `per_layer_sgcs`,
`rank2_mu_sumrate`) is built + validated and transfers to a scene with real rank-2 structure. **NEGATIVE ×2.**

**Run:** `mamba run -n venv python exp/exp_csi_rank2.py --data_dir data/rt_munich_64ant_10000ue_dualpol --code_bits 4 [--smoke]`
→ `results/csi_rank2/csi_rank2.json`.

**— End of Batch B (CSI feedback / §4c). Next: Batch A + D + G (loc levers, flow decoder, temporal).**

# Part 2 — Batch A: localization scaling / levers

## Topic 47 — `exp_loc_dedicated.py`: "bit 6c" — price of free positioning (RESULT: POSITIVE — the 1024b codeword ≈ full-CIR upper bound, price ≈ ZERO)

**The question.** Direct-AI positioning from the comms codeword is "free" (zero incremental RS) — but how much
loc accuracy does that compression COST vs a dedicated full-CIR input? Three loc-only arms, same data/split/loc-head,
differing ONLY in the loc INPUT: **A codeword** (`loc_source="bottleneck"`, code_bits=4 → position from the
1024-bit compressed codeword the UE already feeds back = zero-RS, the thesis core); **B full_channel**
(`loc_source="channel"`, a raw MLP on the ~8192-dim channel — kept as a documented CONTRAST, NOT a valid upper
bound: it has no conv prior, so if it loses that's the MLP's weakness, not less info); **C full_channel_conv**
(`loc_source="channel_conv"`, the full channel through a conv front-end MIRRORING the encoder's stack but SKIPPING
the lossy bottleneck+quantization = the spec-faithful full-CIR direct-AI-positioning UPPER BOUND, TR 38.843 §6.4.1).
Arm C gives the loc head the SAME conv inductive bias as the codeword arm, isolating INFORMATION as the only
variable. Gap A→C = the price of zero-RS positioning. Geographic split = honest generalization. Memory: [[38843-csi-alignment]]
(bit 6c block), [[localization-analysis]], [[identifiability-diagnostic]].

**Result (POSITIVE — free ISAC ≈ free lunch).** 10k los15, geo, 120ep: **codeword MAE 24.8 / p50 16.4 / p90 49.2 ;
full_channel_conv (upper bound) MAE 24.0 / p50 16.6 / p90 51.4 ; full_channel raw-MLP (invalid) MAE 40.6 / p50 30.1 /
p90 83.9.** PRICE OF FREE POSITIONING (codeword − upper bound) = **p50 −0.2 m / p90 −2.2 m ≈ ZERO.** Two conclusions:
(1) the conv prior WAS the missing piece — the raw MLP's 40.6 m was a capacity artifact, NOT missing information;
(2) the compressed 1024b codeword MATCHES the full-CIR upper bound → the zero-RS feedback codeword is
positioning-information-near-sufficient vs a dedicated full-CIR input. This is the single-gNB version of the
`channel_conv` multi-gNB ceiling (Topic 36/35). **POSITIVE.**

**Run:** `mamba run -n venv python exp/exp_loc_dedicated.py --data_dir <…los15> --epochs 120 [--split_mode geographic]`
→ `results/loc_dedicated/loc_dedicated_results.json`.

## Topic 48 — `exp_contrastive_loc.py`: supervised charting/contrastive spatial loss (RESULT: NULL at scale)

**The idea and why it failed.** The identifiability diagnostic said the loc floor is a REPRESENTATION-generalization
gap (channel-distance is not monotonic in spatial distance off the training grid), so a loss that forces the loc
embedding's geometry to match physical space — channel charting — is the theoretically on-target lever. This script
trains, on the geographic split, a control (`loc_contrast_weight=0`, reproducing the ~20 m baseline under the same
code) and contrastive arms at several weights (`charting_loss` in `multitask_train`, a scale-normalized pairwise
distance-preservation term), all else identical; the gap vs control = the charting effect. Memory: [[thesis-roadmap]]
(TESTED→NULL AT SCALE), [[identifiability-diagnostic]], [[code-vs-literature-audit]].

**Result (NULL).** At 100k scale the contrastive/charting loss added here gives ≈0 improvement over the control. The
important nuance (recorded in `code-vs-literature-audit`): this `charting_loss` is actually **supervised metric
learning** — it builds its distance targets from GROUND-TRUTH xy, so it is NOT channel charting (which is defined
label-free). That mis-scoping is what `exp_charting_faithful` (Topic 49) later corrects. As implemented here, the
lever is NULL — one of the two dropped loc ideas (#1 self-aided + charting both negative). **NULL.**

**Run:** `mamba run -n venv python exp/exp_contrastive_loc.py --data_dir <…los15> --epochs 120 --weights 0.3,1.0,3.0`
→ `results/contrastive_loc/10k/contrastive_loc.json`.

## Topic 49 — `exp_charting_faithful.py`: FAITHFUL (label-free) channel charting (RESULT: POSITIVE in direction — CC beats supervised at low label budgets, proof-of-concept)

**The re-test.** Topic 48's charting loss used ground-truth xy → supervised, not CC. Channel charting is DEFINED
label-free (Studer 1807.05247; Ferrand 2005.12242 "self-supervised"). This script implements CC faithfully and
tests where it actually earns its keep — the LABEL-SCARCE regime. A small conv `ChartEncoder` is trained with a
**Siamese/MDS distance-preservation loss** (`siamese_loss`) whose dissimilarity is the metric-free
CSI-CORRELATION $d_{ij} = 1 - |\langle h_i,h_j\rangle|$ (`csi_dissim`, NEVER xy); it runs **transductively** over train ∪
held-out(target)-region channels, all UNLABELED, so the embedding can organize the held-out block via channel
similarity; then a linear chart→xy map is fit on k labeled TRAIN anchors (`fit_linear`) and applied to the
held-out chart. Arms per label budget k: supervised(k) (same encoder, MSE-to-xy on k labels), charting(k)
(label-free CC + k anchors for alignment), supervised(all). Also reports **trustworthiness/continuity** (`tw_ct`,
Studer §III) — CC's native quality metric. Memory: [[code-vs-literature-audit]] (faithful CC re-test), [[identifiability-diagnostic]], [[references-and-prior-art]].

**Result (POSITIVE in direction — but proof-of-concept).** 100k, geo split: faithful label-free CC BEATS supervised
at matched LOW label budgets, gap shrinks with labels — MAE 103.8 vs 132.1 m (k=50, Δ−28.3), 93.9 vs 123.4 (k=100),
~95 vs ~124 (k=200/500), 95.9 vs 110.0 (k=1000); TW/CT 0.77/0.81. So the earlier "charting NEGATIVE" was
MIS-SCOPED — done faithfully it shows the label-efficiency win. **Caveats (don't oversell):** (1) tiny ChartEncoder
on an 8k/2k subset → absolute MAE 53–132 m, FAR worse than the real CsiNet+ loc (~16–20 m geo); (2)
supervised(all)=53.3 m beats charting at any k → CC's value is label-EFFICIENCY, not beating full supervision; (3)
multi-gNB already won the loc lever, so this is a DIFFERENT (deployment-cost / label-scarce) contribution.
**POSITIVE (direction) / proof-of-concept.**

**Run:** `mamba run -n venv python exp/exp_charting_faithful.py --data_dir <…los15> [--budgets 50,100,200,500,1000 --smoke]`
→ `results/charting_faithful/charting_faithful.json`.

## Topic 50 — `exp_external_prior.py`: external (GPS) position prior fusion (RESULT: POSITIVE — helps at every σ; the clean close to the self-aided #1 NEGATIVE)

**The question.** Roadmap #1 (self-aided ISAC) fed the model's OWN round-1 estimate back as a prior and gained ~0 —
the self-derived prior carried no info the codeword lacked. FLnet's coarse-GPS-aided variant instead fuses an
EXTERNAL ~5 m prior. This isolates the difference: SAME prior-fusion architecture (decoder residual + loc-head
input), only the prior's INDEPENDENCE changes. It sweeps the prior accuracy `gps_sigma_m` (0=oracle … 50 m coarse)
and trains a geo-split joint model at each point vs a no-prior control, on two axes — LOC (the crossover σ where
CSI+prior beats BOTH CSI-alone and prior-alone = genuine fusion; prior-alone MAE $\approx 1.2533\,\sigma$, Rayleigh) and RECON
(does knowing position improve reconstruction?). Memory: [[self-aided-probabilistic-pareto]] (#1b block), [[references-and-prior-art]], [[localization-analysis]].

**Result (POSITIVE — the #1↔#1b contrast is the thesis point).** geo split, loc MAE: control (CSI-only) 29.4 →
σ=0 (oracle) **7.4** (−75%), σ=1 7.3, σ=5 13.4, σ=10 16.7, σ=20 20.5, σ=50 **26.2** (GPS-only ref σ50=62.7).
Three findings: (1) an EXTERNAL prior HELPS localization at EVERY σ — even a coarse 50 m prior cuts loc 29.4→26.2 —
the DIRECT OPPOSITE of self-derived #1 (+0.0%); so the active ingredient is the prior's INDEPENDENCE, not the
fusion architecture (identical here). This is the clean close to #1: "GPS-aided ISAC's gain is the externality of
the side-info." (2) Genuine sensor FUSION (fused < both CSI-only AND GPS-only) only when the prior is COARSE (σ≥20)
— when fine, the simple concat-fusion UNDER-uses it (floors ~7 m even with a perfect prior, because the prior is 3
of ~259 head features → diluted; a residual/passthrough fusion is the fix, future work). (3) RECON is FLAT across
all σ at this high feedback rate (see Topic 51 for the low-budget resolution). **POSITIVE (loc).**

**Run:** `mamba run -n venv python exp/exp_external_prior.py --data_dir <…los15> --epochs 120 [--sigmas 0 1 5 10 20 50 --residual]`
→ `results/external_prior/10k/external_prior.json`.

## Topic 51 — `exp_prior_recon_budget.py`: does the prior help RECON at low feedback budget? (RESULT: REFINED — rate-dependent, small gain, FLnet-consistent in direction)

**The question.** Topic 50 found ZERO prior→recon gain at the high continuous rate, but FLnet Table VIII shows a
~1.1–1.5 dB gain that GROWS as the bit budget shrinks. Hypothesis: our null is a HIGH-RATE artifact. This sweeps
the feedback budget (`code_bits` → $\text{encoded\_dim}\cdot\text{code\_bits}$ bits) and, at each budget, trains WITH vs WITHOUT a fixed
coarse ($\sigma=5$ m) prior, comparing recon NMSE: $\Delta\text{Recon}(\text{budget}) = \text{NMSE}(\text{prior}) - \text{NMSE}(\text{no-prior})$. Memory:
[[self-aided-probabilistic-pareto]] (resolution block), [[references-and-prior-art]].

**Result (REFINED, not cleanly resolved).** geo 10k, σ=5 m: ΔRecon by feedback bits = 256b −0.34 | 512b −0.42 |
1024b −0.89 dB; continuous ≈0. (a) CONFIRMED the coarse claim: quantizing the codeword turns ON a nonzero
prior→recon gain that is ~0 at the high continuous rate → the original null WAS rate-dependent (FLnet-consistent in
DIRECTION). (b) BUT my prediction "gain grows as bits DROP" was WRONG — within the quantized range the gain is
LARGEST at 1024b, smallest at 256b (opposite trend; the script's printed "more negative as bits drop" is a
hardcoded string, NOT the data — a caveat worth noting). (c) Gain small everywhere (≤0.9 dB vs FLnet's 1.1–1.5) →
our dense-RT-scattering/indoor scene makes position a WEAK channel predictor. (d) Confound: at 256b the quantized z
is so crushed the decoder residual may under-exploit the prior (same dilution as the loc side). **REFINED /
weak-POSITIVE (direction).**

**Run:** `mamba run -n venv python exp/exp_prior_recon_budget.py --data_dir <…los15> --epochs 120 --code_bits 1 2 4 --gps_sigma_m 5`
→ `results/external_prior/recon_budget/recon_budget.json`.

## Topic 52 — `knn_localization.py`: the representation-vs-regressor diagnostic (RESULT: representation/data-limited, net beats KNN ~3×)

**The question.** Is the loc error from a jagged/overfit NETWORK, or from a REPRESENTATION where position-nearby UEs
are not feature-nearby (NLOS ambiguity)? KNN regression directly on the normalized angle-delay CSI gives the
interpolation floor of the input representation, independent of any network: KNN ≪ net ⇒ the net overfits (a
smoother regressor wins); KNN ≈ net ⇒ representation/data-limited (need more data or better features, not a better
regressor). A script (not argparse — runs on `data/rt_munich_64ant_2000ue`), it standardizes features on train,
reports KNN(CSI) at k=1/5/10 and an **oracle** = the label of the spatially-closest train UE (`nn_sp`) = the floor
a perfect CSI-fingerprint (CSI distance == spatial distance) could reach, plus the spatial nearest-train-neighbor
distance (how dense the training grid is). Memory: [[localization-analysis]], [[identifiability-diagnostic]].

**Result.** The trained net beats KNN-on-CSI by ~3× — so the representation the net LEARNS is materially better than
raw CSI distance (the raw angle-delay metric is not monotonic in space off-grid), and the gap to the spatial-oracle
floor is the data-scaling headroom. Confirms the loc bottleneck is representation/data, not regressor smoothness —
the finding that steered the levers toward more data / better representation / new information (multi-gNB) rather
than capacity. **Diagnostic (informs the loc-lever direction).**

**Run:** `mamba run -n venv python exp/knn_localization.py` (prints only; edit `DATA` to change the dataset).

## Topic 53 — Thin `train_multitask` runners + the bandwidth data-gen (batched: data-scaling curve, sweeps, honesty checks)

These ten scripts are thin wrappers that call `train_multitask` (or generate RT data) with a fixed config to
produce ONE curve/point each — no new mechanism, so they're summarized together. All CsiNet+, eta=1/32, seed 42
unless noted. They collectively establish the **data-scaling curve** and the operating-point choices the headline
models inherit. Memory: [[localization-analysis]], [[thesis-roadmap]], [[simulation-audit-caveats]] (geo split), [[los-coverage-orientation]].

- **`exp_100k.py`** — two single-task 100k runs: loc-only → `loc_best_100k.pt` (the data-scaling endpoint) and
  recon-only → `recon_best_100k.pt` (feeds `beamforming_eval`). Single-task deliberately, to avoid the ~6 m negative
  transfer joint training showed. Prints the scaling ladder (2k=45.2 → 10k=18.8 → 20k=10.7 → 40k=6.3 m MAE).
- **`exp_joint_100k.py`** — the actual unified ISAC model at 100k (one encoder → Head A recon + Head B loc,
  uncertainty weighting + recon warm-up); re-checks negative transfer vs single-task baselines (loc 4.6 m / p50 3.1;
  recon −8.45 dB / ρ 0.86 = 88% of perfect). Produces `joint_best_100k.pt`, the checkpoint `isac_frontier` uses.
- **`exp_final_loc.py`** — the "final loc push": 20k & 40k trained 250 epochs (the 120ep runs were still descending),
  saving best ckpts + the full data-scaling curve.
- **`exp_backbone_data.py`** — data-scale × backbone (csinet vs transformer) loc-only grid; tracks the ~15×
  train↔test generalization gap as it closes with data. (Transformer/Swin later dropped — CsiNet+ locked.)
- **`exp_eta_sweep.py`** — loc vs compression ratio $\eta$ (encoded_dim 128…2048, $\eta=1/64\dots1/4$); doubles as the "error vs
  feedback overhead" figure. Confirms loc is weakly $\eta$-dependent (the decoupling of Topic 42).
- **`exp_regularization.py`** — loc-head dropout × weight-decay grid to test whether stronger regularization closes
  the ~6× generalization gap without more data (it doesn't materially — the gap is representation, not overfit slack).
- **`exp_loc_weight_sweep.py`** — fixed-λ recon↔loc Pareto sweep (loss $= \lambda_{\text{rec}}\, l_{\text{rec}} + l_{\text{loc}}$); tests whether
  re-balancing toward loc beats uncertainty weighting's operating point. Anchors: loc-only 3.9 m, joint-uncertainty
  −9.05 dB/5.4 m (balanced), joint-staged −9.52 dB/9.2 m (recon corner), recon-only −9.57 dB.
- **`exp_geographic_split.py`** — the **spatial-leakage honesty audit** (more than a trivial runner): random vs
  GEOGRAPHIC split (25 m grid cells + 5 m guard band so no test UE is within 5 m of train), identical config
  otherwise. The gap = how much ~1 m-spacing interpolation inflated the headline numbers; this is why the loc-lever
  experiments default to `split_mode="geographic"`. Lowers the numbers on purpose = a defensible generalization claim.
- **`exp_bandwidth_loc.py`** — trains loc-only at 200/400 MHz (n78 carrier aggregation) vs the 40k @100 MHz baseline
  (6.3 m / p50 4.1) to isolate the bandwidth-limited (delay-resolution $c/B$: 3.0→1.5→0.75 m) nature of NLOS loc.
- **`rt_bandwidth_sweep.py`** — the DATA-GEN counterpart: generates the 40k-UE RT datasets at 200/400 MHz (finer
  delay bins, n_taps stays 64, everything else identical to 100 MHz) that `exp_bandwidth_loc` consumes.

**Run (example):** `mamba run -n venv python exp/exp_100k.py` (each is self-contained; the sweeps print a table,
the 100k/joint runners save checkpoints under `checkpoint/`).

**— End of Batch A. Next: Batch D (generative flow decoder, NEGATIVE cluster).**

# Part 2 — Batch D: the generative flow-decoder cluster

Context for the whole cluster: Topic 45 (beam-loss) proved a precoding-aware LOSS on a deterministic decoder can't
beat MSE — the centroid collapse is ARCHITECTURAL. Park et al. (arXiv 2605.08628) propose the fix: a BS-side
GENERATIVE (flow-matching) decoder that samples the posterior $p(h|z)$ instead of returning its mean, preserving the
inter-user geometry RZF needs. These scripts test that fix. Bottom line: **the wideband result is a
NEGATIVE-that-was-RETRACTED** — the flow code is correct (the mechanism reproduces in the paper's regime), but our
wideband/high-rate setup either leaves no posterior room or hit a conditioning bug, so it's honest **OPEN FUTURE
WORK, not "tried and failed".** Memory: [[matched-overhead-classical-vs-dl]] (the full flow arc), [[code-vs-literature-audit]] (flow faithfulness), [[references-and-prior-art]].

## Topic 54 — `exp_flow_decoder.py`: the BS-side flow-matching decoder (RESULT: refiner ≈ identity NEGATIVE; direct-decoder RETRACTED as an invalid test)

**What it trains.** Freeze the MSE front end (encoder+decoder = D0), then learn a flow-matching vector field
(`flow_decoder.FlowRefiner`) that transports $\bar{h}=D_0(z)$ toward the feedback-conditioned channel distribution $p(h|z)$.
Two modes: **refiner** (deterministic ODE from $\bar{h}$, $\varepsilon=0$, posterior-GUIDED) and **direct** (Gaussian-prior init + random
$\varepsilon$ = true posterior SAMPLING). Evaluated at the matched-overhead (post-hoc 4-bit quantized ~1024 b) operating point —
where the posterior is broadest and a generative gain is most likely — vs DL-MSE and faithful eType-II.

**Results (the nuanced part — read carefully before citing).**
- **Refiner = NEGATIVE (identity collapse):** DL-flow 79.8% ≈ DL-MSE 79.9% (Δ−0.1 pp) vs eType-II 90.2%. The
  flow-match loss pinned at the $\sigma_0^2$ noise floor from ~epoch 11 → the learned field ≈0 at the $\bar{h}$ start, so the ODE
  just reproduces $\bar{h}$. The refiner can't escape the centroid either — but this is *interpretable*: a narrow high-rate
  posterior leaves no room to improve an already-good MSE estimate (the paper's refiner helps because their MSE
  baseline is bad + posterior broad).
- **Direct decoder = ⚠️ INVALID / RETRACTED, not a refutation.** It gave MU-MIMO 37.8% with recon NMSE **+1.8 dB**
  (error > signal = off-manifold garbage). But the paper's flow reconstructs at ≈−4.7 dB (on-manifold), so our
  generative model was BROKEN/underpowered — it fails a step BEFORE the phenomenon they study even applies. So this
  is NOT a valid test of the generative hypothesis. Do NOT cite as "generative fix fails." **RETRACTED.**

The regime mismatch explains it: paper = narrowband 64-dim h, tiny L=8 latent, 16–48 b (broad posterior), 100k data,
N_step=4, and a BAD MSE baseline; ours = wideband 8192-dim angle-delay image (~128× larger generative task), 1024-b
narrow posterior, 10k data. **NEGATIVE (refiner) + RETRACTED (direct).**

**Run (GPU):** `mamba run -n venv python exp/exp_flow_decoder.py --epochs 150 --code_bits 4 --front_end results/beam_loss/10k_los15/dl_mse.pt`
→ `results/flow_decoder/…/flow_decoder.json + flow_{mode}.pt`.

## Topic 55 — `exp_flow_narrowband.py`: the decisive diagnostic — reproduce the paper in ITS regime (RESULT: flow code is CORRECT; the NMSE↛sum-rate mechanism REPRODUCES)

**Why it exists.** To decide whether `flow_decoder.py` is BUGGY or the wideband/high-rate task is just harder, this
reproduces Park et al. in their OWN regime: narrowband single subcarrier → a 64-dim spatial channel on the 8×8 UPA,
a tiny MSE front-end AE (`NarrowbandAE`, $L=8$, 4-bit = 32 b/UE, broad posterior), and the SAME `FlowRefiner(mode="direct")`
code on the 8×8 antenna image. If the flow reconstructs on-manifold and gains SUM-RATE over MSE → the code works and
wideband was just harder; if it produces +1.8 dB garbage again → a bug. Memory: [[matched-overhead-classical-vs-dl]] (diagnostic block).

**Result (the code is CORRECT, mechanism reproduced).** 300 ep: K=4/32b MSE 60.2% ≈ Flow 60.5% (TIE, on-manifold,
NMSE −6.47 vs −6.43); **K=8/32b MSE 44.9% (−6.47) vs Flow 47.1% (−6.42) — FLOW WINS +2.2 pp with WORSE NMSE = the
paper's exact NMSE↛sum-rate signature, REPRODUCED**; K=8/16b flow worse (too coarse). Conclusions: (1) the flow code
is correct (reconstructs on-manifold, NMSE ≈ MSE, not the wideband +1.8 dB garbage); (2) the wideband failure was
scale/conditioning, NOT a bug or a refutation; (3) the generative mechanism is REAL and grows with K
(interference-limited), matching the paper. Gain is small (+2.2 pp vs their 2.4×) due to scale (10k/modest model).
**POSITIVE (validates the code + mechanism) — which is what makes the wideband negative a RETRACTION, not a result.**

**Run (GPU):** `mamba run -n venv python exp/exp_flow_narrowband.py --epochs 200` (self-contained, loads RT shards directly).

## Topic 56 — `eval_flow_samples.py`: multi-sample re-eval of a trained flow decoder (RESULT: probes whether the gain is even IN the posterior)

**What it does.** The main eval scores the direct decoder with ONE seeded posterior draw per UE, but a single random
draw of $p(h|z)$ has variance — weak evidence for a NEGATIVE. This re-runs a SAVED checkpoint at matched overhead vs
DL-MSE and reports four numbers: single-sample (seed 0, = the main eval), **random-draw mean ± std over S draws**
(the DEPLOYABLE expectation — BS picks one sample, no oracle), **max over S draws** (a NON-deployable upper bound:
"is the gain even IN the posterior?"), and the **sample-MEAN reconstruction** (average draws then precode; should ≈
DL-MSE, since the mean collapses geometry = a sanity check). The decision logic: mean>DL-MSE = deployable gain;
max>DL-MSE>mean = gain in the posterior but needs SELECTION; even max≤DL-MSE = the posterior really has no gain at
this operating point (the negative stands, noise/overhead-limited). Memory: [[matched-overhead-classical-vs-dl]].

**Result.** Consistent with the cluster verdict — at the wideband 1024-b operating point the posterior is too narrow
(and the wideband model too weak) for even the max-of-draws to clear DL-MSE, so the deployable mean doesn't help.
This is the honesty tool that prevents over-reading a single unlucky sample; combined with Topic 55 it supports
"open future work" rather than a hard negative. **Diagnostic (supports the RETRACTED reading).**

**Run (GPU):** `mamba run -n venv python exp/eval_flow_samples.py --out_dir <flow run dir> [--n_samples S]`.

## Topic 57 — Flow diagnostics: `_diag_flow_cond.py` + `_eval_flow_nsteps.py` (batched — they FOUND the wideband root cause)

Two small no-retrain probes on a saved flow checkpoint:
- **`_diag_flow_cond.py`** — the decisive one. Probes the trained EMA ckpt for the wideband failure mode: (1) output
  norm before unit-Frob (is the ODE on the unit-Frob manifold?), (2) ρ(h_flow, h_true) (any channel info?), (3)
  **z-sensitivity: real z vs SHUFFLED z** (is the field conditioning on z at all?), (4) an n_steps sweep. This is
  what FOUND the root cause: ρ(h_flow,h_true)=0.016 AND shuffled z gave the SAME output (0.015) ⇒ **the field was
  IGNORING z entirely** — a missing conditioning mechanism (FlowVectorField injected z only once as a global FiLM
  scale/shift; the paper §III-D requires z concatenated at input AND reintroduced at multiple resolutions). A single
  global vector can specify a 64-px narrowband image but is far too weak to paint the 4096-px wideband map. So the
  wideband failure was a fixable conditioning bug, not a capacity wall — reinforcing "open future work."
- **`_eval_flow_nsteps.py`** — cheap ODE-step sweep {4,10,50,100} on the saved direct-decoder ckpt, reporting MU-MIMO
  % and recon NMSE: rules OUT under-integration as the cause (the sweep was flat), pointing at the model/conditioning
  instead. Hard-wired paths (DATA/FE/FLOW constants).

**Run:** `mamba run -n venv python exp/_diag_flow_cond.py --ckpt <flow_direct.pt> --prior_std 0.01105` ·
`mamba run -n venv python exp/_eval_flow_nsteps.py`.

**— End of Batch D (flow decoder). Next: Batch G (temporal / tracking).**

# Part 2 — Batch G: temporal / tracking

## Topic 58 — `diag_error_autocorr.py`: Tier-0 temporal-lever proof — the error-field variogram (RESULT: 75% of error is a smooth bias field → temporal ceiling ~13% RMS)

**The question, answered cheaply on STATIC data (no trajectory gen).** Does temporal information (tracking a moving
UE's estimates) have ANY room to help localization? That reduces to one measurable property of the error field
$e_i = \text{pred}_i - \text{true}_i$: are nearby UEs' errors spatially UNCORRELATED (white jitter → a motion filter averages them
$\sim 1/\sqrt{N}$, temporal helps) or CORRELATED (a smooth bias field → filtering passes it straight through, temporal can't
help)? It measures the empirical **variogram** $\gamma(d) = 0.5\,\mathbb{E}[\lVert e_i - e_j\rVert^2 \mid \lVert p_i - p_j\rVert \approx d]$: nugget $= \gamma(d\to 0) =$
spatially-uncorrelated (REMOVABLE) variance; sill $= \gamma(d\to\infty)$ = total variance; range = the bias correlation length.
The nugget/sill ratio is the CEILING on any temporal smoother. Replays the EXACT geographic-split held-out test set
so the error structure is genuine generalization error, not interpolation. Memory: [[temporal-tracking-lever]], [[identifiability-diagnostic]], [[self-aided-probabilistic-pareto]] (the σ-head it feeds).

**Result (mostly bias → small ceiling).** Only ~25% of the geo-split loc error variance is spatially uncorrelated;
the other ~75% is a smooth bias field with a ~37 m correlation length. So a smooth-motion tracker can remove at most
~13% RMS — the ~20 m geo floor is largely a bias field that temporal filtering won't move. This is the decisive
cheap diagnostic that BOUNDS the temporal lever before building any tracker, and it reinforces that new information
(multi-gNB), not filtering, is the real loc lever. **Diagnostic (bounds the temporal lever ≈ small).**

**Run:** `mamba run -n venv python exp/diag_error_autocorr.py --ckpt <geo_split ckpt> --data_dir <…los15>`.

## Topic 59 — `temporal_tracking.py`: Tier-1 Kalman/RTS tracking demonstrator (RESULT: confirms the Tier-0 bound; where the σ-head pays off)

**What it does.** Confirms Topic 58's bound with an actual filter and exercises the #5 σ-head. Steps: (1) replay the
geographic-split test set → per-UE (true xy, pred xy[, σ]); (2) synthesize constant-velocity trajectories by a
heading-constrained nearest-neighbour walk over the test point cloud (a moving UE visiting sampled positions); (3)
run a constant-velocity **Kalman filter + RTS smoother** on the per-snapshot estimates, with measurement noise R per
step = the σ-head's calibrated σ when the checkpoint is probabilistic (`loc_prob`), else a constant nugget-derived σ
— this is exactly where the decoupled-σ head pays off (calibrated σ → correct Kalman gain); (4) report raw vs
filtered vs smoothed error and the gain-vs-path-length curve against the +13% Tier-0 ceiling. Short paths (< bias
correlation length) should gain ~0; long paths (≫37 m, crossing decorrelated regions) approach the ceiling. Memory:
[[temporal-tracking-lever]], [[self-aided-probabilistic-pareto]].

**Result (confirms Tier-0; modest, honest-regime-dependent).** In the honest (geo-split, σ-head R) regime,
single-anchor tracking is modest — about **+19% RMS at the optimal/long-path end** (near the Tier-0 ceiling), vs a
misleadingly large **+51%** in the jitter-dominated random-split regime (where the error is more white so filtering
looks better). The takeaway: on static-derived trajectories, temporal tracking of a SINGLE anchor's estimates buys
little in the honest regime because the error is mostly correlated bias — which again points to multi-gNB (new
info) as the lever, with the σ-head feeding R when tracking is used. Full trajectory generation (real UE mobility)
is Phase 3. **Confirms the bound (temporal = modest single-anchor lever).**

**Run:** `mamba run -n venv python exp/temporal_tracking.py --ckpt <geo_split ckpt> --data_dir <…los15>`.

**— End of Batch G (temporal). Batches E/B/A/D/G done (Topics 34–59, 26 scripts). Remaining: Batch H (diagnostics), F (generalization), C (joint/schedule), I+J (validation/plumbing).**

# Part 2 — Batch H: diagnostics

## Topic 60 — `diag_identifiability.py`: THE decisive diagnostic — is the loc floor information or representation? (RESULT: REPRESENTATION — ambiguity ≈ 0, the net beats raw-channel 1NN)

**Why it's decisive.** Every loc-lever decision in the thesis hinges on ONE question: is the ~5 m (random) / ~20 m
(geographic) loc floor an INFORMATION limit (distinct positions produce near-identical observable channels → no
estimator can separate them) or a LEARNABILITY/REPRESENTATION gap (the position signal IS in the CSI, but the model
can't learn a map that generalizes across geography)? The answer routes the whole research program: representation
→ channel charting / contrastive loss is the cheap lever; information → multi-gNB / added diversity is the
(expensive) lever. Memory: [[identifiability-diagnostic]], [[localization-analysis]], [[thesis-roadmap]].

**Three estimator-INDEPENDENT measurements** (no network needed, though `--ckpt` optionally probes the learned code):
1. **Fingerprinting floor vs grid floor.** grid floor = oracle spatial-1NN (distance to nearest TRAIN UE in SPACE =
   best any fingerprint could reach given DB density); channel-1NN = spatial error of the nearest TRAIN UE in CHANNEL
   space under two similarities — magnitude-Euclidean (what KNN used) and the metric-free complex correlation
   $\rho=|\langle h_i,h_j\rangle|$. Net ≪ channel-1NN ⇒ the net learned a representation raw similarity misses ⇒ representation IS a lever.
2. **Intrinsic ambiguity = the information floor** (model- and metric-free): for each test UE, the max $\rho$ to any
   SPATIALLY-FAR UE (>far_m). A far UE with high $\rho$ is a confuser no receiver can resolve. Reports the fraction of UEs
   with $\rho_{\text{far}}$ above thresholds + the spatial distance to that confuser.
3. Both split by LOS/NLOS. Optional learned-codeword 1NN: does the model's OWN code make space-near ⇔ code-near?

**Decision rule (coded into the output):** channel-1NN ≈ grid floor & few far-confusers → representation-limited;
channel-1NN ≫ grid floor & many far-confusers → information floor.

**Result (DECISIVE — representation, not information).** The intrinsic ambiguity is ≈0 (very few far-confusers with
high ρ), and the trained net beats the raw-channel 1NN fingerprint by a wide margin → the position information IS in
the CSI; the floor is REPRESENTATION-generalization off the training grid, not a missing-information wall. This is
what originally UP-ranked channel charting as the lever — but the charting fix it motivated then tested NULL at 100k
(Topic 48), so the operative lever became NEW information (multi-gNB, Topic 36) after all. A clean example of a
diagnostic steering the program even when its first-suggested fix failed. **Diagnostic (DECISIVE).**

**Run:** `mamba run -n venv python exp/diag_identifiability.py --data_dir <…los15> [--split_mode geographic --ckpt <…> --net_mae 20]`
→ `results/identifiability/identifiability_{split}.json`.

## Topic 61 — `diag_sigma_calibration.py`: the #5 σ-head CALIBRATION figure generator (replaces `diag_self_aided.py`)

> **History:** the original `diag_self_aided.py` produced FOUR panels: **A Refinement** (round-1 vs round-2 loc
> CDF, self-aided-only, ≈0 gain) plus B/C/D. When the `self_aided` branch was removed, panel A went with it and
> the whole script was deleted; the σ-calibration panels B/C/D (KEEPER #5, independent of self-aided) were then
> **rebuilt as `diag_sigma_calibration.py`**.

Loads a probabilistic checkpoint (`loc_prob=True`; a plain-MSE ckpt is rejected — no σ), replays the exact
held-out split at a fixed eval SNR, and produces three panels proving the decoupled-σ head is CALIBRATED:
- **B Calibration** — predicted radial σ (m) vs actual RMS error (m), binned by σ quantile, against the $y=x$
  ideal, with Pearson + Spearman $\rho$ and a binned $|\text{mean }\sigma - \text{rms err}|$ calibration error.
- **C σ by condition** — mean σ & median error split by LOS/NLOS and indoor/outdoor.
- **D σ vs path-gain** — mean σ & median error vs per-UE $10\log_{10}\lVert H\rVert^2 = 20\,\text{log\_mag}$.

Radial σ combines the per-coord log-variances, $\sigma_{\text{rad}}=\sqrt{\sigma_x^2+\sigma_y^2}$ (meters, via the
normalized→meter span). Maps onto the TR 38.857 sec 9 Protection Level (a trustworthy per-fix σ is what lets a
served position carry an error bound). Outputs `diag_sigma_calibration.{png,json}`.
**Smoke-tested** on `joint_nll_decoupled_100k_los15` (n=9968, eval SNR 10 dB): loc p50 $6.1$ m, mean σ $7.4$ m,
Pearson $(\sigma,\text{err})=0.32$ / Spearman $0.33$, binned calibration error $2.97$ m, monotone B-curve, NLOS $\sigma >$ LOS,
σ rising as path-gain falls — all the calibrated-behavior signatures. Memory: [[self-aided-probabilistic-pareto]].
**Diagnostic.** **Run:** `mamba run -n venv python exp/diag_sigma_calibration.py --ckpt <prob ckpt> --data_dir <…los15> --snr_val 10`.

## Topic 62 — `diag_error_breakdown.py`: the "difficulty taxonomy" (RESULT: diagnostic — honest hard-scene characterization)

Loads a trained ckpt, replays the held-out split, and breaks loc MAE + recon NMSE down by **LOS/NLOS,
indoor/outdoor, distance-to-gNB, and path-gain** (link-budget SNR proxy). Turns the headline "4.58 m" into an honest
characterization of WHERE error comes from — and frames it against FLnet's 0.5 m in a near-bijective gridded street
(our dense-urban NLOS scene is genuinely harder). Points at where to focus effort. Memory: [[localization-analysis]],
[[los-coverage-orientation]]. **Diagnostic.**
**Run:** `mamba run -n venv python exp/diag_error_breakdown.py --ckpt <joint ckpt> --data_dir <…los15>`.

## Topic 63 — `diag_los_coverage.py`: azimuth LOS-coverage scan (RESULT: orientation lever — az~60° gives ~50% LOS vs 1.4% at az=235)

**What it answers.** The UE sampling wedge is tied to `gnb_azimuth_deg` and the LOS flag is purely geometric
(first-path delay $\approx \lVert\text{gnb}-\text{ue}\rVert/c$), so rotating the boresight re-samples the UEs into a new slice of the city and the
LOS fraction is set by which buildings sit in that slice. This sweeps the boresight over 360° and reports per
direction the reached/indoor/LOS fractions, to pick an orientation with a richer LOS/NLOS mix. Cheap: it needs only
ray PATHS (first-path delay), NOT the CFR over 1024 subcarriers, so it skips `_cfr_chunked` entirely. Memory:
[[los-coverage-orientation]]. **Result:** the default az=235 points into the dense interior = only 1.4% LOS (the
LOS-dead half); az≈60° yields ~50% LOS — a cheaper way to get a LOS/NLOS mix than a tri-sector build. This diagnostic
chose the los15 dataset orientation. **Diagnostic (orientation lever).**
**Run:** `mamba run -n venv python exp/diag_los_coverage.py --n_az 12 --n_per 150`.

## Topic 64 — `diag_rank2_feasibility.py`: does Munich RT yield usable rank-2 channels? (RESULT: MARGINAL — motivated the Topic 46 rank-2 study, and its negative)

**What it probes.** Tier-4 (rank>1) only pays if real UEs have a usable 2nd spatial layer. A dual-polarized UE (V+H,
2 ports) is the canonical rank-2 source: the two pol ports see the same geometry but decorrelate through cross-polar
coupling + angular spread. Without touching the data generator, it reuses `build_scene`, overrides `scene.rx_array`
to dual-pol, traces a small UE batch, and measures per UE (split LOS/NLOS): **$\sigma_2/\sigma_1$** (2nd-vs-1st singular-value
ratio = rank-2 strength) and **layer-2 capacity share** at a nominal SNR (the operational payoff). Memory: [[38843-csi-alignment]].
**Result (MARGINAL, physical):** $\sigma_2/\sigma_1$ median ~0.12–0.14; the rank-2-vs-rank-1 capacity gain is NLOS 10 dB −22% /
20 dB −2% / 30 dB +22% (LOS weaker) — rank-2 only pays at HIGH SNR, and NLOS depolarizes more (our az-235 99.6%-NLOS
data is the favorable regime). This decided that the rank-2 study should run at 30 dB and predicted its negative
(Topic 46). **Diagnostic (feasibility → MARGINAL).**
**Run:** `mamba run -n venv python exp/diag_rank2_feasibility.py [--n_ue 80 --n_sub 128 --pol cross]`.

## Topic 65 — Smaller diagnostics: `diag_sparsity_stats`, `diag_los_confound`, `diag_delay_coverage`, `diag_localization` (batched)

Four compact, self-contained probes (no argparse for two of them):
- **`diag_sparsity_stats.py`** — backs the recon claim that LOS-richer data compresses ~1 dB better: per UE, k90 =
  #angular-delay coefficients holding 90% of the energy (smaller = sparser). Aggregates over LOS vs NLOS samples
  (mean/median/quartiles + histogram). Confirms LOS channels are sparser in angular-delay (single dominant path) →
  more compressible. Memory: [[realistic-impairments-scope]], [[simulation-audit-caveats]].
- **`diag_los_confound.py`** — quantifies the spatial-LOS confound with NO GPU/model: since LOS UEs cluster
  spatially (the LOS flag correlates with a [X,Y] region), a model could "localize" just by detecting LOS-ness.
  Reports per-class centroids/spread, and `mae_label` (predict each UE's CLASS-centroid via its LOS flag) vs
  `mae_global` (global centroid); the gap = positional info in the LOS flag ALONE. The trained model beating
  `mae_label` by a lot = the channel carries real positional info beyond the LOS-region prior. Memory: [[simulation-audit-caveats]].
- **`diag_delay_coverage.py`** — checks whether higher bandwidth (fixed n_taps=64) truncates multipath energy: if
  the 64-tap window shrinks with B (192 m@100 MHz → 48 m@400 MHz), the 400 MHz set's last taps should still hold
  energy. Reports per-tap energy + fraction in the last 8/16 taps (the honesty check behind the bandwidth-loc study,
  Topic 53). Memory: [[localization-analysis]].
- **`diag_localization.py`** — the earliest "what limits loc?" probe: trains a loc-only model on 2k and reports
  train-vs-test MAE (overfit/data-limited vs underfit/model-limited), test MAE across SNR (noise vs model/data), and
  the centroid-guess floor. The diagnostic that first framed loc as data-limited (superseded by `knn_localization`
  + `diag_identifiability`). **Diagnostics (supporting evidence).**

**Run:** `mamba run -n venv python exp/diag_sparsity_stats.py --data_dir <…los15>` ·
`… exp/diag_los_confound.py --data_dir <…>` · `… exp/diag_delay_coverage.py` · `… exp/diag_localization.py`.

**— End of Batch H (diagnostics). Next: Batch F (cross-scene / cross-simulator).**

# Part 2 — Batch F: cross-scene / cross-simulator generalization

## Topic 66 — `cross_scene_eval.py`: Munich→Paris zero-shot + few-shot (RESULT: loc fingerprint COLLAPSES zero-shot, recon transfers PARTIALLY, both re-instantiate with few-shot — closes the single-scene caveat)

**The question.** The identifiability diagnostic predicts single-snapshot loc is a SCENE-SPECIFIC fingerprint (should
COLLAPSE zero-shot across scenes), while CSI reconstruction rides on angular-delay sparsity that is scene-AGNOSTIC
(should degrade-but-RECOVER). This tests both by evaluating a Munich-trained ISAC model on Paris (etoile), then a
few-shot fine-tune curve quantifies how much target-scene data buys each head back — the practical "cheap
re-instantiation via the RT digital twin" boundary, and the answer to the single-scene scope caveat. Memory:
[[cross-scene-generalization]], [[identifiability-diagnostic]], [[simulation-audit-caveats]].

**Protocol.** zero-shot: load the Munich ckpt, run inference on the etoile geo-split test set. few-shot: warm-start
from the same ckpt, fine-tune on N etoile TRAIN samples for a few epochs, re-eval the SAME etoile test set, sweep N.
All metrics split LOS/NLOS (scenes' aggregate LOS ratios differ, so matched conditions are compared). recon NMSE is
per-sample normalized (scene-agnostic/comparable); loc is reported in TARGET-frame meters (best-case affine
alignment via each scene's own min-max bounds — absolute cross-frame loc is undefined) AND in normalized [0,1] space.

**Result (POSITIVE for the framing — confirms the prediction).** Loc fingerprint COLLAPSES zero-shot (normalized
error ~0.5 = random-guess), while recon transfers PARTIALLY (only ~−2.5 dB, degraded but not destroyed) — exactly the
scene-specific-loc / scene-agnostic-recon split the diagnostic predicted. Both heads RE-INSTANTIATE with a little
target data: few-shot 5k → loc ~38 m / recon ~−4.1 dB. Conclusion: the digital-twin re-instantiation is cheap, and
the single-scene result generalizes with modest target-scene fine-tuning. **Closes the single-scene caveat.**

**Run:** `mamba run -n venv python exp/cross_scene_eval.py --ckpt <Munich joint ckpt> --src_data <…munich_los15> --tgt_data data/rt_etoile_64ant_10000ue`.

## Topic 67 — `exp_los_compare.py`: LOS-mix A/B (RESULT: LOS-richer data reconstructs ~1 dB better; loc gain partly a LOS-region confound)

Trains identical joint models (same backbone/η/epochs/seed) on baseline (az=235, ~0.5% LOS) vs los15 (az=170, ~17.8%
LOS) — only the boresight azimuth differs — and reports test recon NMSE + loc MAE/p50/p90 side by side (10k and 100k
groups). Result: the LOS-richer set reconstructs ~1 dB better (LOS channels are sparser/more compressible, backed by
`diag_sparsity_stats`, Topic 65). The loc looks better too, BUT the script itself flags the caveat: the LOS UEs are
spatially clustered (shoulder pointing), so part of the loc gain is "LOS marks a sub-region", not purely "LOS helps"
— quantified by `diag_los_confound` (Topic 65). Read with each set's own region size (different XY extents). Memory:
[[los-coverage-orientation]], [[localization-analysis]]. **POSITIVE (recon) / confounded (loc).**
**Run:** `mamba run -n venv python exp/exp_los_compare.py [--scale 100k --epochs 120]`.

## Topic 68 — `dm_scout_bs.py`: rank DeepMIMO scenes for spread-out base stations (RESULT: geometry-selection tool — city_16_SF best-spread, NYC clustered)

**Why it exists.** The NYC `city_0_newyork` multi-gNB A/B was NEGATIVE partly because its 3 BS cluster near scene
centre (tiny anchor-triangle → no triangulation diversity). This CPU-only tool downloads each candidate scene, reads
per-BS tx_pos + the UE-grid extent, and scores how well the anchors SPAN the scene, to pick one where the multi-gNB
loc gain should reappear. Metrics per scene: n_bs, tri_area (BS convex-hull area), scene_area, **span_ratio** $= \text{tri\_area}/\text{scene\_area}$, max_sep, diag_frac, centroid_off. Ranks all 20 3.5 GHz cities. Memory: [[deepmimo-cross-simulator]].
**Result:** ranks the catalogue by BS spread — NYC span 0.033 (clustered), city_16_SF best-spread span 0.170. Notably,
even on the best-spread scene the DeepMIMO multi-gNB A/B stayed NEGATIVE (loc flat 1/2/3 gNB), REFUTING the GDOP
hypothesis: the real reason multi-gNB gain doesn't transfer to DeepMIMO is that its high-LOS single-gNB is already
unambiguous (Munich's gain came from disambiguating deep-NLOS). So this tool's value was ruling out the geometry
explanation. **Selection tool (informed the multi-gNB-transfer NEGATIVE).**
**Run:** `mamba run -n venv python exp/dm_scout_bs.py [scene1 scene2 …]`.

## Topic 69 — `dm_smoke_test.py`: DeepMIMO dataset contract validator (RESULT: trivial — pre-GPU sanity)

The DeepMIMO analog of `rt_smoke_test`: validates that `deepmimo_localization_data_gen.py` emitted shards satisfying
the EXACT pipeline contract BEFORE spending GPU time — shard schema (H (M,64,64) complex64 / xy / los / indoor),
meta.json keys, `build_multitask_feeds` loads it and drops <10% degenerate near-zero-norm UEs, `normalize_csi` →
unit Frobenius + finite log_mag, `angular_dft_upa` preserves shape. Reports LOS fraction, leading-tap energy (delay
anchoring), xy extent vs gNB. CPU-only. This is the guard that caught the DeepMIMO delay-anchor + UTF-8 + multi-BS
issues during the cross-simulator port. Memory: [[deepmimo-cross-simulator]]. **Trivial (validation).**
**Run:** `mamba run -n venv python exp/dm_smoke_test.py [data/dm_asu_campus_3p5_64ant_10000ue]`.

**— End of Batch F. Next: Batch C (joint / multitask / schedule).**

# Part 2 — Batch C: joint / multitask / schedule

## Topic 70 — `exp_staged_compare.py`: FLnet 3-step staged vs single-step joint (RESULT: NEGATIVE — staging is Pareto-dominated; recovers recon at loc's expense)

**The question.** Finding 2 of the thesis: single-step joint training (recon warm-up + uncertainty weighting) HURTS
localization vs a loc-only model sharing the identical encoder — the shared bottleneck is shaped for reconstruction
and loc pays (~7 m at 10k, ~1.7 m at 100k vs the loc-only reference). Guo et al. (TWC 2024, FLnet) avoid this with a
3-step schedule (recon → freeze-encoder + train loc head → low-LR joint fine-tune). This script runs all three arms
on ONE dataset so the comparison is controlled: **loc_only** (lower-error reference), **joint_single** (our current
approach), **joint_staged** (the FLnet recipe). It reports the loc decomposition — negative_transfer =
joint_single.loc − loc_only.loc (the gap we pay), recovered = joint_single.loc − joint_staged.loc (what staging
buys), residual = joint_staged.loc − loc_only.loc (what's left) — plus recon NMSE (staging shouldn't hurt recon).
Memory: [[thesis-roadmap]] (staged = Pareto-dominated), [[references-and-prior-art]] (FLnet).

**Result (NEGATIVE — staging is Pareto-dominated).** Staging pushes the joint tradeoff to the RECON corner: joint
staged ≈ −9.52 dB / 9.2 m loc vs single-step uncertainty −9.05 dB / 5.4 m — better recon but WORSE loc than the
balanced single-step operating point (loc-only reference 3.9 m). So the FLnet schedule doesn't recover the negative
transfer here; it just re-balances toward recon, which uncertainty weighting already spans as an adjustable Pareto trade-off parameter (Topic
53's `exp_loc_weight_sweep`). Staged training was therefore DROPPED. **NEGATIVE.**

**Run:** `mamba run -n venv python exp/exp_staged_compare.py --data_dir <…los15> [--configs loc_only joint_single joint_staged --epochs 120]`
→ `results/staged_compare/…`.

## Topic 71 — `ablation_multitask.py`: the mutual-benefit ablation, multi-seed (RESULT: feedback helps loc modestly; loc barely helps feedback — the honest joint-ISAC claim)

**What it tests.** The clean multi-task claim: does sharing the encoder between recon and loc help EITHER task? For
each seed it trains three models with identical encoder/config differing only in active losses — **recon** (CSI
feedback), **loc** (localization), **joint** (both) — all sharing the same data split within a seed, so the PAIRED
deltas are clean: d_nmse = recon_NMSE − joint_NMSE (>0 ⇒ localization helps feedback) and d_mae = loc_MAE −
joint_MAE (>0 ⇒ feedback helps localization). Aggregated (mean ± std) across seeds to judge significance. Memory:
[[localization-analysis]], [[thesis-roadmap]].

**Result (asymmetric).** The paired deltas show the joint model does NOT strictly dominate both single-task
references: feedback provides at most a modest benefit to loc while loc barely moves recon NMSE (and at 10k the
joint loc actually pays the negative transfer Topic 70 quantifies). So the honest framing is not "multi-task helps
both" but "one encoder serves both tasks near-losslessly" — the ISAC value is the SHARED representation / zero-RS
positioning (the frontier story, Topic 38), not a mutual-accuracy boost. The multi-seed ± std keeps the claim
statistically honest rather than a single lucky run. **Diagnostic/ablation (supports the shared-encoder framing, not a mutual-benefit claim).**

**Run:** `mamba run -n venv python exp/ablation_multitask.py [--seeds 42 43 44]` (runs on the 2k set).

**— End of Batch C. Next: Batch I (baseline validation / math tests) + Batch J (plumbing / launchers).**

# Part 2 — Batch I: baseline validation / math tests

## Topic 72 — `validate_etype2_capture.py`: eType-II vs its information-theoretic ceiling (RESULT: validates WHY Type-II underperforms in NLOS)

**What it proves.** The §4 truncation argument: the Type-II beamforming gain is bounded by the **L-beam capture
ratio** $\eta_L = (\text{energy of the }L\text{ strongest oversampled-DFT beams})/\lVert h\rVert^2$, so $\rho_{\text{eType-II}}(L) \approx \eta_L(1-\varepsilon_q)$ ($\varepsilon_q$ =
quantization penalty). Per UE it forms the per-subcarrier spatial covariance $R = \sum_f h_f h_f^H$, projects onto the
oversampled DFT beam grid, and takes the cumulative top-L energy — using the correct **orthogonal-projection**
capture $P_L = B_L(B_L^H B_L)^{-1}B_L^H$ (summing individual $|b_m^H h|^2$ would double-count overlapping beams → $\eta>1$). Then it
overlays the MEASURED (noisy+quantized) Type-II $\rho$ to show it tracks $\eta_L$ offset by the quantization penalty. Memory:
[[baselines-requirement-and-theory]], [[code-vs-literature-audit]]. **Result:** in rich pure-NLOS multipath η_L rises
slowly with L (energy spread over many beams), which is exactly WHY Type-II underperforms — it structurally can't
capture a diffuse channel with a few beams. Validates the baseline is honestly bounded, not mis-implemented.
**Validation (D-ish).**
**Run:** `mamba run -n venv python exp/validate_etype2_capture.py [--data_dir <…>]`.

## Topic 73 — `validate_cs_sparsity.py`: CS-OMP vs compressed-sensing recovery theory (RESULT: validates WHY CS-OMP is weak — the channel isn't K-sparse enough)

**What it proves.** The §4 weak-sparsity argument: CS-OMP assumes $x=\text{vec}(H_{\text{ad}})$ is K-sparse and recoverable from M
random measurements; this quantifies how far the RT channel is from that. Four measurements: (1) sorted-coefficient
decay (power-law exponent = compressibility); (2) best-K-term error $\sigma_K(x)_2/\lVert x\rVert_2 = \sqrt{1-\text{energy in top-}K}$, giving
K90/K99 (terms for 90%/99% energy); (3) mutual coherence $\mu(\Phi)$ of the Gaussian sensing matrix + the OMP exact-recovery
bound $K < (1+1/\mu)/2$; (4) the measurement law $M \ge C K \log(N/K)$ → recoverable K at the used M. Memory:
[[baselines-requirement-and-theory]], [[code-vs-literature-audit]]. **Result:** K90/K99 (what the channel NEEDS) exceed the
recoverable K (what M=256 affords), so OMP structurally cannot recover x → ρ stays low (measured ~0.518). Explains
the measured CS-OMP gain from first principles = the baseline is genuinely capability-limited, not under-tuned.
**Validation (D-ish).**
**Run:** `mamba run -n venv python exp/validate_cs_sparsity.py [--cs_M 256 --measured_rho 0.518]`.

## Topic 74 — Math/smoke/verification tests (batched: `test_beamforming_math`, `test_mu_mimo_rzf`, `rt_smoke_test`, `_verify_linkbudget`, `_verify_data_choices`, `exp_linkbudget_snr`)

Six correctness/sanity scripts (no headline result — they keep the pipeline honest):
- **`test_beamforming_math.py`** — asserts the beamforming_eval primitives: perfect recon → $\rho=1$ (wideband &
  per-subcarrier), scale + global-phase invariance, Parseval/`to_antenna_freq`. No GPU/model.
- **`test_mu_mimo_rzf.py`** — unit tests for `rzf_sumrate` (the metric under every §4c result, previously untested):
  perfect CSI nulls inter-user interference; the interference-limited SIGNATURE (perfect CSI sum-rate keeps growing
  with SNR, imperfect saturates — the exact mechanism the thesis relies on); monotonicity (closer recon → higher
  sum-rate); Perfect ≥ any imperfect. Memory: [[code-vs-literature-audit]].
- **`rt_smoke_test.py`** — the Sionna 2.0.1 RT environment end-to-end check (implementation step 1): load Munich
  scene, configure the 8×8 UPA + omni UE, one PathSolver call, assert CFR shape (num_rx, 64, N_SUB), and verify a
  LOS UE's first-path delay from `cir()` vs geometric $\lVert\text{gnb}-\text{ue}\rVert/c$. The guard that proved the RT API before building
  `sionna_rt_gen`. Memory: [[rt-datagen-progress]].
- **`_verify_linkbudget.py`** — sanity-checks the RT per-UE channel-gain/SNR spread vs a TR 38.901 UMa link budget
  (gain-vs-distance SLOPE, LOS/NLOS gap, SNR dynamic range — NOT absolute dBm, since the RT is site-specific + carries
  array gain). Memory: [[realistic-impairments-scope]].
- **`_verify_data_choices.py`** — sensitivity checks for the two ad-hoc data choices with no literature support: the
  `min_norm_frac` degenerate-UE drop threshold (shows the headline metrics are INSENSITIVE to it) and the
  strongest-|element| phase reference (shows the metrics are PROVABLY invariant to it). The honesty audit for
  unmotivated preprocessing parameters.
- **`exp_linkbudget_snr.py`** — a small A/B (more than a pure test): trains the SAME model under a uniform global SNR
  vs a per-UE link-budget SNR (`linkbudget_snr_db`, far/indoor UEs inherently noisier since channels keep absolute
  path gain), plus a CROSS row (uniform-trained net evaluated under realistic per-UE SNR = the honest number to quote
  for a model tuned assuming clean feedback everywhere). Memory: [[realistic-impairments-scope]], [[simulation-audit-caveats]].

**Run (examples):** `mamba run -n venv python exp/test_mu_mimo_rzf.py` · `… exp/rt_smoke_test.py` ·
`… exp/exp_linkbudget_snr.py --task joint --data_dir <…los15>`.

# Part 2 — Batch J: plumbing / launchers (batched)

## Topic 75 — Orchestration & one-off training launchers (`_launch_staged_when_free`, `_run_chain`, `_smoke_beam_loss`, `_train_joint_geo`, `_train_joint_geo_qat`, `train_front_end`)

Six non-experiment utility scripts — GPU schedulers and fixed-recipe training launchers, no findings of their own:
- **`_launch_staged_when_free.py`** — a one-shot GPU watcher: polls nvidia-smi and, once memory stays below a
  threshold for N stable checks, launches `exp_staged_compare` (Topic 70) — started in the background so the staged
  A/B runs as soon as a prior job frees the GPU. Output → `results/staged_compare/launcher.log`.
- **`_run_chain.py`** *(REMOVED)* — was a minimal no-poll SEQUENTIAL runner for the "cheap-wins" chain
  (self_aided train → diag → baseline NLL A/B → overhead pareto). Deleted together with the `self_aided`
  branch (its first two jobs invoked the removed `--self_aided` flag); the other jobs it launched have their
  own scripts. Kept here only as a record of the once-run chain.
- **`_smoke_beam_loss.py`** — a numerical equivalence test for the precoding-aware loss plumbing: asserts the
  torch antenna-freq transform matches numpy `to_antenna_freq` and the torch RZF sum-rate matches `mu_mimo_eval`
  (the 1e-6 validation behind Topic 45's `beam_loss_weight`). Really a test, grouped here as `_`-prefixed plumbing.
- **`_train_joint_geo.py`** — fixed launcher: trains the los15 100k joint model with the GEOGRAPHIC split at the
  lrec_0.01 recipe, so `isac_frontier` can report the HONEST generalization loc CDF (vs the optimistic random-split
  ckpt). Only `split_mode` differs from `lrec_0.01.pt`.
- **`_train_joint_geo_qat.py`** — the QAT sibling: trains a code_bits=3 (768-bit) geo-split joint model on los15
  100k for the MATCHED-OVERHEAD DL-ISAC point on the frontier (post-hoc quantizing a continuous model is invalid —
  must be quantization-aware; the guard from Topic 38). Run after `_train_joint_geo`.
- **`train_front_end.py`** — trains a plain-MSE recon front end (D0), config-identical to
  `beam_loss/dl_mse.pt` but on a chosen dataset/scale, to produce the 100k-los15 D0 that the scaled flow decoder
  (Topic 54) freezes.

**Run (examples):** `mamba run -n venv python exp/_train_joint_geo.py` · `… exp/train_front_end.py --data_dir <…los15> --epochs 150 --save_path checkpoint/recon_mse_100k_los15.pt`.

**— WALKTHROUGH COMPLETE. All 65 `src/exp/` scripts documented (Topics 34–75). See the closing summary below.**

## `src/exp/` walkthrough — closing summary (Topics 34–75)

All 65 scripts in `src/exp/` are now documented, appended as Topics 34–75 (continuing Part 1's Topics 1–33 on the
core code). Coverage by theme:
- **E — headline deliverables (34–40):** classical_loc_baseline, positioning_matrix, exp_multignb, beam_mgmt_eval,
  isac_frontier, latency_pareto, csi_matrix. The consolidated positioning/CSI tables, the first positive loc lever
  (multi-gNB), the ISAC beam-mgmt payback, and the headline joint frontier + its latency leg.
- **B — CSI feedback / §4c (41–46):** overhead_matched_pareto, exp_overhead_pareto, exp_csi_repr, sumrate_vs_k,
  exp_beam_loss, exp_csi_rank2. The matched-overhead reframe (eType-II ties/beats MSE-DL), the one CSI-axis positive
  (Option-1b +cell-edge), and the architectural-collapse chain.
- **A — loc levers (47–53):** exp_loc_dedicated (price of free positioning ≈0), contrastive/charting (NULL then
  faithful-CC positive), external prior (positive), prior_recon_budget, knn, and the thin train-runner batch.
- **D — flow decoder (54–57):** the generative-fix cluster — refiner NEGATIVE, wideband RETRACTED, mechanism
  validated in the paper's regime → open future work.
- **G — temporal (58–59):** error-field variogram (Tier-0 ceiling) + Kalman/RTS demonstrator.
- **H — diagnostics (60–65):** identifiability (DECISIVE), self-aided/error-breakdown/los-coverage/rank2-feasibility
  + the small sparsity/confound/delay probes.
- **F — generalization (66–69):** cross-scene Munich→Paris, LOS A/B, DeepMIMO BS-scout + smoke.
- **C — joint/schedule (70–71):** staged-vs-joint (NEGATIVE), multitask ablation.
- **I — validation (72–74):** eType-II capture-ratio + CS-sparsity theory bounds, math/smoke/verify tests.
- **J — plumbing (75):** GPU schedulers + fixed-recipe training launchers.

Result-sign ledger (the thesis arc): POSITIVE = multi-gNB loc lever, isac_frontier, latency Pareto, Option-1b
cell-edge, external prior, price-of-free-positioning≈0, faithful CC (label-efficiency), LOS→recon. NEGATIVE/NULL =
matched-overhead DL-vs-eType (eType ties/beats), beam-loss fix, rank-2, self-aided ISAC, supervised charting, staged
training, flow-decoder (RETRACTED → open). DECISIVE diagnostic = identifiability (representation, not information).

## Memory file index (Topics 34–75 → source memory files)

Each topic's inline `[[slug]]` tags resolve to the auto-memory files under
`C:\Users\javid\.claude\projects\c--Users-javid-Documents-Javier-CSI\memory\`. Reverse index below
(memory file → the Topics that draw on it), so any result number in the doc can be traced to its ledger memory.
The `[[...]]` slug equals the filename without `.md`.

- `38843-csi-alignment.md` — Topics 35, 38, 40, 43, 46, 47, 64 (Option-1b/2b CSI spec-alignment, bit-6c, rank-2)
- `3gpp-kpi-targets.md` — Topics 38, 39 (38.857/22.837/38.843 KPI targets)
- `baselines-requirement-and-theory.md` — Topics 41, 72, 73 (eType-II / CS analytical bounds)
- `beam-management-eval.md` — Topic 37 (sensing→comms beam-mgmt payback)
- `classical-loc-baseline.md` — Topics 34, 35, 37, 38, 39 (classical 5G positioning + §6.4.1 matrix + latency)
- `code-vs-literature-audit.md` — Topics 45, 48, 49, 53, 72, 73, 74 (method-faithfulness audits: RZF, charting, capture-ratio)
- `cross-scene-generalization.md` — Topic 66 (Munich→Paris zero/few-shot)
- `deepmimo-cross-simulator.md` — Topics 68, 69 (DeepMIMO port + BS-scout)
- `identifiability-diagnostic.md` — Topics 34, 36, 47, 48, 49, 52, 60, 66 (loc floor = representation, not info)
- `localization-analysis.md` — Topics 42, 47, 50, 52, 53, 60, 62, 65, 67, 71 (net>KNN, data-scaling, decoupling)
- `los-coverage-orientation.md` — Topics 53, 62, 63, 67 (azimuth→LOS fraction, orientation lever)
- `matched-overhead-classical-vs-dl.md` — Topics 38, 40, 41, 42, 43, 44, 45, 53, 55, 56 (the §4c arc + flow cluster)
- `realistic-impairments-scope.md` — Topics 42, 44, 65, 74 (what the sim models; codeword quant; link-budget SNR)
- `recon-nmse-zero-norm-bug.md` — Topic 36 (blocked-UE zero-norm filter, multi-gNB masked NMSE)
- `references-and-prior-art.md` — Topics 40, 41, 43, 45, 49, 50, 51, 53, 70 (FLnet + SOTA + 3GPP prior art)
- `rt-datagen-progress.md` — Topic 74 (Sionna RT env smoke / data-gen provenance)
- `self-aided-probabilistic-pareto.md` — Topics 36, 50, 51, 58, 59, 61 (decoupled-σ head KEEPER; self-aided NEGATIVE; external prior)
- `simulation-audit-caveats.md` — Topics 53, 65, 66, 74 (pipeline audit: spatial leakage, confounds, scope)
- `spec-scenario-grounding.md` — Topic 39 (grounding scenario/latency in 3GPP TRs)
- `temporal-tracking-lever.md` — Topics 58, 59 (error-field variogram + Kalman/RTS)
- `thesis-roadmap.md` — Topics 34, 36, 38, 48, 53, 60, 70, 71 (live tracker: which levers positive/negative/null)

Meta: `exp-folder-walkthrough.md` records that this Part-2 walkthrough (Topics 34–75) is complete. Two loosely
related memories are NOT cited by any exp/ topic but bear on the deliverables: `beamforming-eval-deliverable.md`
(the headline DL-recon→beamforming result, covered by Part-1 Topics 9–11) and `long-job-progress-monitoring.md`
(the RT-gen ETA/progress.json tooling, relevant to the training runners in Topics 42/47/53/67/70/75).

---

## Topic 76 — Power, the link budget, coverage, and why accuracy is information-limited (not power-limited)

The whole "power" story in one place, plain-first, then the two experiments that pin it down.
Files: `exp/exp_sensitivity_cut.py`, `exp/exp_power_sweep.py`, `multitask_train.linkbudget_snr_db`,
`_verify_linkbudget.py`. Memory: [[sensitivity-cut-experiment]], [[realistic-impairments-scope]],
[[identifiability-diagnostic]], [[spec-scenario-grounding]].

### 1) The concepts, from zero
- **Transmit power / EIRP (dBm):** how strongly the gNB radiates. A far or shadowed UE receives a much
  weaker copy: $P_{rx}=P_{tx}-\text{path loss}$.
- **Thermal noise floor:** an unavoidable receiver hiss, $N_0=-174+10\log_{10}(\text{BW})+\text{NF}$ dBm
  ($-87$ dBm at 100 MHz, NF 7 dB). Physics, not a choice.
- **SNR (dB):** how far the signal sits above that floor, $\text{SNR}=\text{offset}+\text{gain}$ with
  $\text{offset}=P_{tx}-N_0$. This single number decides whether a UE's CSI is usable.

### 2) The asymmetry the pipeline makes (and why it is principled)
- **Bandwidth is a HARD, baked-in limit.** 100 MHz sets the delay resolution → the number of taps → the
  very SHAPE of the input tensor. It lives upstream, in the traced channel, and is a deliberate identifiability
  lever (Topic on `exp_bandwidth_loc`).
- **Power is a SOFT, downstream parameter** — an adjustable, post-hoc setting. Sionna-RT stores absolute
  path gain (`normalize_cfr=False`) but sets NO transmit power and adds NO noise. SNR is imposed
  analytically afterward as GRADED per-UE noise (`snr_model='linkbudget'`: $\text{SNR}_i=\text{offset}+20\log_{10}\lVert H_i\rVert_F$),
  so far/indoor UEs are inherently noisier — realistic per TR 38.843.
- **Coverage was therefore GEOMETRIC, not power-limited.** A UE was dropped only if it had NO ray path at
  all (`power>0` filter in `sionna_rt_gen`), never for being below a receiver sensitivity.

### 3) Experiment A — the sensitivity cut (`exp_sensitivity_cut.py`)
Adds the missing power-limited cell edge as pure POST-PROCESSING (no regen, thanks to retained absolute
gain). Controlled A/B: a SINGLE fixed physical offset shared by every condition (so any surviving UE keeps
identical noise — only the POPULATION changes), same normalization box (`meta.json` copied unchanged →
reported metres directly comparable). Drop UEs with $\text{SNR}_i<s$, retrain, compare.

| regime | N | LOS% | NMSE dB | MAE m | p50 m | p90 m |
|---|---|---|---|---|---|---|
| baseline | 100017 | 17.0 | 3.01 | 21.0 | 12.3 | 48.0 |
| cut ≥ −6 dB | 83912 | 20.3 | 3.00 | 17.2 | 11.2 | 36.3 |
| cut ≥ 0 dB | 72306 | 23.1 | 3.00 | 16.8 | 11.8 | 36.5 |
| cut ≥ 6 dB | 60492 | 26.1 | 3.00 | 15.6 | 10.6 | 33.8 |

**Read:** the p90 TAIL collapses (−12 to −14 m) while p50 barely moves (±1 m) and LOS% rises. So the headline
loc numbers are NOT an artifact of including un-localizable sub-sensitivity UEs — the median is robust; only
the far/deep-NLOS tail (exactly the cut UEs) shrinks. Note the cut *removes* those UEs, it does not *fix*
them — evidence they are ambiguity-limited, not noise-limited (see §5).

### 4) Sweeping sensitivity ⟺ sweeping EIRP (but not the same as changing survivor noise)
Keep-if $\text{gain}_i\ge s-\text{offset}$: raising the threshold $s$ by $X$ dB moves the coverage boundary
identically to lowering $P_{tx}$ by $X$ dB. So the *drop decision* is equivalent. The DIFFERENCE: sweeping
$s$ at fixed power leaves every survivor's SNR unchanged (isolates the population trim); sweeping $P_{tx}$
also re-noises every survivor (confounds two effects). Experiment A deliberately fixes power and sweeps $s$.

### 5) Experiment B — accuracy vs EIRP saturates (`exp_power_sweep.py`)
Full population (no cut); sweep the median-anchor SNR (= EIRP proxy) plus a physical 44 dBm gNB EIRP
(TR 38.901/38.857 UMi FR1). Tests whether raising power lowers the MEAN error or just saturates.

| regime | median SNR dB | NMSE dB | MEAN m | p50 m | p90 m |
|---|---|---|---|---|---|
| median @5 dB | 5.0 | 3.00 | 22.3 | 14.6 | 48.9 |
| median @10 dB | 10.0 | 3.01 | 21.2 | 13.0 | 47.9 |
| median @20 dB | 20.0 | 3.01 | 17.5 | 11.0 | 38.9 |
| median @30 dB | 30.0 | 3.01 | 16.9 | 11.2 | 33.8 |
| **phys 44 dBm** | 35.4 | 3.02 | **16.9** | **11.4** | **32.3** |

**Read — accuracy SATURATES.** Over a 30 dB power span (~1000× in transmit power) the MEAN improves only
22.3→16.9 m, and the last decade does almost nothing: 20→30→44 dBm gives mean 17.5→16.9→16.9 m, p50
11.0→11.2→11.4 m — flat. The p90 tail keeps dropping modestly (48.9→32.3 m), so a few far UEs *are*
noise-limited, but the MEDIAN floor (~11 m) is immovable by power. This confirms the localization floor is
**identifiability/representation-limited** ([[identifiability-diagnostic]]: physical ambiguity ≈ 0 but
deep-NLOS fingerprints are near-degenerate), NOT thermal-noise-limited: higher EIRP cleans the noisy UEs and
saturates, it cannot separate two look-alike NLOS locations. The proven accuracy lever is NEW INFORMATION —
multi-gNB took p90 65→37→25 m across 1→2→3 anchors ([[thesis-roadmap]]) — not more power.
**Absolute operating point at a spec-plausible 44 dBm gNB EIRP: mean 16.9 m, p50 11.4 m, p90 32.3 m.**

### 6) Are the absolute numbers "big"? Context on the wedge
Wedge extent 288 × 509 m, diagonal **585 m**; the trivial "guess the centre" error is ~**293 m**. So
p50 ≈ 12 m is ~2% of the diagonal (24× better than guessing) and p90 ≈ 34–48 m is ~6–8% (6–8× better).
Relatively strong; absolutely still coarse vs demanding KPIs (3GPP 38.857 outdoor <10 m@80%; our baseline
p80 ≈ 25 m). The honest thesis line: **absolute accuracy is bounded by scene ambiguity and available
information, not by the link budget** — a stronger, more general claim than "we raised the power."

### 7) 3GPP-compliance status (be precise)
Spec-CONSISTENT framework: thermal noise (physics), BW/fc = TR 38.857 Rel-17 FR1 (3.5 GHz/100 MHz), path
loss validated vs TR 38.901 UMa (`_verify_linkbudget`), graded per-UE SNR per TR 38.843, sensitivity-edge
concept per TS 38.101 REFSENS. NOT spec-CALIBRATED: the absolute EIRP is an implied anchor (median UE→10 dB
⇒ 18.6 dBm), because stored $\lVert H\rVert$ folds in array gain and is not abs-dBm calibrated. Hence the
thresholds are RELATIVE/illustrative, not certified coverage requirements. The physical 44 dBm condition in
Experiment B is the closest to a real operating point, but with the same calibration caveat (44 dBm lands
near the SNR clip). To be fully spec-faithful: calibrate the array-gain bookkeeping so $20\log_{10}\lVert H\rVert$
is true dBm, then use 44 dBm EIRP / 5 dB gNB NF / a REFSENS-based threshold.
