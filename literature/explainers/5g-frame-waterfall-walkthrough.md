# Reading Figure F-9 — the frame waterfall, question by question

> **Why this file exists.** Figure F-9 in `5g-system-primer.md` compresses one downlink transfer into a
> single drawing. That density is deliberate, but it means the figure raises questions faster than a
> caption can answer them. This file is the long-form companion: the figure reproduced at the top, then
> each element opened up in the order a reader actually meets it.
>
> **How it is written.** Plain words first, every term defined where it appears. Part I keeps the primer's
> convention of writing quantities in fenced blocks; **Part II uses LaTeX** (`$…$` inline, `$$…$$`
> display), matching `thesis_code_walkthrough_QA.md`, since its equations are the ones the thesis carries.
> Fenced blocks in Part II hold configuration listings and ledgers, not mathematics. The worked numbers are
> the figure's own configuration throughout: 100 MHz at 30 kHz subcarrier spacing, 273 resource blocks, a
> 64-element array at 3.5 GHz, 16-QAM on two layers, one 0.5 ms slot.
>
> **Reading order.** Part I (sections 1–9) runs outside-in from the figure: how to read its clock, what the
> first signal on that clock is, and how any signal becomes a radio wave. Each of those sections stands
> alone and can be skipped. **Part II (sections 10–18) is the one that matters for the thesis**: the CSI
> loop followed all the way round, from the configuration message that sets it up to the precoder it
> produces, with our system's numbers throughout and a closing table of what the simulation idealizes.

[![One integrated diagram of a 5G downlink transfer, with every frame drawn as a bar of labelled header segments. Numbered marks give the order in time, since the vertical axis is the protocol stack rather than the clock.](../../figures/5g_frame_waterfall.svg)](../../figures/5g_frame_waterfall.svg)

**Figure F-9 — one packet, every frame, both planes.** Open it at full size; it is dense on purpose.

---

## 1. The strip across the top is a clock, not a layer

Everything else in the figure is drawn in stack order, where down means deeper in the protocol stack.
The top strip alone is drawn in **time** order, left to right. It shows three moments.

### slot n − 4 — "CSI-RS, on its own period"

Some slots before the one that carries the packet, the gNB transmits CSI-RS and the phone answers with a
CSI report. The "− 4" is not a rule from the standard; it is a plausible number standing for "a few slots
earlier". The load-bearing phrase is **on its own period**: CSI-RS is not triggered by the packet. RRC
configured it to repeat every N slots — every 20, every 40 — forever, whether or not anyone has data to
send. So when the packet arrives, the scheduler already has a channel measurement in memory and can pick
MCS 15 and two layers immediately instead of measuring first.

### slot n — "14 OFDM symbols"

The slot that carries the packet, opened up. A slot at 30 kHz spacing lasts 0.5 ms and always holds
exactly 14 OFDM symbols, numbered 0 to 13. The small squares are those symbols, coloured by what they
carry:

```
symbol  0 – 1     PDCCH, inside the CORESET      the grant lives here
symbol  2         DM-RS                          reference signal for channel estimation
symbol  3 – 13    PDSCH                          the data
```

The grant and the data it grants are in the **same** slot, microseconds apart. That is what `K0 = 0`
means, and it is why the figure's caption says the data rides in the grant's own slot. The phone must
decode symbols 0–1, discover it has been scheduled, and be buffering symbols 3–13 — all inside 0.5 ms.
`K0` need not be zero: the grant carries the value, and `K0 = 1` would place the data in the next slot.

### slot n + 2 — "PUCCH: ACK or NACK"

Two slots after the data, the phone sends one bit on PUCCH saying whether the transport block decoded.
`K1 = 2`, and that value came from a 3-bit field in the grant.

Not sooner, because between receiving the last symbol and knowing the answer the phone must do real
work: channel estimation, equalisation, demapping 69 888 QAM symbols, LDPC-decoding 20 code blocks. The
standard budgets this as **N1 = 10 OFDM symbols**, about 360 µs at 30 kHz — longer than what remains of
slot n, so the answer cannot arrive before slot n + 2. The dashed arrow under the bar is that delay.

**The point of the strip.** These three moments are not equal steps of one process. Slot n − 4 belongs
to a loop running on its own schedule regardless of traffic; slot n is the 0.5 ms in which everything in
the figure's main body happens; slot n + 2 is a consequence arriving after the fact.

---

## 2. How both sides know the slot number

Slot numbering is absolute and falls out of the frame structure. Nothing is signalled per slot.

```
frame     = 10 ms       numbered by SFN, 0 … 1023, then wraps
subframe  = 1 ms        10 per frame, always
slot      = 1 ms / 2^μ  at μ = 1 (30 kHz): 0.5 ms, 2 per subframe, 20 per frame
symbol    = 14 per slot, always
```

At 30 kHz the slots of a frame are numbered 0 to 19, and that slot-within-frame number is what enters the
CSI-RS seed. The sequence therefore repeats every 10 ms, which is harmless: the seed exists to decorrelate
neighbours and symbols, not to be globally unique.

The phone acquires this timing once, at initial synchronisation, before it has any connection:

1. It finds **PSS**, a short known sequence it can correlate against blindly. The correlation peak says
   where symbols begin.
2. **SSS** gives the cell identity, and with PSS the position of the SSB.
3. The **MIB**, carried on PBCH inside that SSB, contains most of the **SFN**; the remaining bits are
   carried implicitly by which PBCH repetition it was. Now the phone knows which 10 ms frame it is in.
4. Slot and symbol boundaries are rigidly defined relative to the frame start, so everything below the
   frame is known by counting. No further signalling.

After that the phone keeps counting, correcting its clock against the reference signals it receives.
Downlink timing is common to everyone. Uplink is where phones differ — a distant phone must transmit
*early* so its signal lands aligned at the gNB, which is what the timing-advance command does (the MAC
control element with LCID 61 in the figure).

---

## 3. CSI-RS: what it is, how it is made, how it is used

### It carries no information

The natural first guess is that CSI-RS is a sequence of bits that the phone receives and decodes. It is
closer to say CSI-RS is a **sequence of known complex numbers**, and there is nothing to decode. It
carries zero information. Its entire purpose is that both sides already know it, so the phone can compare
what arrived against what it knows was sent.

This is the difference between a *reference signal* and a *channel*. PDSCH carries bits you do not know
and must recover. CSI-RS carries symbols you already know and must **not** recover — you measure how they
were distorted on the way.

### Where the sequence comes from

Pseudo-random but exactly reproducible. Both sides run the same generator:

```
c_init = ( 2^10 · (14·n_slot + l + 1) · (2·n_ID + 1) + n_ID )  mod 2^31
```

- `n_ID` is the **scrambling identity** — a plain integer from 0 to 1023 that RRC gave the phone in
  advance. That is all it is: not secret, not security-related.
- `n_slot` is the slot number within the frame, `l` the OFDM symbol number within the slot.

The seed drives a Gold sequence producing bits `c(0), c(1), c(2), …`, taken two at a time to form QPSK
symbols:

```
r(m) = (1/√2)·(1 − 2·c(2m))  +  j·(1/√2)·(1 − 2·c(2m+1))
```

Each `r(m)` is one of the four points `(±1 ± j)/√2`, all of magnitude 1.

Two consequences are worth reading off that formula:

- **The seed contains the slot and symbol number**, so the sequence differs in every slot. Were it
  constant, a persistent interferer would align with it identically every time and bias the estimate in a
  fixed direction instead of averaging out.
- **The seed contains `n_ID`**, so the neighbouring cell uses a different sequence. Two different Gold
  sequences have low cross-correlation, so the neighbour's CSI-RS — arriving on the very same
  subcarriers — averages down into something that behaves like noise rather than like a signal. This is
  the whole reason a scrambling identity exists: it lets cells avoid corrupting each other's measurements
  without coordinating.

### The 32-port problem

An **antenna port** is not a physical antenna. The standard's definition sounds circular but is precise:
two signals are on the same port if the channel of one can be inferred from the channel of the other.
Practically, a port is one column of the channel matrix — one thing the phone can measure separately.

Our gNB has 64 elements. For the phone to report a useful precoder it must learn the channel from *each
part* of the array, not just the total. So the gNB sends 32 distinguishable signals and the phone ends up
with 32 channel coefficients per subcarrier instead of one.

Which raises the obvious problem: 32 signals sent simultaneously on the same resource elements would sum
into something inseparable. Three mechanisms keep them apart:

- **FDM** — different ports on different subcarriers
- **TDM** — different ports on different OFDM symbols
- **CDM** — several ports on the *same* resource elements, separated by orthogonal cover codes

CDM is the interesting one. Take 8 ports sharing a block of 8 resource elements, 2 subcarriers by 4
symbols. Each port multiplies the base sequence by its own ±1 pattern across those 8 elements — a Walsh
code. The phone receives the sum and correlates against each pattern; orthogonality makes the other seven
cancel exactly. This works only while the channel is effectively constant across those 2 subcarriers and
4 symbols, which is why a CDM group is kept small and compact.

### What the phone does with it

At a CSI-RS resource element `k` the phone receives

```
y(k) = h(k) · r(m)  +  noise
```

It knows `r(m)`, having regenerated it from `n_ID` and the slot number. Since `|r(m)| = 1`, dividing is
trivial:

```
ĥ(k) = y(k) · conj(r(m))
```

That single multiply is the entire "decoding". Then:

1. **De-CDM** — correlate against the cover codes to split the mixture into individual ports.
2. **Interpolate and denoise** — estimates exist only at the scattered CSI-RS resource elements, so the
   phone filters across frequency and time, using the fact that the channel is smooth.
3. **Result** — a matrix of roughly 32 ports by the subcarriers across the band. This *is* the CSI, and
   it is essentially the same object the thesis feeds to its encoder.
4. **Compress into a report** — the phone does not send that matrix back. It computes RI (how many layers
   the channel supports), PMI (which codebook precoder fits best) and CQI (which MCS would give about 10%
   error), and sends those few bits on PUCCH.

Step 4 is exactly what the thesis replaces. Standard 5G answers "which entry of a fixed codebook is
closest"; a learned encoder answers "here is a 512-bit description of the channel itself". Same
measurement, same starting matrix, a different way of squeezing it into the return trip.

**A caveat about the simulation.** The code idealises all of this: all 64 elements are treated as directly
observable, with no CSI-RS pattern, no CDM and no estimation noise. The channel matrix the encoder sees is
the clean one, not the one a real phone would have rebuilt from the steps above.

---

## 4. From complex numbers to a radio wave

### After the mapper there are no bits

The QPSK mapper is not a bit expansion. It is a change of type:

```
in:   2 bits            c(2m), c(2m+1)      e.g.  0, 1
out:  1 complex number  r(m)                e.g.  0.707 − j·0.707
```

Two bits in, **one** complex number out. The sequence gets shorter, not longer.

Inside a real chip that number is of course held as a bit pattern — typically two 16-bit fixed-point
values, one for I and one for Q. That is a storage detail of the digital signal processor, in the same way
a temperature reading is stored as bits without being "a stream of bits". Those 16 bits are never
transmitted as 16 bits; they are a numeric *value*, and what gets transmitted is a voltage proportional to
it. For understanding the system, the right picture from the mapper onward is a list of complex numbers —
which is to say a list of (amplitude, phase) pairs.

### The chain, with this configuration's numbers

**1. Resource mapping.** Each `r(m)` is written into one cell of the frequency grid: "this number belongs
to subcarrier 1188 of symbol 5". For CSI-RS this is where the cover code and the port pattern are applied.
Nothing is transmitted yet — this is filling an array.

**2. IFFT.** Take one OFDM symbol's column of the grid, zero-pad to 4096, inverse-FFT. Out come 4096
time-domain complex samples. Section 5 opens this step up.

At 4096 samples per 33.33 µs symbol, the sample rate is 122.88 MHz.

**3. Cyclic prefix.** Copy the last 288 samples of the symbol and paste them in front, making 4384. Those
288 samples last 2.34 µs — longer than the delay spread of the environment, so echoes of the previous
symbol land inside the prefix and are discarded rather than corrupting the current one. On the first
symbol of each slot it is 352 samples instead, so that 14 symbols add up to exactly 0.5 ms.

**4. Digital-to-analog.** Here numbers become physical. Two converters run in parallel: one turns the real
parts into a voltage `I(t)`, the other the imaginary parts into `Q(t)`. This is what becomes of "the real
and imaginary streams" — they become two ordinary analog baseband voltages, both real-valued, roughly
±50 MHz wide.

**5. Up-conversion.** The two voltages multiply two carriers 90° apart, and are added:

```
s(t) = I(t)·cos(2π·f_c·t) − Q(t)·sin(2π·f_c·t)
```

with `f_c = 3.5 GHz`. Here the complex number finally becomes something real: `s(t)` is a single real
voltage, the only kind a wire or an antenna can carry. The complex plane was bookkeeping all along, one
number holding both the amplitude and the phase of a real sinusoid. Amplitude survives as amplitude; the
imaginary part survives as a phase shift.

**6. Amplify and radiate.** Through the power amplifier and out of the element.

**Sixty-four chains, not one.** Steps 2–6 happen once per antenna element, each with its own slightly
different version of the grid — different because a per-element phase and amplitude were applied to steer
the energy. That per-element weighting *is* beamforming, and it is applied at step 1, before the IFFT.
Which is also why the fronthaul figures matter: carrying 64 already-weighted grids over the DU–RU link
costs 106 Gbit/s, while carrying 2 unweighted layers and letting the RU apply the weights costs
3.3 Gbit/s.

---

## 5. Why 273 resource blocks and not 277, and what the zero-padding is

These two questions have the same answer, seen from two sides.

### The channel is 100 MHz; the transmission is not

The arithmetic that suggests more resource blocks is right as arithmetic:

```
one RB = 12 subcarriers × 30 kHz = 360 kHz
100 MHz / 360 kHz = 277.8  →  at most 277 RBs
```

The standard allows 273. The missing four blocks are **guard band**, and the reason is that no transmitter
can radiate right up to the edge of its channel. A signal's spectrum does not stop abruptly; it decays.
The regulator and the standard both impose a spectral mask limiting how much power may fall into the
neighbouring operator's channel, so the outermost subcarriers must be left empty as a margin.

```
occupied    273 × 360 kHz  =  98.28 MHz
guard band  100 − 98.28    =   1.72 MHz total, about 845 kHz per side
efficiency  98.28 / 100    =  98.3 %
```

That 98.3% is worth noting as an achievement rather than a loss: LTE managed 90%. NR reclaimed most of the
guard band by allowing the number of resource blocks to be chosen per bandwidth and per subcarrier
spacing, instead of fixing it.

So "100 MHz" is the **channel bandwidth** — what the operator licensed and what the filters are built for.
"273 RBs" is the **transmission bandwidth configuration** — what is actually usable inside it. The two are
different quantities, and the tables in TS 38.104 list them side by side for exactly this reason.

### The zero-padding is that guard band

Now the second question, which is really "what does one OFDM symbol consist of".

Picture the grid for one slot as a rectangle: 14 columns, one per OFDM symbol, and 3276 rows, one per
subcarrier. Each cell is a resource element and holds one complex number.

The step that needs restating is this: **the IFFT consumes one whole column at a time.** Not one signal,
not one channel — a column. And the numbers in that column come from many different sources at once:

```
column = one OFDM symbol, 3276 numbers, contributed by

    CSI-RS      on its scattered pattern of subcarriers, if this symbol carries it
    DM-RS       on its own subcarriers
    PDSCH       the actual data, on most of the rest
    PDCCH       if this is symbol 0 or 1
    nothing     on subcarriers left unused
```

So "each `r(m)` goes into one cell" and "the IFFT takes 3276 numbers" are not in tension. The first
describes CSI-RS filling in *its* cells; the second describes what happens afterwards, once every source
has filled in its own cells and the column is complete. The IFFT does not know or care which signal
contributed which number. Everything sharing a symbol is transmitted by one and the same IFFT, which is
precisely why the phone can receive data and a reference signal simultaneously without them interfering:
they are on different subcarriers of the same waveform.

The padding to 4096 then has two independent justifications, and both are real:

**The practical one.** The FFT is only fast at convenient sizes, in practice powers of two. 3276 is not
one; 4096 is the next.

**The physical one, which matters more.** The 820 zeroed bins are not filler. They divide into two parts
with different jobs. About 1.72 MHz of them is the guard band computed above — the margin the licence
demands at the channel edges. The remaining ~22.9 MHz is **oversampling**, which buys the analog
reconstruction filter the room it needs to roll off; section 6 works out why, and why a 3276-point
transform would make that filter impossible to build. A 4096-point transform is therefore not merely the
convenient size, it is the smallest power of two that leaves enough room. The arrangement is:

```
4096 bins total, spanning 4096 × 30 kHz = 122.88 MHz

    3276 bins   the occupied band, 98.28 MHz, split across the two
                halves of the transform (positive and negative frequencies)
     820 bins   ZERO — 24.6 MHz of deliberately empty spectrum,
                sitting at the edges of the channel
```

(NR, unlike LTE, does not reserve the centre subcarrier: the carrier can be placed so that DC falls on a
used subcarrier, and the phone is told where it is.)

Writing zeros into those bins is the instruction "radiate nothing here". Because the IFFT builds the
waveform as a sum of sinusoids weighted by the bins, a zero bin contributes no sinusoid, and the
transmitted spectrum is empty there. The guard band is not enforced by a filter after the fact — it is
enforced by putting zeros in at step 2. The analog filter afterwards only cleans up what the sampling
process adds beyond the band.

So: 3276 subcarriers carrying something, 820 zeroed bins that make the spectrum stop where the licence
says it must and give the analog filter room to work, and a power-of-two total so the transform is fast.
One number, three purposes.

---

## 6. Where the sampling happens, and what "images" are

The word *sampling* usually arrives attached to a receiver measuring an incoming waveform, which makes it
puzzling to meet it in a transmitter. Nothing is being measured here. The sampling in question is not an
act performed on a signal that already exists — the signal is *born* sampled.

### The IFFT output is already a sampled signal

The IFFT emits 4096 numbers per OFDM symbol. Those numbers are not an abstraction: each one is the value
the transmitted baseband waveform is supposed to have at one instant, and the instants are evenly spaced.
That is the definition of a sampled signal. Its **sample rate** is fixed by how many samples must be
produced per second:

```
4096 samples per symbol ÷ 33.33 µs per symbol = 122.88 Msample/s
equivalently  4096 bins × 30 kHz spacing      = 122.88 MHz
```

This is worth stating plainly because it is the crux of your question: **the sample rate is not a
measurement setting we chose separately. It is the IFFT size times the subcarrier spacing.** Choosing a
4096-point transform *is* choosing to sample at 122.88 MHz. The two are the same decision. Had we
transformed 3276 points, the sample rate would have been 3276 × 30 kHz = 98.28 MHz.

The samples become a continuous voltage at the digital-to-analog converter, step 4 of the chain in
section 4. So the order is: the digital signal exists as samples from the moment the IFFT runs, and the
DAC's job is to build a smooth waveform that passes through them.

### What a DAC actually emits, and why copies of the spectrum appear

An ideal converter would emit an infinitely narrow spike of the right height at each sample instant and
nothing in between. A real one holds each value steady until the next sample arrives — a staircase. Either
way, the result is not the smooth waveform we wanted, and the difference shows up in the frequency domain
in a specific, predictable way:

**A sampled signal's spectrum repeats, endlessly, at every multiple of the sample rate.**

This is not a defect of a particular converter; it is what sampling *means*. A set of samples cannot
distinguish our intended 98.28 MHz-wide baseband signal from that same signal shifted up by 122.88 MHz, or
by 245.76 MHz — all of them pass through exactly the same points at the sample instants. The converter,
having only the samples, emits all of them at once. These unwanted copies are the **images**.

So the staircase coming out of the DAC contains:

```
the wanted signal    centred at 0, occupying ±49.14 MHz
image 1              the same thing centred at ±122.88 MHz
image 2              centred at ±245.76 MHz
…and so on
```

Radiating the images would put our transmission on top of other people's spectrum, so they must be
removed. That removal is the job of one analog low-pass filter after the converter — the **reconstruction
filter**. It passes everything up to the edge of the wanted band and blocks everything from the first
image upward.

### The transition band is what the oversampling buys

No analog filter switches from passing to blocking at a single frequency. It needs a **transition band**:
a span of frequency over which its response falls from full transmission to full rejection. The narrower
that span, the more filter stages are required, and the cost climbs steeply — more components, more group
delay, more sensitivity to temperature and tolerance.

Here is the whole argument, in three lines of arithmetic:

```
wanted band ends at          98.28 / 2  =  49.14 MHz
first image begins at   122.88 − 49.14  =  73.74 MHz
transition band available               =  24.60 MHz
```

That 24.6 MHz is the empty spectrum you identified, and now it has a job: it is the room the filter has to
get from "pass" to "block". A ratio of 73.74 / 49.14 ≈ 1.5 between the stop edge and the pass edge is a
comfortable, cheap, entirely ordinary filter.

(This corrects a looser phrasing used earlier: the transition band does not end at half the sample rate,
61.44 MHz. It ends where the first image begins, 73.74 MHz. Half the sample rate is only the midpoint —
the point of symmetry between the wanted band and its image.)

### Why a 3276-point transform is not merely inconvenient but impossible

Run the same three lines with no padding at all:

```
sample rate becomes    3276 × 30 kHz  =  98.28 MHz
wanted band ends at      98.28 / 2    =  49.14 MHz
first image begins at  98.28 − 49.14  =  49.14 MHz
transition band available             =   0 MHz
```

The image begins exactly where the wanted signal ends. There is no gap. A filter would have to fall from
full transmission to full rejection at a single frequency, which requires infinitely many stages — it
cannot be built at any price. This is the real reason for the padding, and it is why the practical
"powers of two are faster" reason is the lesser of the two: even if a 3276-point transform ran at the same
speed, we would still have to pad.

### One residual effect worth knowing

The staircase does one more thing: because each sample is *held* rather than being an instantaneous spike,
the wanted band comes out slightly tilted, sagging by a few tenths of a decibel toward its edges. This is
called **zero-order-hold droop**, and it is corrected digitally — a mild inverse tilt is applied before
the converter so the two cancel. It changes nothing conceptual, but it explains a pre-distortion stage
that otherwise looks unmotivated in a transmitter block diagram.

### The repetition is already there in the digital domain

One correction to a natural way of picturing this. It is tempting to think the sequence of 4096 numbers
has a spectrum that occupies 98.28 MHz and is simply empty above it, and that the converter is what
*creates* the copies. That is not quite right, and the difference matters.

Periodicity is a property of any sampled sequence, before any hardware is involved. The frequency content
of a discrete sequence is only defined up to the sample rate: bin 4000 and bin −96 are the same bin, and a
sinusoid at 100 MHz and one at −22.88 MHz pass through identical values at every sample instant. There is
no measurement, digital or physical, that could tell them apart. So the spectrum of the sequence is
*already* periodic with period 122.88 MHz — the copies exist the moment the IFFT finishes.

What the converter adds is not the copies but their **physical reality**: it turns a mathematical
ambiguity into radiated energy at real frequencies, and gives the copies an amplitude envelope (see
section 7). Before the converter the ambiguity is harmless, because nothing downstream in the digital
chain cares. After it, the copies are actual watts leaving actual transistors, and must be filtered away.

The practical upshot is the same either way, so the distinction can look pedantic. It is worth keeping
because it explains why the fix must be analog. No amount of digital processing can remove the images: at
122.88 Msample/s they are not *in* the data, they are an intrinsic property of what the data means. Only
the conversion to continuous time resolves the ambiguity, and only a continuous-time filter can then keep
the interpretation we intended.

### The receiver runs the argument backwards

The phone samples too, and there the word means what you expected: an analog waveform arriving at the
antenna is measured at regular instants. The same constraint applies in mirror image. If the phone sampled
at exactly 98.28 MHz, any energy above 49.14 MHz — a neighbouring operator's signal, wideband noise —
would fold *down* into the wanted band and be indistinguishable from it, which is **aliasing**. The
anti-aliasing filter that prevents this needs a transition band for exactly the same reason, and gets it
from exactly the same oversampling. The phone then runs a 4096-point FFT, discards the 820 bins it knows
are empty, and is left with the 3276 numbers the gNB put in.

---

## 7. The digital-to-analog converter

### What reaches it

Two sequences of real numbers, one for the in-phase and one for the quadrature rail, each carrying the
cyclic prefix already: 4384 samples per symbol rather than 4096, since 288 samples copied from the tail
were prepended. The prefix changes nothing about the conversion. It adds samples, not rate — the clock
stays at 122.88 MHz and the symbol simply lasts 35.68 µs instead of 33.33 µs. Two rails means two
converters, driven by the same clock.

### In theory: two operations, not one

Textbooks compress reconstruction into "the DAC converts numbers to a voltage". It is clearer as two
distinct steps, because they have different frequency-domain consequences.

**Step one — place the samples in continuous time.** Model the sequence as a train of impulses, each of
area equal to its sample, spaced by `T = 1/122.88 MHz = 8.14 ns`:

```
x_s(t) = Σ  x[n] · δ(t − n·T)
```

In frequency, this train has the periodic spectrum described in section 6: the wanted band around zero,
and identical copies around every multiple of 122.88 MHz, all with the **same amplitude**, out to
infinity. Nothing has been lost and nothing has been fixed; this is just the sequence written as a
continuous-time object.

**Step two — give each sample a shape.** A converter cannot emit an impulse, so it emits a pulse of some
finite shape `h(t)` per sample. The output is the convolution:

```
x(t) = Σ  x[n] · h(t − n·T)
```

Convolution in time is multiplication in frequency, so the pulse shape acts as an **envelope** over that
infinite comb of copies. Everything about the converter's frequency behaviour comes from `h(t)`.

- **The ideal choice** is `h(t) = sinc(t/T)`, whose spectrum is a perfect rectangle: it keeps the wanted
  band untouched and annihilates every copy. This is the reconstruction theorem. It is also unbuildable —
  the sinc extends infinitely in both directions, so it needs the whole future of the signal.
- **The real choice** is the **zero-order hold**: `h(t)` is a rectangle of width `T`, i.e. hold each value
  steady until the next sample arrives. The staircase. Its spectrum is a sinc *in frequency*:

```
|H(f)| = |sin(π·f/f_s) / (π·f/f_s)|
```

This envelope does two things, and it is worth putting numbers on both because they explain two otherwise
mysterious blocks in every transmitter.

```
at the band edge,  f = 49.14 MHz = 0.40·f_s   →  |H| = 0.757  =  −2.42 dB
at the first image, f = 73.74 MHz = 0.60·f_s  →  |H| = 0.504  =  −5.94 dB
```

The first number is **zero-order-hold droop**: the wanted band comes out tilted, sagging 2.4 dB at its
edges relative to its centre. Left alone this would distort the channel — the outer resource blocks would
arrive weaker than the inner ones. It is corrected digitally, by applying the inverse tilt before the
converter, which is why an "inverse-sinc" or "sinc-compensation" filter appears in the chain looking
unmotivated.

The second number is the sobering one. The hold suppresses the first image by only about 6 dB, where
regulation demands something like 45 to 60 dB. **The converter's own pulse shape does almost none of the
filtering work.** That is entirely the analog reconstruction filter's job, which is why section 6's
transition band is not a nicety but the thing that makes the transmitter legal.

### One sample at a time, or the whole block?

The two-step description above can be read two ways: each sample is turned into an impulse and shaped
immediately, or all 4384 impulses are assembled into a train first and the train is then filtered.

**Mathematically the two are the same thing.** Filtering is a linear operation, so shaping each impulse
and adding the results gives exactly what adding first and shaping afterwards gives. The impulse-train
formulation is chosen in textbooks only because it lets the whole conversion be written as a single
convolution, which makes the frequency-domain argument short.

Worth adding that in a real converter neither picture is literally enacted: there is no impulse anywhere
and no filter block. Samples are converted one at a time, and the rectangle is simply what a physical
switch does when it is left alone until the next clock edge. The hold is not something anyone adds — it
is what you get for free, and cannot avoid.

---

## 8. The three spectra, drawn

The frequency-domain argument of section 7 involves three objects multiplied together. This section draws
each one, because the shapes are not obvious and the product has a feature worth seeing.

### The time-domain output first

Yes — the staircase *is* the converter's output in time. Rectangle number `n` starts at `n·Ts`, is `Ts`
wide, and has the height of sample `x[n]`. They abut without gaps or overlap, so the result is one
continuous piecewise-constant voltage:

```
      ┌──┐
   ┌──┘  └──┐        each step:  width  Ts = 8.14 ns
───┘        └──┐                 height x[n]
               └──
   nTs
```

Nothing smooths it at this stage. The smoothing is the reconstruction filter's job, afterwards.

### Spectrum 1 — what the sequence itself contains

Start at the IFFT's input, since that is where we put the numbers in. Across the 4096 bins:

- 3276 bins hold QAM or reference-signal values. Their magnitudes are all roughly comparable — QAM points
  have similar amplitude and the reference symbols have magnitude 1 — while their phases are effectively
  random. So on a magnitude plot the occupied band looks like a **noisy flat block**, not a smooth curve.
- 820 bins hold exactly zero.

The block is 98.28 MHz wide and centred at zero. Then, by the periodicity of section 6, the same block
repeats around every multiple of 122.88 MHz, at **identical amplitude**, forever in both directions:

```
|X|
 │  ▓▓▓▓▓▓▓        ▓▓▓▓▓▓▓        ▓▓▓▓▓▓▓        ▓▓▓▓▓▓▓
 │  ▓▓▓▓▓▓▓        ▓▓▓▓▓▓▓        ▓▓▓▓▓▓▓        ▓▓▓▓▓▓▓
 └──┴─────┴────────┴─────┴────────┴─────┴────────┴─────┴──→ f
  −122.88            0             122.88          245.76   MHz
    image           wanted          image 1        image 2
```

Each block spans ±49.14 MHz about its centre, so between one block's upper edge (49.14) and the next
block's lower edge (73.74) there is the 24.6 MHz gap of section 6.

### Spectrum 2 — the rectangle's transform

A rectangle of width `Ts` in time transforms to

```
H(f) = Ts · sin(π·f·Ts) / (π·f·Ts)
```

which is the sinc function. Its shape:

- It equals `Ts` at `f = 0` and falls monotonically from there.
- Its **first null is at `f = 1/Ts = 122.88 MHz`** — that is, at the sample rate itself, not at half of it.
  This is the single most useful fact about the curve, and the one most often misremembered.
- Further nulls at every multiple: 245.76 MHz, 368.64 MHz, …
- Between the nulls are side lobes of decreasing height, the first peaking around −13 dB.
- It never reaches zero except at the nulls, and decays only as `1/f`. That slow decay is why it is a poor
  filter.

```
|H|
 1 ─┐
    └──┐
       └───┐
           └────┐
                └──────┐
 0 ─────────────────────╳─────────╲___╱────────╳──────→ f
   0      49.14   73.74      122.88            245.76   MHz
          band     image1     NULL              NULL
          edge     starts
```

### Spectrum 3 — the product, and what it does *not* do

Multiplying spectrum 1 by spectrum 2 gives the converter's actual output spectrum. Reading values off the
sinc at the four frequencies that matter:

```
f = 0          centre of wanted band     |H| = 1.000    0.00 dB
f = 49.14      edge of wanted band       |H| = 0.757   −2.42 dB
f = 73.74      inner edge of image 1     |H| = 0.504   −5.94 dB
f = 122.88     centre of image 1         |H| = 0.000     −∞
f = 172.02     outer edge of image 1     |H| = 0.216  −13.3 dB
```

Two things follow.

**The wanted band comes out tilted.** It entered flat and leaves sagging by 2.4 dB at its edges — the
droop of section 7. Outer resource blocks would arrive weaker than inner ones, so a matching upward tilt
is applied digitally beforehand to cancel it.

**The image is dented, not removed.** The null lands exactly at the *centre* of the first image, which
looks encouraging until you notice that a block 98.28 MHz wide has most of its energy nowhere near its own
centre. The attenuation across the image ranges from −∞ at 122.88 MHz to only −5.94 dB at its inner edge,
and it is the inner edge — the part closest to our wanted band, and the hardest for any filter to reach —
that is least attenuated. Worst case therefore governs: about 6 dB.

So the answer to "are we multiplying by a sinc in order to keep only the baseband copy?" is **no**. The
sinc keeps the baseband copy *and* passes the images at roughly half amplitude. It performs no useful
selection at all; it merely tilts what we want and lightly dents what we do not. Isolating the baseband
copy is entirely the analog reconstruction filter's job, and that is the whole reason section 6 spent so
long on its transition band.

A compact way to hold the three spectra together: **the sequence supplies infinitely many equal copies,
the hold supplies an envelope that decays too slowly to be of use, and the analog filter supplies the
actual selection.**

### Two different filters, and why their names collide

The rectangles in time and the analog reconstruction filter are **not the same object**. They are two
stages in series, and the whole argument above depends on keeping them apart:

```
samples ──▶ [ hold: each sample becomes a rectangle ] ──▶ staircase voltage
                                                              │
                                        ▼─────────────────────┘
        [ analog low-pass: a physical circuit ] ──▶ smooth waveform ──▶ up-conversion

        stage            what it is                     effect on image 1
        ─────────────────────────────────────────────────────────────────
        the hold         the converter's pulse shape       −6 dB
        analog low-pass  a separate circuit after it       −45 to −60 dB
```

The hold is not a component and cannot be chosen: it is what a switch does when it stays put between
clock edges. The analog low-pass is a real circuit sitting after the converter, deliberately designed,
occupying board space.

The name collides for a reason worth knowing, because it is where the intuition behind your question comes
from. In the ideal theory, reconstruction *is* a pulse shape: give every sample a sinc-shaped pulse and
the copies vanish exactly, with no further circuit needed. In that framing the pulse shape and the
reconstruction filter are genuinely the same thing, and textbooks call it "the reconstruction filter" for
that reason.

Hardware cannot produce a sinc pulse, so it substitutes the crudest possible stand-in — the rectangle —
and gets an envelope that is *shaped like* a sinc rather than a pulse that *is* a sinc. The distinction is
not cosmetic: a sinc in frequency has nulls and slowly decaying side lobes, whereas the rectangle in
frequency that the ideal method achieves has none. Hence the 6 dB.

So the honest way to describe the chain is: **the hold is a failed attempt at the reconstruction filter,
and the analog low-pass is the repair.** One name, two stages, because the second exists only to finish
what the first could not do.

---

## 9. The up-conversion

### It is one complex multiplication, not one real one

The short answer to "is it just multiplying by a cosine?" is no — it is multiplying by a cosine *and* a
sine and adding the results:

```
s(t) = I(t)·cos(2π·f_c·t) − Q(t)·sin(2π·f_c·t)
```

which is the same statement as

```
s(t) = Re{ x(t) · e^{ j2π·f_c·t } }        where  x(t) = I(t) + j·Q(t)
```

Two real multiplications and a subtraction implement one complex multiplication. This arrangement is
called a **quadrature modulator**, and the two carriers, `cos` and `−sin`, are the same oscillator with
one path delayed by a quarter period.

### Why a single cosine would not do

This is the part that repays a moment's thought, because "shift the spectrum up to `f_c`" sounds like
something one multiplication should achieve.

Our baseband signal is **complex**, and — crucially — its spectrum is **not symmetric**: subcarrier `+k`
and subcarrier `−k` carry different data, which is the whole point of using both halves of the band.

A real signal cannot have an asymmetric spectrum. Its transform always satisfies `X(−f) = X*(f)`, so the
negative half is a mirror of the positive half and carries no independent information. That is a
mathematical fact about real functions, not a limitation of any circuit.

So if we transmitted only `I(t)·cos(2π·f_c·t)`, the signal would be real, its spectrum would be forced
into symmetry, and the two halves of our band would be folded on top of each other — subcarrier `+k`
landing on subcarrier `−k`, irrecoverably mixed. Half the data would be destroyed, and the surviving half
corrupted by the other.

The quadrature modulator escapes this by making the transmitted signal real in a different way. Its
spectrum is

```
S(f) = ½ · [ X(f − f_c)  +  X*(−f − f_c) ]
```

Around `+f_c` sits the baseband spectrum, shifted, asymmetry intact. Around `−f_c` sits its conjugate
mirror. The signal is real, so its spectrum is symmetric — but the symmetry is now *between* the two
carrier frequencies rather than *within* our band. Nothing overlaps and nothing is lost. The negative-
frequency half is a bookkeeping consequence of realness; the antenna radiates one band, 98.28 MHz wide,
centred at 3.5 GHz.

**The `½` matters too**: the wanted energy is split between the two halves, so up-conversion costs 3 dB
relative to a naive reading of the baseband amplitude. This is a normal part of every link budget.

### What follows the mixer

Two more stages complete the model, and both are filters:

- **A bandpass filter** after the mixer. An ideal multiplier would produce only the two shifted copies
  above, but a real mixer switches rather than multiplies smoothly, so it also produces copies around the
  odd harmonics of the oscillator — near `3·f_c`, `5·f_c`. These are far away and easy to remove, but they
  must be removed, since radiating them would violate out-of-band emission limits.
- **The power amplifier**, and after it a final filter, because the amplifier's own nonlinearity
  regenerates energy just outside the band.

That last point connects up to OFDM specifically. An OFDM waveform is a sum of thousands of independent
subcarriers, so by the central limit theorem its amplitude is approximately Gaussian, with occasional
peaks far above its average. The **peak-to-average power ratio** is therefore high, and the amplifier must
be operated well below its maximum output to keep those peaks from being clipped — clipping spreads energy
into the neighbouring channel. This is the main reason the uplink uses a different waveform
(DFT-spread OFDM), where the phone's battery and amplifier cost matter more.

### The three impairments this model predicts

The idealized description above fails in three specific ways, and each has a visible signature in an OFDM
system. They are worth naming because they explain design choices elsewhere in the standard.

**I/Q imbalance.** If the two paths do not have exactly equal gain, or the phase between them is not
exactly 90°, the cancellation that kept the band asymmetric becomes imperfect. A weak mirrored copy of the
signal appears: subcarrier `+k` leaks into subcarrier `−k`. The leakage power relative to the wanted
signal is the *image rejection ratio*, and it appears directly in the error vector magnitude the standard
budgets.

**Local-oscillator leakage.** Some of the oscillator reaches the output without being modulated, producing
an unwanted tone at exactly `f_c` — which lands on whichever subcarrier sits at the centre of the band.
This is one reason NR lets the carrier be positioned so that the centre falls on a chosen subcarrier and
tells the phone where it is, rather than fixing it as LTE did (section 5).

**Phase noise.** A real oscillator's phase drifts, so `e^{j2π·f_c·t}` is really `e^{j(2π·f_c·t + φ(t))}`.
Its effect on OFDM splits neatly in two: the slowly varying part rotates *every* subcarrier by the same
angle in a given symbol — a **common phase error**, correctable because the DM-RS in that symbol rotates
with it — while the fast part spreads energy between neighbouring subcarriers as **inter-carrier
interference**, which cannot be undone. Phase noise grows with carrier frequency, which is why it is a
minor concern at 3.5 GHz and a dominant one in millimetre wave, where the standard adds a phase-tracking
reference signal specifically to follow it.

### Where this sits relative to the thesis

Our simulation contains none of this. It works with the complex baseband channel directly: no carrier, no
mixer, no imbalance, no phase noise. That is the standard idealization in the CSI-feedback literature and
it is defensible, since the impairments above are largely independent of the compression problem — they
degrade the channel estimate the phone starts from, rather than changing what a good compression of it
would look like. It is worth knowing they exist, because they are part of why a measured channel is never
as clean as a simulated one.

---

# Part II — The CSI loop, end to end

*Sections 1–9 are background: how a packet becomes a waveform. What follows is the loop the thesis is
about, followed all the way round, at the level of individual bits and resource elements. Nothing is
assumed. Every quantity is given with the value it takes in our system.*

**The system this example describes.**

```
carrier                3.5 GHz, FDD          downlink and uplink on different frequencies
bandwidth              100 MHz               273 resource blocks, 3276 subcarriers
subcarrier spacing     30 kHz                μ = 1, slot = 0.5 ms, 14 symbols
gNB array              8 × 8 = 64 elements   single polarization, vertical, λ/2 spacing
CSI-RS ports           32                    the standard's maximum; 64 elements virtualized down
UE                     1 antenna             so every UE's channel is a vector, and its rank is 1
users served together  K ≈ 8                 multi-user MIMO, one layer each
```

Two honest notes before starting, both of which a thesis examiner may raise.

**On FDD at 3.5 GHz.** Deployed 3.5 GHz systems (band n78) are time-division duplex; every paired
frequency-division band sits near or below 2.6 GHz. So the configuration above exists in no real network,
and the reason is worth stating properly, because it is not an oversight but a forced choice between two
halves of the thesis.

The two halves want different spectrum:

```
the CSI half needs         FDD          → bands n1, n3, n7 …  at 1.8 – 2.6 GHz
                                          because reciprocity in TDD removes the problem entirely

the positioning half wants 100 MHz      → band n78 at 3.5 GHz
                                          the 38.857 positioning scenario, and the widest
                                          contiguous bandwidth available anywhere in FR1
```

Note what this does and does not force. The **duplexing** requirement is real and cannot be traded away:
in a time-division system the gNB measures the uplink and reuses it, and there is no feedback problem to
solve. The **bandwidth** preference is softer. Paired FDD spectrum caps at roughly 40–50 MHz per channel
in the standard, and operators rarely hold more than 20 MHz contiguous — so a deployable version of this
system exists today at around 2 GHz with a fifth of our bandwidth. The array is unaffected: angular
resolution depends on aperture measured in wavelengths, so an 8 × 8 half-wavelength array resolves angle
identically at 2 GHz and at 3.5 GHz, merely occupying about 60 cm instead of 34 cm.

**How much localization accuracy that bandwidth is worth is an open question, and the obvious estimate is
probably wrong for our method.** TR 38.857's bandwidth scaling — roughly 9 m at 90% for 100 MHz against
40 m for 5 MHz — is derived for *timing-based* methods, where accuracy is set by how sharply the first
arrival can be resolved and therefore tracks bandwidth directly. Our method is a learned fingerprint of
the whole multipath signature, and our own sweep found the opposite dependence: holding the tap count at
64, localization got *worse* as bandwidth rose (p50 6.3 m at 100 MHz, 9.2 m at 200 MHz, 12.2 m at
400 MHz), because the delay window `n_taps/B` shrank from 192 m to 48 m and truncated the far multipath
carrying the fingerprint. In NLOS the position lives in the *coverage* of the delay profile, not in
first-path resolution.

Dropping to 20 MHz therefore has two opposing effects — resolution coarsens to about 15 m per tap, while
the delay window widens to roughly 960 m — and which dominates has not been measured. **Running the sweep
downward is an open experiment**, and a cheap one: the infrastructure exists (`rt_bandwidth_sweep.py`,
`exp/exp_bandwidth_loc.py`) and this is the same study in the other direction. Either outcome is worth
having. Modest degradation would let the thesis claim the pipeline works in a deployable 2 GHz FDD
configuration, making 3.5 GHz a favourable choice rather than a necessary one. Severe degradation would
quantify the bandwidth dependence of learned CSI-fingerprint localization, which is a contribution in
itself and justifies the carrier by measurement instead of by convention.

Worth knowing either way: Release 18 added **PRS/SRS bandwidth aggregation** so that positioning can
synthesise a wider effective bandwidth from several carriers. An FDD operator holding both n1 and n3 could
aggregate toward our bandwidth for positioning, at the cost of the ambiguities that non-contiguous
sampling across widely separated bands introduces.

So the configuration is a composite: the carrier and bandwidth of the 3.5 GHz positioning scenario,
operated under an assumed FDD duplex so that the feedback problem exists. This is also the conventional
pairing in the CSI-feedback literature. Declare it as a modelling assumption; do not present it as a
deployment.

**On the UE having one antenna.** With a single receive antenna the channel to a given user on a given
subcarrier is a **vector** of 64 complex numbers, not a matrix, and the number of layers that user can
receive — the *rank* — is 1. Everything about rank reporting in §15.1 therefore degenerates in our system.
The capacity gain comes from serving many users at once, not from stacking layers onto one user.

This is not merely an assumption of convenience: it was tested and the higher-rank case was measured to be
worse. See §15.1.

---

## 10. Why the loop exists at all

The gNB wants to transmit to K users on the same time and frequency resources simultaneously. To do that
it must send each user's signal along a direction in which the *other* users hear as little as possible.
Computing those directions requires knowing, for every user and every subcarrier, the vector

$$ \mathbf{h}_k(f) \in \mathbb{C}^{64}, \qquad \text{one complex number per antenna element.} $$

describing how a signal leaving each element arrives at user $k$. This vector is the **channel state
information**. Everything below is the machinery for getting it into the gNB's hands.

**Why the gNB cannot simply measure it.** In a frequency-division system the downlink and the uplink use
different carrier frequencies, typically tens or hundreds of megahertz apart. The propagation environment
is the same — the same buildings, the same reflections — but the phase each path contributes is
$e^{-\mathrm{j}2\pi f\tau}$, so a frequency shift $\Delta f$ rotates it by $2\pi\,\Delta f\,\tau$. With
$\tau = 1\ \mu$s and $\Delta f = 100$ MHz that is $2\pi \times 100$ radians — a hundred complete turns. The uplink channel is therefore *statistically* related to the downlink one
(same angles, same delays, similar path strengths) but not *numerically* equal to it. The gNB can learn
directions from uplink measurements; it cannot learn the per-subcarrier complex vector it needs for
precoding.

In a time-division system this problem disappears: both directions use the same frequency, so the gNB
measures the uplink and reuses it directly. This is **reciprocity**, and it is the reason CSI feedback is
an FDD problem.

So the downlink channel must be measured *by the UE*, which can observe it, and then reported *to the
gNB*, which needs it. The report has to travel over the uplink, where every bit costs capacity that could
have carried user data. **That trade — accuracy of the reported channel against the number of bits spent
reporting it — is the thesis.**

---

## 11. Step 1: the network configures the measurement

Nothing about CSI is automatic. Before a single reference symbol is transmitted, the gNB sends the UE an
`RRCReconfiguration` message describing exactly what will be transmitted, where, when, and what the UE is
to send back. This message goes over the control plane, is acknowledged, and is valid for minutes.

It is worth seeing the actual structure, because the names appear throughout the standard and in every
system-level simulator.

### 11.1 The resource: what will be transmitted

```
NZP-CSI-RS-Resource                      "non-zero-power CSI-RS resource"
  scramblingID  (n_ID)     = 641          any value 0 … 1023
  periodicityAndOffset     = slots20, offset 3
  powerControlOffsetSS     = 0 dB
  resourceMapping                         a CSI-RS-ResourceMapping:
      nrofPorts            = p32          {p1,p2,p4,p8,p12,p16,p24,p32}
      cdm-Type             = cdm8-FD2-TD4 {noCDM, fd-CDM2, cdm4-FD2-TD2, cdm8-FD2-TD4}
      density              = one          a choice: one / three / dot5{evenPRBs,oddPRBs}
      firstOFDMSymbolInTimeDomain = 5     0 … 13
      frequencyDomainAllocation = other   a 6-bit bitmap, for this row
      freqBand                            a CSI-FrequencyOccupation:
          startingRB       = 0            both multiples of 4,
          nrofRBs          = 276          clamped to the bandwidth part
```

Everything describing *where* the signal lands is nested inside `resourceMapping`; only the identity,
the schedule and the power sit beside it. And the row of the mapping table from §12.3 is never signalled
— the UE **derives** it, by matching the port count, density and CDM type it was given.

Read that as a sentence: *"every 20 slots, in the slot whose number modulo 20 is 3, on OFDM symbol 5 and
the three after it, across the whole band, I will transmit 32 distinguishable reference signals generated
from seed 641, at the same power as the synchronisation signals."*

Two details of that listing are worth not glossing over. `powerControlOffsetSS` is the ratio of CSI-RS
energy per resource element to that of the synchronisation block, so $0$ dB is what makes the sentence
above say "at the same power". And the frequency occupancy cannot be stated as "273 resource blocks":
`startingRB` and `nrofRBs` must both be multiples of 4, so the way to cover a 273-block bandwidth part is
to ask for 276 and let it clamp.

**Periodicity 20 slots = 10 ms.** This is the first design trade of the loop. Measure more often and the
report is fresher, at the cost of more downlink resource elements spent on something that carries no data.
Measure less often and the channel has changed by the time the gNB uses the report — the **channel ageing**
problem, which is what makes UE mobility hard.

### 11.2 The interference resource

```
CSI-IM-Resource                     "CSI interference measurement"
  csi-IM-ResourceElementPattern = pattern1   4 resource elements
  periodicityAndOffset          = slots20, offset 3
```

These are resource elements on which this gNB deliberately transmits **nothing**. Whatever the UE receives
there is, by construction, interference from other cells plus thermal noise. The UE needs this number to
compute a signal-to-interference-plus-noise ratio; without it, it could measure signal strength but not
signal *quality*.

### 11.3 The report: what must come back

```
CSI-ReportConfig
  resourcesForChannelMeasurement  → the CSI-RS of §11.1
  csi-IM-ResourcesForInterference → the CSI-IM of §11.2
  reportConfigType         = periodic
      reportSlotConfig     = slots40, offset 7
      pucch-CSI-ResourceList = <PUCCH format 3 resource, 4 resource blocks>
  reportQuantity           = cri-RI-PMI-CQI
  codebookConfig
      codebookType         = typeI-SinglePanel
      n1-n2                = eight-two          32 ports: 8 × 2 positions, 2 polarizations
      codebookSubsetRestriction = <bitmap>
  reportFreqConfiguration
      cqi-FormatIndicator  = widebandCQI        {widebandCQI, subbandCQI}
      pmi-FormatIndicator  = subbandPMI         {widebandPMI, subbandPMI}
      csi-ReportingBand    = subbands18         a bitmap, 3 … 19 subbands
  cqi-Table                = table1             selects the CQI table of §15.3
  timeRestrictionForChannelMeasurements = notConfigured
```

The first two lines are the ones that tie the section together: a report configuration does not contain
its own measurement, it *points* at the resource configurations of §11.1 and §11.2. Measurement and
reporting are separate objects, joined here.

Again as a sentence: *"every 40 slots, on the PUCCH resource I have reserved for you, send me a rank
indicator, a precoder index per subband, and one wideband channel quality index, choosing the precoder
from the Type-I single-panel codebook."*

Note that the report period (40 slots) is longer than the measurement period (20 slots). Measurement and
reporting are decoupled: the UE may average several measurements into one report.

**Where the thesis intervenes.** `reportQuantity` is the field that decides everything downstream. The
standard's options are, in the terms of TR 38.843:

- **Option 1** — report an *implicit* channel: an index into a codebook, i.e. "use precoder number 4712".
- **Option 2** — report an *explicit* channel: a description of $\mathbf{h}$ itself.

Every deployed system today uses Option 1, because Option 2 was historically far too expensive in bits.
The thesis is an Option-2b system: the report is a learned 512-bit description of the channel itself. The
entire rest of the configuration above — the reference signals, the timing, the PUCCH resource — is
unchanged. Only the contents of the report differ.

---

## 12. Step 2: the gNB generates and transmits CSI-RS

Slot number 23 arrives (23 mod 20 = 3, so this is a measurement slot).

### 12.1 The pseudo-random sequence, bit by bit

The standard specifies a *Gold sequence*: two 31-stage shift registers whose outputs are added modulo 2.
The construction is worth writing out once, because "pseudo-random sequence" otherwise sounds vague and it
is in fact completely deterministic.

Register 1 is fixed, the same in every cell and every slot:
$$ x_1(n+31) = \bigl(x_1(n+3) + x_1(n)\bigr) \bmod 2, \qquad x_1(0)=1,\; x_1(1),\dots,x_1(30)=0. $$

Register 2 is the one that carries the configuration, seeded bit by bit from $c_{\text{init}}$:
$$ x_2(n+31) = \bigl(x_2(n+3) + x_2(n+2) + x_2(n+1) + x_2(n)\bigr) \bmod 2, \qquad x_2(i) = \left\lfloor \frac{c_{\text{init}}}{2^{i}} \right\rfloor \bmod 2 . $$

The output is their modulo-2 sum, taken after discarding $N_C = 1600$ terms so that no start-up transient
survives into the first bit used:
$$ c(n) = \bigl(x_1(n + N_C) + x_2(n + N_C)\bigr) \bmod 2 . $$

The seed itself is
$$ c_{\text{init}} = \Bigl(2^{10}\,\bigl(14\,n_{\text{slot}} + l + 1\bigr)\bigl(2\,n_{\text{ID}} + 1\bigr) + n_{\text{ID}}\Bigr) \bmod 2^{31} $$

with $n_{\text{ID}} = 641$ from the configuration, $n_{\text{slot}} = 23$, and $l$ the OFDM symbol. Because
$l$ enters the seed, **each of the four symbols carrying CSI-RS uses a different sequence**. Both gNB and
UE compute this identically; nothing is transmitted to synchronise it.

Pairs of output bits become QPSK symbols:
$$ r(m) = \frac{1}{\sqrt{2}}\bigl(1 - 2c(2m)\bigr) \;+\; \mathrm{j}\,\frac{1}{\sqrt{2}}\bigl(1 - 2c(2m+1)\bigr) $$

Four possible values, each of magnitude exactly 1. That unit magnitude is not decoration — it is what
makes the UE's estimation step a single multiplication instead of a division (§14.1).

### 12.2 Virtualization: turning 64 elements into 32 ports

Everything that follows is written in terms of *ports*, so the ports have to exist first. Our array has 64
elements and the standard allows a CSI-RS resource at most 32 ports, which means the two are not the same
thing and something must map between them.

**A port is defined by what the UE can tell apart, not by hardware.** The standard's definition is that
two signals are on the same antenna port if the channel carrying one can be inferred from the channel
carrying the other. Nothing there mentions a physical antenna. A port is one column of the channel the UE
is able to measure — no more.

**The mapping.** A fixed matrix $\mathbf{V} \in \mathbb{C}^{64 \times 32}$ sits between them: the signal
$x_p$ intended for port $p$ is fed to the 64 elements with the weights in column $p$,
$$ \mathbf{x}_{\text{elements}} \;=\; \mathbf{V}\,\mathbf{x}_{\text{ports}} \;=\; \sum_{p=1}^{32} x_p\,\mathbf{v}_p , $$
which says it plainly: what the array radiates is a linear combination of the columns of $\mathbf{V}$, one
column per port, each weighted by that port's own signal. Column $\mathbf{v}_p \in \mathbb{C}^{64}$ is
therefore the *only* pattern port $p$ can ever produce.
so a signal leaving port $p$ reaches the UE through the combination
$\mathbf{v}_p^{\mathsf{H}}\mathbf{h}$, and what the UE measures is
$$ \mathbf{h}_{\text{eff}} \;=\; \mathbf{V}^{\mathsf{H}}\mathbf{h} \;\in\; \mathbb{C}^{32} . $$

#### What V actually looks like

The usual construction is a **sub-array**: each port drives a small fixed group of elements, and the
groups tile the array. For our $8 \times 8$ panel, pair the elements vertically — rows $2t$ and $2t+1$ for
$t = 0,1,2,3$ — so a port is identified by (vertical pair $t$, column $n$), giving $4 \times 8 = 32$
ports. Column $p$ of $\mathbf{V}$ is then almost all zeros:
$$ [\mathbf{v}_p]_{m,n} \;=\; \begin{cases} \tfrac{1}{\sqrt{2}} & (m,n) = (2t,\,n_p) \\[2pt] \tfrac{1}{\sqrt{2}}\,e^{\mathrm{j}\psi} & (m,n) = (2t+1,\,n_p) \\[2pt] 0 & \text{otherwise.} \end{cases} $$

[![Three-panel figure of antenna port virtualization. Panel A shows the physical array: 64 elements in an 8 by 8 grid spaced half a wavelength apart in both directions, about 34 cm square at 3.5 GHz, with dashed outlines grouping the rows into four vertical pairs. Panel B opens one such pair, the column of the matrix V for one port: two elements with weights one over root two and e to the j psi over root two, everything else zero, with the phase centre marked midway between them; psi equals minus pi sine of the tilt angle and is a fixed electrical downtilt set at cell planning, and V Hermitian V equals the 32 by 32 identity because the pairs are disjoint and normalized. Panel C shows what the UE sees: 32 ports on a 4 by 8 lattice, numbered 0 to 31, with the vertical spacing now a full wavelength while the horizontal spacing stays half a wavelength. A band across the bottom gives the price: a lattice spaced one wavelength apart has grating lobes, suppressed by the sub-array's own pattern null only while the digital steering equals the fixed tilt, the ratio of grating lobe to main lobe being the absolute tangent of pi over two times the difference of the sines, zero when steering matches the tilt and about minus 11 decibels ten degrees away.](../../figures/port_virtualization.svg)](../../figures/port_virtualization.svg)

**Figure 12-2 — 64 elements become 32 ports.** The array is unchanged; only what the UE can address
changes. Panel C is the array as the standard, the codebooks and our encoder all see it.

Three things are worth reading off that:

- **The phase $\psi$ is a fixed electrical downtilt.** Setting $\psi = -\pi\sin\theta_{\text{tilt}}$ points
  each two-element sub-array at $\theta_{\text{tilt}}$. It is chosen once when the cell is planned and
  does not change per user.
- **The columns are orthonormal**, $\mathbf{V}^{\mathsf{H}}\mathbf{V} = \mathbf{I}_{32}$, because distinct
  ports use disjoint element pairs and the $1/\sqrt{2}$ normalizes each. So no port leaks into another,
  and no energy is created or lost by the mapping.
- **The array's elevation behaviour changes.** Two elements $\lambda/2$ apart merge into one sub-array
  whose phase centre sits between them, so the *ports* are spaced $\lambda$ apart vertically — double the
  safe limit. A lattice at that spacing has a **grating lobe**, a second unwanted beam at
  $\sin\theta_g = \sin\theta_0 \pm 1$. What rescues it is that the sub-array now has a pattern of its own,
  and that pattern is zero exactly where the grating lobe falls — but only while the digital steering
  $\theta_0$ coincides with the built-in tilt $\theta_{\text{tilt}}$. Away from it the cancellation
  degrades as
  $$ \frac{\text{grating lobe}}{\text{main lobe}} \;=\; \Bigl\lvert \tan\Bigl(\tfrac{\pi}{2}\bigl(\sin\theta_0 - \sin\theta_{\text{tilt}}\bigr)\Bigr)\Bigr\rvert , $$
  which is $0$ when the two agree and already $-11$ dB just $10^\circ$ away, putting a real second beam
  near $-56^\circ$ in elevation. Usable elevation coverage is therefore narrower than the raw array's,
  and that is precisely the trade being made — acceptable in a macro cell, where users span a wide
  azimuth but only a narrow band of elevations.

#### Is it always built this way?

No, and this matters more than it first appears: **$\mathbf{V}$ is not standardized.** The specification
defines what a port *is* and how many there may be, never how one is formed. It is a vendor's choice,
invisible to the UE, and it does not need to be signalled — the UE measures whatever ports it is given
and reports on those. Different CSI-RS resources in the same cell may even use different $\mathbf{V}$, so
two resources can be beamformed in different directions and appear to the UE as two unrelated channels
although they leave the same physical array.

**The one guarantee the UE gets is consistency.** It may assume that whatever $\mathbf{V}$ was applied to
the CSI-RS will also be applied to data precoded according to the report it sends back. Without that
promise the report would be meaningless: the UE recommends a precoder expressed in *port* space, and it
has no way of expressing anything in element space, since it cannot see the elements. Common variants of
$\mathbf{V}$:

| construction | column of $\mathbf{V}$ | note |
|---|---|---|
| sub-array (above) | two adjacent elements, fixed phase | the usual choice; keeps full aperture |
| element selection | a single element, 32 of the 64 used | simple, but half the array's power is idle |
| DFT beam virtualization | a full steering vector $\mathbf{a}(\phi,\theta)$ | each port *is* a fixed beam; good for coarse sector scanning |
| polarization pairing | one element of each polarization | on a dual-polarized panel, halves the count without touching geometry |

It can also differ between CSI-RS resources in the same cell, and be reconfigured when the cell is
re-planned.

#### Why this is the most consequential idealization in our pipeline

$\mathbf{V}^{\mathsf{H}}$ maps $\mathbb{C}^{64} \to \mathbb{C}^{32}$, so its null space has dimension at
least $64 - 32 = 32$. Any component of $\mathbf{h}$ lying in $\operatorname{null}(\mathbf{V}^{\mathsf{H}})$
is destroyed **at the transmitter, before propagation**, and no amount of UE processing recovers it. Half
the channel's dimensions never leave the mast.

Our simulation sets $\mathbf{V} = \mathbf{I}_{64}$ in effect, feeding the network the full 64-element
$\mathbf{h}$. The consequence cuts in opposite directions for the two halves of the thesis:

- **For compression, this is conservative.** We compress a 64-dimensional object where a real system
  compresses a 32-dimensional one, so our problem is the harder of the two and the result carries over.
- **For localization, it is optimistic.** Position information living in the discarded subspace would in
  truth be unavailable, so our accuracy figures are an upper bound on what a 32-port UE could reach.

That asymmetry belongs in the thesis as a stated assumption. It is also a cheap experiment to close:
apply a plausible $\mathbf{V}$ to the existing dataset, retrain, and compare.

### 12.3 Mapping 32 ports onto resource elements

Now the harder part. Thirty-two signals must be transmitted such that the UE can separate them.

[![Resource grid of one physical resource block during a CSI-RS slot, 14 OFDM symbols across and 12 subcarriers down. Symbols 0 and 1 carry PDCCH and symbol 2 carries DM-RS. Thirty-two resource elements carry CSI-RS as four CDM groups, each occupying one pair of adjacent subcarriers across OFDM symbols 5 to 8, so each group holds 8 resource elements and carries 8 antenna ports superimposed: group 1 ports 3000 to 3007, group 2 ports 3008 to 3015, group 3 ports 3016 to 3023, group 4 ports 3024 to 3031. Every cell is labelled with its position pair k-prime and l-prime inside the group's code. A panel on the right opens group 1 up, showing its eight resource elements each carrying its own sequence value r shared by all eight ports, and the Walsh construction in which port s uses frequency row s modulo 2 and time row s divided by 2. A worked example multiplies the codes of ports 3004 and 3007 and sums to zero. A closing note warns the separation holds only while the channel is constant across all eight resource elements.](../../figures/csirs_cdm8_grid.svg)](../../figures/csirs_cdm8_grid.svg)

**Figure 12-1 — the 32-port CSI-RS pattern in one PRB.** Read it as three nested facts: four groups
separated by *position* in frequency, eight ports per group separated by *code*, and one sequence value
per resource element shared by all eight of them.

**Density**, written $\rho$ in the standard, is how many resource elements each port gets per resource
block. It is the setting that trades measurement overhead against how finely the channel is sampled in
frequency:

```
ρ = 3     3 REs per PRB per port     single-port resources only; this is the tracking
                                     reference signal, TRS
ρ = 1     1 RE  per PRB per port     our configuration
ρ = 0.5   1 RE per port, in every    NOT available at 4, 8 or 12 ports
          OTHER PRB                  the configuration also says odd or even blocks
```

At $\rho = 0.5$ the overhead halves, but the channel is only measured in every second resource block, so
the frequency sampling is twice as coarse. That is harmless while the coherence bandwidth of §14.3 spans
several resource blocks, and it starts to hurt when the delay spread is large — the same trade, in
frequency, that the periodicity of §11.1 makes in time. (That periodicity is itself chosen from a wide
range: every 4th slot at the fastest, every 640th at the slowest. Our 20 sits near the middle.)

With $\rho = 1$, then, each port occupies **one resource element per resource block**, so 32 ports occupy
32 of the 168 resource elements in a resource block — but only in the slots where CSI-RS occurs, one in
twenty, giving an average cost of about 1% of the downlink.

Those 32 resource elements are arranged as **four groups of eight**: code division by 8, multiplied by
frequency division by 4. Within one group, 8 ports share the same 8 resource elements — 2 adjacent
subcarriers × 4 adjacent OFDM symbols — and are separated by code.

Where those elements sit is set by the configuration, but not freely. The standard places them at
$$ k = n N_{\text{sc}}^{\text{RB}} + \bar{k} + k' , \qquad l = \bar{l} + l' , $$

with $n$ the resource-block index, $\bar{k}$ and $\bar{l}$ the group's position from
`frequencyDomainAllocation` and `firstOFDMSymbolInTimeDomain`, and $k' \in \{0,1\}$, $l' \in \{0,1,2,3\}$
walking the group's own 8 elements. For this configuration $\bar{k} = 2f(i)$, so **the pairs always begin
on an even subcarrier** — four of the six possible even starts are used. All four groups share the same
$\bar{l}$, so they occupy the *same* four symbols and differ only in frequency.

Ports are then numbered
$$ p = 3000 + s + jL , \qquad s = 0,\dots,L-1, \quad j = 0,\dots,N/L - 1 , $$

with $L = 8$ the group size, $s$ the index into the code table and $j$ the group, counted upward in
frequency first. So group 1 holds ports 3000–3007, group 2 holds 3008–3015, and so on — a consecutive run
per group rather than every fourth port.

One consequence is easy to miss. The sequence index is
$$ m' = \lfloor n\alpha \rfloor + k' + \bigl\lfloor \bar{k}\rho / N_{\text{sc}}^{\text{RB}} \bigr\rfloor , \qquad \alpha = 2\rho \ \text{ for } X > 1, $$

which at $\rho = 1$ reduces to $m' = 2n + k'$ — it does not depend on $\bar{k}$. **Every resource block
therefore consumes just two sequence values per symbol, and all four CDM groups reuse the same two.**
Across the band that is $2 \times 273 = 546$ values per OFDM symbol, and since $l$ enters $c_{\text{init}}$
each of the four symbols draws them from a fresh sequence.

The transmitted value at a resource element is

$$ a^{(p)}_{k,l} \;=\; \beta \; w_f^{(p)}(k')\; w_t^{(p)}(l')\; r(m) $$

where

- $r(m)$ is the sequence value, **identical for all 8 ports** in the group;
- $w_f^{(p)}(k') \in \{+1,-1\}$ is the cover code across the 2 subcarriers, $k' \in \{0,1\}$;
- $w_t^{(p)}(l') \in \{+1,-1\}$ is the cover code across the 4 symbols, $l' \in \{0,1,2,3\}$;
- $\beta$ scales the power to the configured level.

The eight code pairs are chosen mutually orthogonal, meaning that for two different ports $p \neq q$
$$ \sum_{k'}\sum_{l'} w_f^{(p)}(k')\,w_t^{(p)}(l')\; w_f^{(q)}(k')\,w_t^{(q)}(l') \;=\; 0 , $$

which is exactly the statement that they are distinct rows of a Walsh–Hadamard matrix. Written out for the
first four ports:

```
port      k'=0,l'=0   k'=1,l'=0   k'=0,l'=1   k'=1,l'=1   …
 3000        +1          +1          +1          +1
 3001        +1          −1          +1          −1
 3002        +1          +1          −1          −1
 3003        +1          −1          −1          +1
```

Any two rows agree in exactly half their positions and disagree in the other half, so their inner product
is zero. That is the entire mechanism by which 8 signals occupy the same 8 resource elements and remain
separable.

The eight codes are built by pairing a 2-point Walsh code in frequency with a 4-point one in time, port
$s$ taking $w_f$ row $s \bmod 2$ and $w_t$ row $\lfloor s/2 \rfloor$, which is where $2 \times 4 = 8$
comes from. The four $w_t$ rows, in order, are $[+1\,+1\,+1\,+1]$, $[+1\,-1\,+1\,-1]$,
$[+1\,+1\,-1\,-1]$ and $[+1\,-1\,-1\,+1]$.

### Why code rather than position

The obvious alternative is to give every port its own resource element — plain frequency multiplexing,
no codes at all. It would use the same 32 resource elements. So the machinery above has to be earning
something, and it is worth seeing exactly what, because the answer is not "fewer resources".

Write $\beta$ for the amplitude one port places on one resource element (so $\beta^2$ is its power there,
set by `powerControlOffsetSS`), $c_p(i) = w_f^{(p)}(k')\,w_t^{(p)}(l')$ for the $\pm 1$ code of port $p$
at resource element $i$, $h_p$ for the channel from port $p$, and $n_i$ for the noise at element $i$, of
variance $N$. In both layouts the UE has already stripped $r(m)$, which it can do exactly because
$\lvert r(m)\rvert = 1$.

**The constraint that decides it.** Each port drives its own power amplifier, and an amplifier limits
*amplitude*, not total energy: it caps $\beta$, but says nothing about how many resource elements the port
may occupy. That asymmetry is what makes spreading worthwhile.

**Without codes.** Port 0 sits alone on one resource element:
$$ y \;=\; h_0\,\beta + n , \qquad \hat h_0 \;=\; \frac{y}{\beta} \;=\; h_0 + \frac{n}{\beta}, \qquad \operatorname{var}(\hat h_0) \;=\; \frac{N}{\beta^{2}} . $$

On the other seven elements of what would have been its group, that amplifier is idle. It cannot make up
for this by transmitting at $8\beta$ on its own element, because $8\beta$ exceeds the cap.

**With codes.** Port 0 transmits at the same amplitude $\beta$ on all 8 elements, so its amplifier runs at
full output eight times instead of once. Every element carries all 8 ports at once:
$$ y_i \;=\; \beta\sum_{q} h_q\,c_q(i) \;+\; n_i , \qquad i = 1,\dots,8 . $$

The UE correlates with port 0's code. The signal terms collapse by orthogonality, since
$\sum_i c_0(i)c_q(i)$ is $8$ for $q=0$ and $0$ otherwise:
$$ \sum_i c_0(i)\,y_i \;=\; 8\beta h_0 \;+\; \underbrace{\sum_i c_0(i)\,n_i}_{Z} , \qquad \hat h_0 \;=\; h_0 + \frac{Z}{8\beta} . $$

The noise terms are independent, so their variances add, and $\lvert c_0(i)\rvert = 1$ leaves each
contribution untouched:
$$ \operatorname{var}(Z) = \sum_i \lvert c_0(i)\rvert^{2} N = 8N , \qquad \operatorname{var}(\hat h_0) = \frac{\operatorname{var}(Z)}{(8\beta)^{2}} = \frac{8N}{64\beta^{2}} = \frac{N}{8\beta^{2}} . $$

**Eight times smaller, for the same $\beta$ and the same 32 resource elements** — the 9 dB that reappears
in §14.2. The mechanism in one line: the signal added *coherently*, gaining a factor 8 in amplitude and
therefore 64 in power, while the noise added *incoherently* and gained only 8. No amplifier was
overdriven; the element now carries $8\beta^{2}$, but from eight separate amplifiers.

**And a second thing, which matters just as much.** What the precoder needs is not each $h_p$ on its own
but the *phases between* them. Suppose two ports have genuinely identical channels,
$h_0(f) = h_1(f)$ for every $f$, and a single path of delay $\tau$, so $h_p(f) \propto e^{-\mathrm{j}2\pi f\tau}$.

Measured on different subcarriers, one spacing $\Delta f$ apart, the UE obtains
$$ \frac{\hat h_1}{\hat h_0} \;=\; \frac{h_1(f_k + \Delta f)}{h_0(f_k)} \;=\; e^{-\mathrm{j}2\pi \Delta f \tau}, \qquad 2\pi (30\ \text{kHz})(1\ \mu\text{s}) = 0.19\ \text{rad} = 10.8^{\circ} . $$

It concludes the two ports are $10.8^\circ$ apart when they are identical — the phase came from the
channel's frequency response, not from the array — and the reported precoder is steered wrong by that
much, rising to $32^\circ$ at a delay spread of 3 µs. Measured on the *same* elements, as CDM does, the
channel's phase is common to both and cancels in the ratio, giving $\hat h_1/\hat h_0 = 1$.

So the codes buy energy per port and an uncorrupted cross-port phase, neither of which is a saving in
resource elements.

**The assumption this buys, and its price.** Separation works only if the channel is the *same* at all 8
resource elements — otherwise the sum the UE receives is not the sum the codes were designed to unmix.
Over 2 subcarriers (60 kHz) and 4 symbols (about 143 µs) that is usually true, but it fails for very long
delay spreads (channel varies quickly in frequency) or fast movement (varies quickly in time). This is one
of the concrete reasons CSI degrades at speed.

### 12.4 Onto the air

From here the CSI-RS resource elements travel the ordinary path of section 4: they sit in the resource
grid alongside PDCCH, DM-RS and other users' data; each transmit chain takes its own IFFT; the cyclic
prefix is prepended; the converters and the mixer produce a real waveform at 3.5 GHz. Nothing about CSI-RS
is special from the IFFT onward.

**There are 32 transform chains, not 64.** One per *port*, because the virtualization of §12.2 is built
into the hardware: each chain ends in an amplifier, and behind that amplifier a passive splitter and fixed
phase shifter feed the port's two elements. The pairing never appears in the digital signal at all — it is
soldered in. That is also what makes §12.3's argument concrete, since the amplifier that caps $\beta$ is
the one at the end of a port's chain.

[![Block diagram of the CSI-RS transmit chain. A dashed box at the top left holds the part shared by all 32 ports: c-init, formed from slot, symbol and scrambling identity, feeds a Gold generator built from two shift registers, whose bit stream c of n feeds a QPSK mapper producing r of m. That sequence drops into the per-port chain below, drawn once in front of two faded copies labelled times 32 ports. The chain runs left to right: multiply by the cover code w, multiply by beta for power, giving a of k and l; resource-element mapping, into which PDCCH, DM-RS and PDSCH also feed from above; a 4096-point IFFT producing x of n; cyclic prefix insertion; a digital-to-analogue converter producing I and Q. A dashed vertical line marks the boundary between digital and analogue. After it a mixer driven by a 3.5 GHz local oscillator, then a power amplifier producing s of t. Beyond the amplifier, inside a dashed box marked analogue, two elements per port, a passive splitter sends the signal to two radiating elements, the lower one through a fixed phase shifter psi.](../../figures/csirs_tx_chain.svg)](../../figures/csirs_tx_chain.svg)

**Figure 12-3 — the whole transmitting half of the loop, in one path.** Everything left of the dashed
line is digital and exists 32 times over; everything right of it is one port's analog chain, ending in the
two elements that §12.2 paired together.

---

## 13. Step 3: what the channel does to it

The waveform leaves 64 elements, reflects and diffracts around the scene, and arrives at the UE's single
antenna. This section is the physics the thesis simulates with ray tracing.

### 13.1 One path

A single propagation path is described by four numbers: a complex gain $\alpha$ (amplitude and phase), a
delay $\tau$, and a direction of departure given by azimuth $\phi$ and elevation $\theta$.

The direction matters because the 64 elements sit at different physical positions, so a plane wave leaving
in direction $(\phi,\theta)$ departs from each element with a different phase. An element displaced by
$\mathbf{d}$ from the array origin leads the origin by $\mathbf{k}^{\mathsf{T}}\mathbf{d}$, where
$\mathbf{k}$ is the wave vector of magnitude $2\pi/\lambda$. For our $8\times 8$ planar array with
half-wavelength spacing, $\|\mathbf{d}\|$ is a multiple of $\lambda/2$, the factor $2\pi/\lambda$ becomes
$\pi$ per element step, and the element at row $m$ and column $n$ contributes
$$ a_{m,n}(\phi,\theta) \;=\; \exp\!\Bigl(\mathrm{j}\pi\bigl(m\sin\theta \;+\; n\sin\phi\cos\theta\bigr)\Bigr), \qquad m,n = 0,\dots,7 . $$

Collecting all 64 into a vector gives the **steering vector**
$\mathbf{a}(\phi,\theta) \in \mathbb{C}^{64}$. It is the array's signature for that direction, and it is
the object that makes both beamforming and angle-based localization possible: a channel dominated by one
direction has $\mathbf{h} \propto \mathbf{a}(\phi,\theta)$, so estimating $(\phi,\theta)$ from
$\mathbf{h}$ is estimating where the energy went.

### 13.2 Many paths, and the frequency dependence

The real channel is a sum over paths, and the delay of each path enters as a phase that **depends on
frequency**:

$$ \boxed{\;\mathbf{h}(f) \;=\; \sum_{p=1}^{P} \alpha_p \; \mathbf{a}(\phi_p,\theta_p) \; e^{-\mathrm{j}2\pi f \tau_p}\;} $$

This one formula contains most of what the thesis exploits.

- **At a fixed frequency**, $\mathbf{h}(f)$ is a weighted sum of $P$ steering vectors. If $P$ is small,
  $\mathbf{h}$ lies close to a subspace of dimension $P \ll 64$ — the channel is *sparse in the angular
  domain*. This is why a 64-dimensional vector can be described with far fewer than 64 complex numbers.
- **Across frequency**, path $p$ contributes the complex exponential $e^{-\mathrm{j}2\pi f\tau_p}$, whose
  rate in $f$ is its delay $\tau_p$. A Fourier transform of $\mathbf{h}(f)$ over $f$ therefore separates
  the paths by delay. Doing both transforms at once — a 2-D DFT over the antenna and frequency axes —
  gives the **angular–delay representation**
  $$ \mathbf{H}_{\text{ad}} \;=\; \mathbf{F}_{\text{ant}}^{\mathsf{H}}\,\mathbf{H}\,\mathbf{F}_{\text{freq}}, $$
  in which a multipath channel appears as a handful of isolated points rather than a dense matrix. This is
  the representation the thesis encoder operates in, and the reason it is used rather than raw
  $\mathbf{H}$.
- **Why FDD reciprocity fails** is also visible here: $\phi_p$, $\theta_p$ and $\tau_p$ are geometric and
  identical on uplink and downlink, but $e^{-\mathrm{j}2\pi f\tau_p}$ is not — and it is that factor which
  the precoder needs.

**One caveat specific to our dataset, and it matters for the localization claim.** The stored channels are
generated with the ray tracer's delays *normalized*, so the first arriving path sits at $\tau = 0$ and the
energy concentrates in the leading taps. That is deliberate — it is what makes a 64-tap truncation capture
most of the energy — but it means **absolute time of flight is not present in the CSI**. Only the
*relative* delays between paths survive. So of the three geometric quantities above, our encoder sees
$(\phi_p, \theta_p)$ and the delay *differences*, never $\tau_p$ itself.

Two consequences follow. The learned localization cannot be doing ranging; it is necessarily reading the
multipath signature, which is why bandwidth behaves as delay-profile *coverage* rather than as ranging
*resolution*. And the classical baselines cannot share this representation — they read a separate
time-of-flight quantity kept alongside the CSI precisely because the CSI itself has had it removed.

Sampling at our 3276 subcarrier frequencies gives the matrix the whole pipeline handles:
$$ \mathbf{H} \;=\; \bigl[\,\mathbf{h}(f_1)\;\;\mathbf{h}(f_2)\;\;\cdots\;\;\mathbf{h}(f_{3276})\,\bigr] \;\in\; \mathbb{C}^{64 \times 3276} \quad\bigl(\mathbb{C}^{32\times 3276}\text{ after virtualization}\bigr). $$

### 13.3 What arrives

At the UE antenna, on the resource element at subcarrier $k$ and symbol $l$, the received value is
$$ y(k,l) \;=\; \mathbf{h}_{\text{eff}}(k)^{\mathsf{T}}\,\mathbf{x}(k,l) \;+\; n(k,l), \qquad n(k,l)\sim\mathcal{CN}(0,\sigma^2), $$

where $\mathbf{x}(k,l) \in \mathbb{C}^{32}$ holds what the 32 ports transmitted there and $n$ is thermal
noise — circularly symmetric complex Gaussian, with variance set by the receiver bandwidth, temperature
and noise figure. For one resource element of 30 kHz,
$$ \sigma^2_{\text{dBm}} \;=\; -174 + 10\log_{10}(30\,000) + \mathrm{NF} \;=\; -174 + 44.8 + 7 \;\approx\; -122\ \text{dBm} . $$

That is the level everything else is measured against.

---

## 14. Step 4: the UE estimates the channel

The UE has removed the cyclic prefix, run its 4096-point FFT, and now holds one complex number per
resource element. It knows from the configuration which of them carry CSI-RS.

### 14.1 The raw estimate

At a CSI-RS resource element the UE knows exactly what was transmitted, so it multiplies by the conjugate:

$$ \hat h_{\text{raw}} \;=\; y\,\overline{r(m)} \;=\; h\,\lvert r(m)\rvert^{2} \;+\; n\,\overline{r(m)} \;=\; h \;+\; \tilde n , \qquad \tilde n \sim \mathcal{CN}(0,\sigma^2). $$

Because $\lvert r(m)\rvert = 1$, no division occurs and the noise is neither amplified nor coloured —
$\tilde n$ has exactly the variance $n$ had. This is the **least-squares** channel estimate: unbiased, and
as noisy as the received sample.

### 14.2 Separating the ports

The value above is still the sum of 8 ports: what arrived at one resource element was
$\sum_{p} h_p\,w_f^{(p)}(k')\,w_t^{(p)}(l')\,r(m)$, where $h_p$ — the quantity actually being estimated —
is component $p$ of the effective channel $\mathbf{h}_{\text{eff}}$ of §12.2, the channel from port $p$ to
the UE's antenna. To extract it, correlate across the 8 resource elements of the CDM group with that
port's cover code:

$$ \hat h_p \;=\; \frac{1}{8}\sum_{k'}\sum_{l'} w_f^{(p)}(k')\,w_t^{(p)}(l')\;\hat h_{\text{raw}}(k',l') $$

The seven other ports cancel by the orthogonality relation of §12.3; the wanted one adds coherently, since
its own code squares to $+1$ everywhere. The noise, independent across the 8 resource elements, averages
down in power by that same factor:
$$ \operatorname{var}(\tilde n_p) \;=\; \frac{1}{8^2}\cdot 8\,\sigma^2 \;=\; \frac{\sigma^2}{8}, \qquad 10\log_{10} 8 \approx 9\ \text{dB}. $$

So the code that separates the ports also delivers 9 dB of processing gain, for free.

### 14.3 Filling in the gaps

The UE now has an estimate of all 32 ports, but only at the resource blocks where CSI-RS was transmitted,
and only in that slot. It needs the channel everywhere. Two facts make interpolation possible, and both
come from §13.2:

- **Across frequency**, the channel varies smoothly, with a coherence bandwidth of roughly
  $B_c \approx 1/\tau_{\max}$. A delay spread of $1\ \mu$s gives $B_c \approx 1$ MHz — several resource
  blocks — so estimates can be filtered across frequency.
- **Across time**, it varies with a coherence time of roughly $T_c \approx 1/f_D$, where the Doppler
  frequency is
  $$ f_D = \frac{v f_c}{c} . $$
  At walking pace ($v = 1.4$ m/s, $f_c = 3.5$ GHz) that is $f_D \approx 16$ Hz, so $T_c \approx 60$ ms.
  At 100 km/h it is $f_D \approx 324$ Hz and $T_c \approx 3$ ms — shorter than the 10 ms measurement
  period, which is exactly when the loop starts to fail.

The UE applies a two-dimensional filter (in practice an approximation of the minimum-mean-square-error
filter) that both interpolates and suppresses noise, weighting neighbouring estimates by how correlated
they are expected to be.

### 14.4 Measuring the interference

On the CSI-IM resource elements the gNB sent nothing, so the UE simply averages the received power:

$$ \sigma^2_{\text{total}} \;=\; \frac{1}{4}\sum_{(k,l)\,\in\,\text{CSI-IM}} \bigl\lvert y(k,l)\bigr\rvert^{2} $$

This is inter-cell interference plus thermal noise, and it is the denominator of every quality calculation
that follows.

**Output of this step:** an estimate $\hat{\mathbf{H}} \in \mathbb{C}^{32\times 3276}$ and a scalar
$\sigma^2_{\text{total}}$. In our simulation this is where the pipeline begins — we hand the network a
clean $\mathbf{H}$ and skip §12 to §14 entirely.

---

## 15. Step 5: what the UE computes from it

The UE now performs the compression that the thesis replaces. Under the standard it produces three
quantities.

### 15.1 The rank indicator

The rank is how many independent streams the channel can carry. With multiple receive antennas the UE
would form the Gram matrix $\hat{\mathbf{H}}^{\mathsf{H}}\hat{\mathbf{H}}$, examine its eigenvalues
$\lambda_1 \geq \lambda_2 \geq \dots$, and report how many are large enough to be worth using — the rank
being the number of $\lambda_i$ above a usefulness threshold set by the operating signal-to-noise ratio.

**In our system the UE has one antenna, so the rank is always 1.** The report still contains the field,
and it still costs bits, but it carries no information. All multiplexing gain in our system comes from
serving K users simultaneously, not from layers within one user.

**This was tested, not assumed.** A dual-polarized 2-port UE variant was generated and evaluated
(`exp/exp_csi_rank2.py`, `results/csi_rank2/csi_rank2_10k.json`), and the result was negative twice over:

- **The second eigenmode is weak.** On 10 000 dual-polarized Munich channels the median singular-value
  ratio is $\sigma_2/\sigma_1 = 0.12$, so the second mode's energy share is
  $\sigma_2^2/(\sigma_1^2+\sigma_2^2) \approx 1.5\%$. Munich
  macro-cell NLOS simply does not offer a 2-port UE a strong second spatial mode. Reflection
  depolarization is genuinely being modelled — Sionna propagates Jones vectors and applies a per-material
  Jones matrix at each interaction, and NLOS channels do show a stronger second mode than LOS ones
  (0.137 against 0.078), which is the expected signature. The weakness is physical, not a simulation
  artifact.
- **Forcing two layers makes things worse under load.** Analytically, per user in isolation, rank 2 pays
  only at high signal-to-noise ratio: −22% at 10 dB, −2% at 20 dB, +22% at 30 dB. But at multi-user load
  the isolated gain disappears entirely. With K = 8 users at 30 dB — the single regime where rank 2 was
  favourable — going from one layer to two changed the sum rate by −34.6% with perfect CSI, −41.8% with
  the learned encoder and −39.8% with enhanced Type II. Eight users × two weak layers is sixteen streams,
  and the interference they create costs more than the second mode returns.

A third finding came out of the same run and is worth carrying: at rank 2 the learned encoder was
**level with** enhanced Type II on sum rate (6.23 against 6.37 b/s/Hz per group) while spending over four
times the bits. The frequently repeated claim that AI-based CSI gains materialize at rank > 1 did not
reproduce here.

The honest statement for the thesis is therefore not "we assumed rank 1" but **"Munich macro with a
2-port UE is effectively rank 1, and we verified that forcing rank 2 is counterproductive at multi-user
load."** The infrastructure built for it — dual-polarized generation, per-layer precoding targets,
per-layer SGCS — transfers unchanged to a richer-scattering scene if a positive rank > 1 result is ever
chased.

### 15.2 The precoder matrix indicator

This is the heart of the standard's approach, and understanding its structure is what makes the thesis's
alternative meaningful.

The UE does **not** describe the channel. It chooses, from a fixed list agreed in advance, the transmit
weight vector that would best serve it — and reports the *index* of that choice.

The list is built from steering vectors. Define a discrete grid of directions, finer than the array's
natural resolution by oversampling factors $O_1 = O_2 = 4$:
$$ \mathbf{v}_{l,m} \;=\; \begin{bmatrix} 1 \\ e^{\mathrm{j}2\pi l/(O_1N_1)} \\ \vdots \\ e^{\mathrm{j}2\pi (N_1-1)l/(O_1N_1)} \end{bmatrix} \otimes \begin{bmatrix} 1 \\ e^{\mathrm{j}2\pi m/(O_2N_2)} \\ \vdots \\ e^{\mathrm{j}2\pi (N_2-1)m/(O_2N_2)} \end{bmatrix} $$

with $N_1 \times N_2$ the port layout — $N_1$ counts horizontal positions and $N_2$ vertical ones, each
cross-polarized, so for 32 ports $N_1 = 8$, $N_2 = 2$ and $2N_1N_2 = 32$. Each $\mathbf{v}_{l,m}$ is a beam
pointing in one grid direction; the Kronecker product $\otimes$ is what makes a planar beam out of two
linear ones. The UE picks the beam maximising received power, plus a phase from a set of four aligning the
two polarizations:
$$ \mathbf{w} \;=\; \frac{1}{\sqrt{2N_1N_2}}\begin{bmatrix} \mathbf{v}_{l,m} \\ \varphi_n\,\mathbf{v}_{l,m}\end{bmatrix}, \qquad \varphi_n = e^{\mathrm{j}\pi n/2} \in \{1,\;\mathrm{j},\;-1,\;-\mathrm{j}\} . $$

Count the bits this costs. The report is an index, so its cost is the base-2 logarithm of the number of
choices:
$$ \underbrace{\log_2(O_1N_1)}_{5} \;+\; \underbrace{\log_2(O_2N_2)}_{3} \;+\; \underbrace{\log_2 4}_{2} \;=\; 10\ \text{bits per subband}. $$

Add 1–2 bits of rank and 4 bits of channel quality and **a complete Type-I report is roughly 16 bits.**
That number is the benchmark the thesis must be read against.

**The two-timescale structure behind this.** The standard writes every Type-I precoder as a product
$\mathbf{W} = \mathbf{W}_1\mathbf{W}_2$, and the split is not cosmetic. $\mathbf{W}_1$ carries the
long-term, frequency-independent part — the beam — and is reported **wideband**, once for the whole band.
$\mathbf{W}_2$ carries the short-term, frequency-selective part and may be reported **per subband**. It has
the block form
$$ \mathbf{W}_1 = \begin{bmatrix} \mathbf{B} & \mathbf{0} \\ \mathbf{0} & \mathbf{B} \end{bmatrix}, $$
the two blocks being the two polarizations, which see the same beam directions because direction is
geometry and geometry does not depend on polarization. The formula above is the case where $\mathbf{B}$ is
a single column: then $\mathbf{W}_2$ has nothing left to do but supply the co-phasing $\varphi_n$.

This is why the configuration in §11.3 asks for `widebandCQI` but `subbandPMI` — the beam is stable across
the band, the phase between polarizations is not.

The 10 bits are robust to how the codebook is configured. A second mode exists (`codebookMode = 2`) which
halves the ranges of both beam indices and widens the co-phase field from 4 values to 16 — trading angular
resolution for phase resolution — and it comes to $4 + 2 + 4$ bits. The same 10, partitioned differently.
For 32 ports the layout $(N_1, N_2)$ may also be $(4,4)$ or $(16,1)$ rather than the $(8,2)$ used here,
with $(O_1, O_2)$ of $(4,4)$ or $(4,1)$ respectively; the bit total is unchanged.

**What the codebook cannot express.** The beam grid assumes the channel is one plane wave from one
direction. When it is — line of sight, few reflections — a 16-bit report is very nearly as good as perfect
knowledge, which is why Type I survives in real networks. When the channel is a mixture of several
comparable paths, no single grid beam matches it, and the report is a coarse approximation regardless of
how many bits are spent on the index.

**Type II** answers this by keeping the same $\mathbf{W}_1\mathbf{W}_2$ skeleton but letting $\mathbf{B}$
hold $L$ beams instead of one, with $\mathbf{W}_2$ reporting an amplitude and a phase for each beam and
each polarization. That is a far better model of a multipath channel, and it costs hundreds of bits rather
than sixteen.

**Enhanced Type II** (Release 16) then wins some of those bits back, by the same insight the thesis
depends on: neighbouring subbands are correlated, so reporting each one separately is wasteful. It applies
a DFT basis across frequency, $\mathbf{W}_{f,k}^{\mathsf{H}}$, mapping $N$ frequency units down to
$M = \lceil p N / R\rceil$ **delay** components, and then reports only a fraction $\beta$ of the resulting
coefficients as non-zero. Eight configurations exist, with $L \in \{2,4,6\}$, $p \in \{1/8, 1/4, 1/2\}$ and
$\beta \in \{1/4, 1/2, 3/4\}$.

That paragraph is worth rereading with the thesis in mind. Enhanced Type II is *already* a
sparse-in-the-delay-domain compression of the very representation of §13.2 — a hand-designed one, with a
DFT basis and a fixed sparsity pattern. The learned encoder is not introducing the idea of delay-domain
compression; it is replacing a fixed basis and threshold with a trained one. This is exactly why the
matched-overhead comparison against enhanced Type II, rather than against Type I, is the honest test.

**Our array does not fit this structure**, and it is worth being explicit. The codebooks assume two
polarizations; our simulated array is 8 × 8 single-polarization vertical. A spec-faithful variant of our
system would use a 4 × 8 dual-polarized array, giving the same 64 elements and matching the codebook
geometry. Where the thesis compares against a Type-I or eType-II baseline, this is the deviation to
declare.

### 15.3 The channel quality indicator

Having chosen $\mathbf{w}$, the UE computes the signal-to-interference-plus-noise ratio it *would* obtain:
$$ \mathrm{SINR} \;=\; \frac{P\,\bigl\lvert \hat{\mathbf{h}}^{\mathsf{H}}\mathbf{w}\bigr\rvert^{2}}{\sigma^2_{\text{total}}} $$

and then answers a specific question: **given this SINR, what is the highest modulation and coding rate
whose block error probability would stay below 10%?** Formally it reports
$$ \mathrm{CQI} \;=\; \max\ \bigl\{\, i \;:\; \mathrm{BLER}_i(\mathrm{SINR}) \leq 0.1 \,\bigr\}, $$

with $i$ running over the 16 entries of a table mapping CQI index to modulation order and code rate — of
which index 0 means "out of range", leaving 15 usable grades. Which table is used is itself configured, by
`cqi-Table`: the tables reach 64QAM, 256QAM or 1024QAM, and the one URLLC table replaces the 10% target
with $10^{-5}$. The index — 4 bits — is what gets reported.

The evaluation is not of "now". It is of the **CSI reference resource** (§16.4), a specific earlier slot
that both sides compute by rule, and the hypothetical transport block is one that could have been sent
there.

Two things about that 10% deserve emphasis, because they explain design decisions elsewhere:

- It is a **deliberate** error rate, not a failure. Transmitting so conservatively that nothing ever fails
  would waste most of the capacity. The system is designed to fail one transport block in ten and repair
  it with the HARQ retransmission of section 1.
- The gNB does not trust it. It maintains an **outer loop**: an offset added to every reported CQI,
  increased when acknowledgements arrive more often than expected and decreased when they arrive less
  often, driving the measured error rate towards 10% regardless of any bias in the UE's reporting.

---

## 16. Step 6: the report travels back

The three quantities are now bits, and they must cross the uplink.

### 16.1 Assembling the payload

Uplink control information is split into two parts, for a reason worth understanding: **the size of the
report depends on its own contents.** The number of subband precoder indices depends on the rank, and the
gNB cannot decode a field whose length it does not know.

```
Part 1   fixed size        rank indicator, wideband CQI
Part 2   size implied      subband PMI, subband CQI differentials
         by Part 1
```

The gNB decodes Part 1 first, computes from it how long Part 2 must be, and then decodes Part 2.

The split does more than solve that chicken-and-egg problem: it also **ranks the contents by importance**.
Part 1, together with the HARQ acknowledgement and any scheduling request, is mapped to the resource
elements nearest the DM-RS, where the channel estimate is best and the error rate therefore lowest; the
less critical bits take what is left. The same ordering decides what gets sacrificed under pressure — if
the payload will not fit, the CSI report is dropped to protect the acknowledgement, which cannot be
reconstructed and whose loss would cost a whole transport block.

### 16.2 Coding

For our roughly 30-bit payload the chain is:

1. **CRC attachment**, for larger payloads only — so the gNB can tell whether it decoded correctly. A CSI
   report accepted with undetected errors would corrupt the precoder for everyone in the group, which is
   worse than no report at all. Very small payloads carry no CRC.
2. **Channel coding**, chosen by payload size: **Reed–Muller for 11 bits or fewer, Polar above that**.
   (The one- and two-bit cases never reach this stage at all — the short PUCCH formats carry them by
   sequence selection or by modulating a reference sequence directly, with no code.)
3. **Rate matching** — puncture or repeat the coded bits to exactly fill the resource elements allotted.
4. **Scrambling**, from the UE's C-RNTI together with the cell identity. The purpose is randomization:
   two cells, or two UEs on the same time–frequency resource, then interfere with each other as noise
   rather than systematically.

### 16.3 Transmission

The report goes on PUCCH format 3, which carries payloads up to about 1700 bits over 4 to 14 OFDM symbols
and a configurable number of resource blocks. Two features distinguish it from the downlink:

- **DFT-spread OFDM.** The modulated symbols are transformed by a small DFT before being placed on
  subcarriers. This reduces the peak-to-average power ratio of section 9, letting the phone's amplifier
  operate closer to saturation — which matters for battery life and for range at the cell edge.
- **A different carrier.** In FDD the uplink is at a different frequency entirely. This is the same fact
  that created the problem in §10, seen from the other end.

### 16.4 The timing rules

Two constraints in the standard prevent the report from describing a moment the UE could not have measured
or the gNB cannot still use.

- **The CSI reference resource.** The report describes the channel as of a specific earlier slot, defined
  by rule, not the slot in which it is sent. Both sides compute the same slot, so the gNB knows exactly
  what instant is being described. For periodic reporting with one CSI-RS resource, that slot is
  $n_{\text{CSI,ref}}$ slots before the report, where $n_{\text{CSI,ref}}$ is the smallest valid downlink
  slot at least $4\cdot 2^{\mu}$ back — **at $\mu = 1$ that is 8 slots, so 4 ms.** The reported channel is
  guaranteed stale by at least that much before the gNB even receives it.
- **The processing time $Z$.** For *aperiodic* reports triggered by a DCI, the standard fixes a minimum
  number of OFDM symbols between the trigger and the first symbol of the report. $Z$ grows with the report's
  complexity — it scales with $\lceil P/32 \rceil$ in the port count, and differs by codebook type — so an
  expensive report buys itself more time. The UE also has a limited number of *CSI processing units*; if
  the network asks for more simultaneous reports than it can compute, the standard says which it may drop.

**The end-to-end delay of the loop** — reference resource, computation, transmission, decoding,
application — is therefore several milliseconds, with the 4 ms above as a floor rather than an estimate.
At 3 km/h the channel is essentially unchanged over that interval. At 100 km/h it is not: the coherence
time of §14.3 is about 3 ms, so the precoder is computed from a channel that no longer exists. This is
channel ageing, and it is the main obstacle to extending our work to mobility.

---

## 17. Step 7: the gNB uses it

The report is decoded, the CRC checks, and the gNB now holds a rank, a precoder index and a quality index
for each of its users. It reconstructs each user's chosen precoder from the index — the same codebook,
the same formulas — obtaining an estimate $\hat{\mathbf{h}}_k$ per user per subband.

### 17.1 Building the multi-user precoder

For each subband, stack the K users' channels and compute a **regularized zero-forcing** precoder:

$$ \hat{\mathbf{H}} \;=\; \bigl[\,\hat{\mathbf{h}}_1\;\;\hat{\mathbf{h}}_2\;\;\cdots\;\;\hat{\mathbf{h}}_K\,\bigr] \;\in\; \mathbb{C}^{64\times K} $$

$$ \mathbf{W} \;=\; \hat{\mathbf{H}}\Bigl(\hat{\mathbf{H}}^{\mathsf{H}}\hat{\mathbf{H}} \;+\; \frac{K\sigma^{2}}{P}\,\mathbf{I}_K\Bigr)^{-1} \;\in\; \mathbb{C}^{64\times K}, \qquad \mathbf{w}_k \leftarrow \frac{\mathbf{w}_k}{\lVert \mathbf{w}_k\rVert}. $$

The three terms are worth reading separately:

- $\hat{\mathbf{H}}^{\mathsf{H}}\hat{\mathbf{H}}$ is the $K\times K$ matrix of inner products between
  users' channels: entry $(i,j)$ is $\hat{\mathbf{h}}_i^{\mathsf{H}}\hat{\mathbf{h}}_j$, how much users
  $i$ and $j$ overlap spatially.
- Inverting it *undoes* that overlap — steering each user's signal into the null space of the others. With
  perfect knowledge this drives inter-user interference to zero, which is where "zero forcing" comes from.
- The added $(K\sigma^2/P)\,\mathbf{I}_K$ is the **regularization**. Pure inversion becomes unstable when two users have
  nearly parallel channels: the inverse produces enormous weights, all the power goes into cancelling
  interference and almost none into delivering signal. The regularizing term trades a little residual
  interference for a large gain in stability, and the specific value shown is the one that maximizes
  signal-to-interference-plus-noise ratio.

### 17.2 What each user then receives

$$ \mathrm{SINR}_k \;=\; \frac{p_k\,\bigl\lvert \mathbf{h}_k^{\mathsf{H}}\mathbf{w}_k \bigr\rvert^{2}}{\displaystyle\sum_{j\neq k} p_j\,\bigl\lvert \mathbf{h}_k^{\mathsf{H}}\mathbf{w}_j \bigr\rvert^{2} \;+\; \sigma^{2}} $$

The numerator is the wanted signal. The sum in the denominator is **multi-user interference**, and it is
non-zero for exactly one reason: $\mathbf{W}$ was built from $\hat{\mathbf{H}}$, the reported channel,
while the physics applies $\mathbf{h}_k$, the true one. Had the report been perfect,
$\mathbf{h}_k^{\mathsf{H}}\mathbf{w}_j = 0$ for every $j \neq k$ by construction. **Every bit of error in
the CSI report reappears here as interference to other users.**

The system's throughput is
$$ R_{\text{sum}} \;=\; \sum_{k=1}^{K} \log_2\bigl(1 + \mathrm{SINR}_k\bigr) \qquad [\text{bit/s/Hz}] $$

and this is the number the thesis ultimately moves. Note what it implies: reconstruction accuracy is not
the goal, sum rate is. A reconstruction that is worse in mean-square error but better aligned in the
directions that matter for the inner products above can deliver a higher sum rate — which is why the
thesis reports both, and why NMSE alone is an unreliable proxy.

### 17.3 The rest of the slot

The scheduler chooses which users to serve together (users with nearly parallel channels should not be
paired), sets each one's modulation and coding from the reported CQI plus the outer-loop offset, and
transmits. **DM-RS is sent through $\mathbf{W}$**, so each user sees the effective channel
$\mathbf{h}_k^{\mathsf{H}}\mathbf{w}_k$ directly and can equalize its data without ever knowing
$\mathbf{W}$ — which is why the precoder never has to be signalled.

Then the acknowledgement comes back, the outer loop updates, and 10 ms later the next CSI-RS goes out.

---

## 18. Where the thesis cuts into the loop

Now the loop can be stated as a diagram, with the thesis's contribution marked:

```
gNB                                                     UE
───────────────────────────────────────────────────────────────────────
§12  generate CSI-RS, 32 ports  ──────────────▶  §14  estimate Ĥ
     (unchanged)                                       (unchanged)
                                                          │
                                                 ┌────────┴────────┐
                                                 │  §15 codebook   │  ← REPLACED
                                                 │  search, ~16 b  │
                                                 │       or        │
                                                 │  learned        │
                                                 │  encoder, 512 b │
                                                 └────────┬────────┘
                                                          │
§17  reconstruct, RZF, schedule ◀──────────────  §16  report on PUCCH
     (unchanged except for                             (unchanged
      the decoder in front)                             mechanism)
```

**What the thesis changes:** steps 15 and 16's *contents*. The UE runs a learned encoder
$f_\theta$ over $\hat{\mathbf{H}}$ in the angular–delay representation of §13.2 and emits
$\mathbf{z} = f_\theta(\hat{\mathbf{H}}) \in \{0,1\}^{512}$. The gNB runs a learned decoder $g_\psi$ and
obtains $\hat{\mathbf{H}}_{\text{recon}} = g_\psi(\mathbf{z})$ directly, without a codebook.

**What the thesis leaves untouched:** the reference signals, the estimation, the report mechanism, the
precoder, the scheduler, the acknowledgement loop. This matters for the thesis's argument — the proposal
is a drop-in replacement for one block, not a new air interface.

**The comparison that decides whether it was worth it.** Our 512 bits against Type-I's 16 is not a fair
fight, so the honest comparison holds the *overhead* equal and asks which representation delivers more sum
rate for the same number of uplink bits. That is the matched-overhead comparison the thesis runs against
enhanced Type II, and it is the one an examiner will look for.

**And the second output.** The same 512 bits, at the gNB, also feed a localization head producing the
user's position. That is the ISAC contribution: the report was going to be sent anyway, so the position
estimate costs no additional uplink bits at all. Everything in §13 explains why it is possible — the
channel's dependence on $(\phi_p, \theta_p, \tau_p)$ is geometric, and geometry is position.

### What our simulation does not model

Collected in one place, from the sections above:

| | the standard | our simulation |
|---|---|---|
| ports | 32, virtualized from 64 | all 64 exposed directly (§12.2) |
| estimation | least squares on scattered pilots, then filtered | perfect `H`, no pilot pattern, no noise (§14) |
| polarization | dual, and the codebooks assume it | single, vertical for the main results; a dual-polarized 2-port variant exists and was evaluated (§15.1, §15.2) |
| report path | CRC, polar coding, PUCCH, possible loss | 512 bits assumed to arrive intact (§16) |
| timing | several ms of loop delay | instantaneous (§16.4) |
| RF | I/Q imbalance, phase noise, amplifier nonlinearity | none (§9) |
| absolute delay | present, and the basis of ToA/TDOA positioning | removed — delays normalized to the first path, so only relative delays reach the encoder (§13.2) |

None of these invalidate the compression result, and each is a defensible scope decision. Stating them
explicitly is what makes the result credible rather than fragile.

### Provenance of the claims in Part II

Written so that citation work can be targeted rather than repeated. Anything not listed as verified is
recalled and should be checked before it appears in a chapter.

**Checked against TS 38.214 v19.2.0** (in `literature/`):

| section | what was confirmed |
|---|---|
| §11.1 | `NZP-CSI-RS-Resource` field names; `scramblingID` is 10 bits, hence 0–1023; `powerControlOffsetSS` is the CSI-RS-to-SSB energy ratio; `startingRB`/`nrofRBs` must be multiples of 4 |
| §11.2 | `CSI-IM-Resource`, `csi-IM-ResourceElementPattern`, and that both patterns occupy 4 resource elements — pattern0 as 2×2, pattern1 as 4×1 |
| §15.2 | $P_{\text{CSI-RS}} = 2N_1N_2$; the $(N_1,N_2)$ and $(O_1,O_2)$ options for 32 ports; $\mathbf{v}_{l,m}$ and its Kronecker ordering; $\varphi_n = e^{\mathrm{j}\pi n/2}$; the $1/\sqrt{P_{\text{CSI-RS}}}$ normalization; and the index ranges giving **10 bits** |
| §15.3 | the 16-entry CQI table, the "highest index whose BLER stays under 0.1" rule, the URLLC table's $10^{-5}$, and that CQI is evaluated on the CSI reference resource |
| §16.4 | the CSI reference resource and its $4\cdot 2^{\mu}$ rule (**4 ms at $\mu=1$**); $Z$, $Z'$ and the CSI processing units |

**Checked against Dahlman, Parkvall & Sköld, *5G NR* (2nd ed.), ch. 7–8** — a secondary source, but a
citable one:

| section | what was confirmed |
|---|---|
| §12.2 | the spatial filter is real and unstandardized; the UE sees only the ports, never the filter or the elements; different resources may use different filters; and the UE may assume the same filter is applied to precoded data as to the CSI-RS |
| §12.3 | 32 ports = **CDM-8 × 4-way frequency multiplexing**; port numbers run first across CDM, then frequency, then time, so one CDM group holds a consecutive run of ports; density $\rho \in \{0.5, 1, 3\}$ with $\rho = 3$ reserved for the single-port tracking signal; periodicity from every 4th to every 640th slot |
| §11.2 | the two CSI-IM patterns, 4 resource elements each |
| §15.2 | $\mathbf{W} = \mathbf{W}_1\mathbf{W}_2$ with $\mathbf{W}_1$ wideband and block-diagonal over the two polarizations; $N_1$ horizontal and $N_2$ vertical; the single-beam case reducing $\mathbf{W}_2$ to co-phasing; Type II as $L$ beams with per-beam amplitude and phase; and enhanced Type II's DFT frequency compression with its $L$, $p$, $\beta$ configurations |
| §16.1–16.3 | Reed–Muller at 11 bits or fewer and Polar above; CRC only for larger payloads; scrambling from C-RNTI and cell identity, for randomization; PUCCH format 3 spanning 4–14 symbols over multiple resource blocks as the largest-payload format, with DFT-precoding for amplifier efficiency; and Part 1 mapped nearest the DM-RS, with CSI dropped ahead of the acknowledgement under pressure |
| Part I §1, §5 | cyclic prefix of 2.3 µs at 30 kHz and the longer prefix on the first symbol; 10 ms frames, 1 ms subframes, 14-symbol slots, SFN wrapping at 1024; and that NR — unlike LTE — does use its DC subcarrier |

That pass **corrected a real error**: density $\rho = 0.5$ is *not* available at 4, 8 or 12 ports, where
this document had previously listed those as the supported cases. It also loosened an
over-claim — the four CDM groups need not occupy adjacent or evenly spaced subcarriers, so Figure 12-1's
layout is one instance rather than the pattern.

**Checked against TS 38.211 v18.6.0 §7.4.1.5** — the section that carried most of the risk, now clear:

| claim | outcome |
|---|---|
| $r(m)$ and $c_{\text{init}}$ | exact, including $N_{\text{symb}}^{\text{slot}} = 14$ and re-initialization at every symbol |
| $a_{k,l} = \beta\,w_f(k')\,w_t(l')\,r(m')$ | exact, and $\beta$ is indeed set by `powerControlOffsetSS` |
| port $s$ uses $w_f$ row $s \bmod 2$, $w_t$ row $\lfloor s/2 \rfloor$ | **exact**, matching Table 7.4.1.5.3-5 row for row |
| 32 ports as 4 CDM groups of 8, all in the same 4 symbols | confirmed — this is row 18, one of three 32-port rows |
| ports 3000–3007 in the first group | confirmed by $p = 3000 + s + jL$ with groups counted upward in frequency |
| $\rho = 0.5$ unavailable at 4, 8, 12 ports | confirmed by the density column |

It also **corrected the figure twice**: the CDM groups must begin on **even** subcarriers, since
$\bar{k} = 2f(i)$, and the sequence index $m' = 2n + k'$ is independent of $\bar{k}$, so all four groups
reuse the same two sequence values per resource block per symbol.

**Checked against TS 38.331 v17.1.0 §6.3.2** — the ASN.1 behind §11:

| claim | outcome |
|---|---|
| `cdm-Type` values, `nrofPorts` values, `firstOFDMSymbolInTimeDomain` range | exact |
| `density` semantics | exact, and its own field description states $\rho = 0.5$ is allowed at 1, 2, 16, 24 and 32 ports and **not** at 4, 8 or 12 — the third independent confirmation |
| `freqBand` holding `startingRB` and `nrofRBs` | exact |
| `reportQuantity = cri-RI-PMI-CQI`, `cqi-FormatIndicator`, `pmi-FormatIndicator`, `csi-ReportingBand`, `timeRestrictionForChannelMeasurements`, `cqi-Table` | all exact |
| `frequencyDomainAllocation` as a 6-bit bitmap for this row | exact, matching the $[b_5\cdots b_0]$ of §12.3 |

It **corrected the nesting twice**: `nrofPorts` lives inside `resourceMapping`, not beside it, and
`pucch-CSI-ResourceList` lives inside `reportConfigType > periodic`. It also supplied something the
listing had been missing — `resourcesForChannelMeasurement` and `csi-IM-ResourcesForInterference`, the
pointers by which a report configuration refers to its measurement resources rather than containing them.

**Still outstanding, and both outside the CSI loop.** §16.3's "about 1700 bits" for PUCCH format 3
(TS 38.213) and Part I §5's 273 resource blocks and 845 kHz guard band (TS 38.104).

**Derived here, not quoted.** The CDM energy and cross-port-phase arguments (§12.3) and the grating-lobe
ratio (§12.2) are analysis, not specification. They need an antenna-theory or massive-MIMO citation, or to
be presented as the thesis's own reasoning.

### Would any of this transfer to a TDD system?

An examiner who accepts the FDD assumption of the preamble will ask the follow-up: 3.5 GHz systems are
deployed and they are TDD, so does the work say anything about them? The answer splits cleanly in two.

**The localization physics is duplex-agnostic.** Nothing in
$\mathbf{h}(f) = \sum_p \alpha_p\,\mathbf{a}(\phi_p,\theta_p)\,e^{-\mathrm{j}2\pi f\tau_p}$
refers to duplexing. Position is encoded in angles and delays, and those are the same geometry whichever
direction the measurement travelled. A 3.5 GHz TDD system observes the same object we do.

**FDD offers no localization advantage over TDD — if anything the reverse.** In TDD the gNB obtains the
channel by reciprocity from uplink sounding: full, uncompressed, with no feedback delay and no 512-bit
bottleneck. On information grounds that is strictly more than our gNB receives. The two minor advantages
on the FDD side — that uplink and downlink occupy separate bands, so combining them widens the effective
frequency aperture, and that downlink-based positioning distributes the measurement work across UEs — are
practical rather than fundamental.

**But the extra information would not have helped us**, and this is the part that makes the extrapolation
defensible. The identifiability diagnostic (`results/identifiability/*.json`) measured exactly this, on
the geographic split, as p50 error:

```
oracle spatial-1NN (grid floor)      8.1 m
raw channel-1NN                     24.9 m      ← the full, uncompressed channel
learned code-1NN                    16.3 m      ← the 512-bit codeword
trained net                         19.9 m
```

The raw channel generalizes **worse** than the compressed codeword, by nearly 9 m. Handing the model the
complete channel is not an advantage; the compression acts as a constraint that discards what does not
transfer across geography. Combined with the ambiguity measurement — fewer than 2.5% of NLOS UEs have any
spatially distant channel confuser at correlation $\rho \geq 0.9$ — the error is a
representation-generalization gap
rather than an information limit. A TDD system removes an information limit we do not have.

So the accuracy figures, the NLOS-versus-LOS behaviour, the multi-gNB scaling and the finding that further
gains need new information rather than a cleverer single-snapshot representation should all carry over to
a TDD deployment at the same carrier and bandwidth.

**What does not carry over is the framing.** The ISAC claim here is that position comes free because the
feedback codeword was going to be sent anyway. In TDD there is no codeword — the gNB already holds the
channel — so the claim becomes trivially true and much less interesting, and the multi-task-sharing story
loses its subject. The joint compression-and-sensing contribution is inherently an FDD one.

That is a statement of scope, not a weakness, and it is worth separating carefully from the carrier
question. The contribution needs *FDD*; it does not need *3.5 GHz*. A 2 GHz FDD deployment is real, and
the pipeline would apply to it directly — which is precisely why the bandwidth sweep of the preamble is
the experiment worth running.
