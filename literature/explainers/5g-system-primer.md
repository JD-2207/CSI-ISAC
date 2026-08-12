# How a 5G system actually works, top to bottom

> **Why this file exists.** The thesis works with one slice of a 5G downlink: a channel matrix, a
> precoder, an OFDM waveform. That slice is real but tiny. This document is the surrounding system —
> what the network is made of, what the layers of software do to a packet, and what messages the
> phone and the network actually exchange from the moment the phone is switched on until data is
> flowing. It is **out of scope for the thesis** and deliberately kept out of
> `thesis_code_walkthrough_QA.md`; it is here for background.
>
> **How it is written.** Every technical term is explained the first time it appears, in ordinary
> words, and again in the glossary at the end. Nothing is assumed except undergraduate
> communications. Where a term has a common misreading, the misreading is named.
>
> **Reading order.** Part I is the map (who talks to whom). Part II is the radio resource. Part III
> is the software stack. Part IV is the story — the message exchange, in order, from power-on to data.
> Part V follows one packet of user data all the way down to the antenna, which is where this
> document meets the thesis. Part VI says exactly where the thesis plugs in.
>
> **Diagrams.** The figures are written in Mermaid inside fenced code blocks. GitHub renders them
> automatically in the web view; most Markdown previewers (VS Code with the Mermaid extension,
> Obsidian, Typora) do too. If a viewer shows the source text instead of a picture, that viewer lacks
> Mermaid support — the content is still readable as text.
>
> **Release baseline.** Written against **Release 19**, the most recent completed 5G-Advanced release,
> with Release 20 the first of the 6G study cycle. The architecture, the protocol stacks and the call
> flows below have been stable since Release 15 and are unchanged in Release 19; what later releases
> added are *extra* procedures and options rather than replacements. Where a feature is newer than
> Release 15 it is tagged in the diagrams — **[R16]**, **[R17]**, **[R18]**, **[R19]** — and §IV.K
> collects what 5G-Advanced added that matters to this thesis. Treat release tags as orientation, not
> as citations: exact clause numbers belong in the spec-grounded companions
> (`38843-positioning-deepdive.md`, `38843-j00-walkthrough.md`).

---

## Part I — The map: what a mobile network is made of

### I.1 Three boxes and a wire

At the coarsest level a mobile network has three parts and one destination:

```
   [ UE ] ~~~ radio ~~~ [ RAN: gNB ] ------ [ 5G Core ] ------ [ Data Network ]
    phone                base station        the "brain"        the internet
```

- **UE** — *User Equipment*. The phone, or any device with a subscription: a car, a sensor, a laptop
  dongle. The spec never says "phone" because the device may be anything.
- **RAN** — *Radio Access Network*. Everything to do with the radio: the base stations. In 5G a base
  station is called a **gNB** (*next-generation NodeB* — "NodeB" was the 3G name, "eNB" the 4G name,
  so "gNB" simply continues the series). The gNB owns the antennas, the **OFDM** waveform
  (*Orthogonal Frequency Division Multiplexing* — the scheme that splits the band into thousands of
  narrow tones, the subject of §A.3 of the walkthrough), and the scheduling. Our thesis lives entirely inside the gNB and the radio between it and the UE.
- **5G Core** (5GC) — the part that knows *who you are* and *what you are allowed to do*: subscriber
  identity, authentication, billing, which internet connection you get, what quality of service you
  paid for, where you are when you are not actively transmitting. It is a set of programs in a data
  centre, not a radio device.
- **DN** — *Data Network*, usually the public internet, sometimes a company's private network.

Two words that will keep recurring:

- **Uplink (UL)** = UE → network. **Downlink (DL)** = network → UE. This thesis is downlink.
- An **interface** is a defined boundary between two boxes, with a fixed set of messages. 3GPP names
  them with letters: **Uu** is the radio interface between UE and gNB; **N2** connects the gNB to the
  core's control part; **N3** carries user traffic from the gNB to the core; **Xn** connects two gNBs
  directly to each other. You do not have to memorize the letters, but they appear in every diagram
  you will ever see, so it helps to know they are just names for "this cable, carrying this protocol".

### I.2 The single most important split: user plane vs control plane

Everything in the system is one of two kinds of traffic.

- **User plane (UP)** — the actual data you care about: the video, the web page, the game packets.
  Its job is throughput and delay. No user-plane message ever "asks" for anything; it just carries
  payload.
- **Control plane (CP)** — the signalling that makes the user plane possible: "I am here", "please
  give me a connection", "authenticate me", "you are now allowed 100 Mbit/s", "hand me over to the
  next cell". It is small in volume and huge in importance.

*Plane* here means "a set of functions with a common purpose", not anything geometric. When someone
says "the control plane is slow but the user plane is fast", they mean the signalling takes
milliseconds of back-and-forth while payload flows continuously once set up.

A third term you will meet: **NAS** and **AS**.

- **AS** — *Access Stratum*: everything that concerns the radio link between UE and gNB. *Stratum*
  just means "layer of the system".
- **NAS** — *Non-Access Stratum*: the conversation between the UE and the **core**, which the gNB
  merely forwards without understanding. Registration, authentication and session setup are NAS.
  Picture it as a sealed envelope: the gNB carries it but cannot open it.

### I.3 Inside the core: the network functions

The 5G core is built as a set of independent programs called **NFs** (*Network Functions*), each with
one job. The ones worth knowing:

| Name | Full name | What it does, in one line |
|---|---|---|
| **AMF** | Access and Mobility Management Function | The UE's contact point in the core. Handles registration, authentication signalling, and knowing roughly where the UE is. All NAS control messages terminate here. |
| **SMF** | Session Management Function | Sets up and tears down data sessions: assigns your IP address, decides which user-plane gateway serves you. |
| **UPF** | User Plane Function | The actual gateway that packets flow through on the way to the internet. The only core NF that touches user data. |
| **AUSF** | Authentication Server Function | Runs the cryptographic challenge that proves the SIM is genuine. |
| **UDM** | Unified Data Management | The subscriber database: what this SIM is allowed to do. |
| **PCF** | Policy Control Function | The rules: data caps, quality-of-service levels, charging. |
| **NSSF** | Network Slice Selection Function | Chooses which *slice* serves you (see below). |
| **LMF** | Location Management Function | Computes the UE's position from radio measurements. **This is the box the thesis's localization head would replace or feed.** |

**Network slice** — a *slice* is a complete logical network built on the same physical hardware but
tuned differently: one slice for ordinary phones, one for low-latency factory robots, one for
millions of cheap sensors. The UE says which slice it wants at registration.

**SIM / USIM** — the smartcard (or its software equivalent, eSIM) holding a permanent secret key
shared with the operator. Every security operation in Part IV.D rests on that key. **SUPI** is the
permanent subscriber identity stored there; **SUCI** is its encrypted form sent over the air so that
the identity cannot be captured by an eavesdropper.

### I.4 Inside the gNB: CU, DU and RU

A modern base station is not one box. It is split into three, which matters because the split
determines what runs where:

- **RU** — *Radio Unit*. At the top of the mast: antennas, amplifiers, the digital-to-analogue
  converters, the up-conversion to the carrier frequency. Roughly the last blocks of the thesis's
  Figure 1.
- **DU** — *Distributed Unit*. Near the mast: the parts that must react within microseconds —
  scheduling, the physical-layer coding, HARQ retransmissions (Part IV.F).
- **CU** — *Central Unit*. In a data centre, possibly serving many sites: the slower, per-connection
  logic — security, sequence numbering, handover decisions.

The cable between DU and RU is called **fronthaul** and carries frequency-domain samples using a
protocol called **eCPRI**. This is a genuinely important detail for a CSI thesis: at the standard
split point (called *option 7.2x*), what travels on that cable is essentially the per-subcarrier,
per-antenna values `x_i(f)` from the thesis chain — which is why precoding and IDFT are usually
placed on opposite sides of it, and why the *size* of CSI-related data on that link is an engineering
concern.

**Figure 1 — the whole system, with the interface names.** Solid lines carry user data, dashed lines
carry signalling. Everything inside the dotted box is one base station.

```mermaid
flowchart LR
    UE["UE<br/>(phone, sensor, car)"]

    subgraph GNB["gNB — one base station"]
        direction TB
        RU["RU — Radio Unit<br/>antennas, D/A, up-conversion"]
        DU["DU — Distributed Unit<br/>PHY, MAC, RLC<br/>scheduler, HARQ"]
        CU["CU — Central Unit<br/>RRC, PDCP, SDAP"]
        RU -- "fronthaul<br/>eCPRI, split 7.2x" --> DU
        DU -- "F1" --> CU
    end

    subgraph CORE["5G Core"]
        direction TB
        AMF["AMF<br/>registration, mobility"]
        SMF["SMF<br/>sessions, IP address"]
        UPF["UPF<br/>user-plane gateway"]
        AUSF["AUSF + UDM<br/>authentication, subscriber data"]
        PCF["PCF<br/>policy, charging"]
        LMF["LMF<br/>position computation"]
        AMF -.-> SMF
        AMF -.-> AUSF
        SMF -.-> PCF
        SMF -. "N4" .-> UPF
        AMF -.-> LMF
    end

    DN["Data Network<br/>internet or private"]
    GNB2["neighbour gNB"]

    UE == "Uu — the radio<br/>user data" ==> RU
    UE -. "Uu — RRC signalling" .-> RU
    UE -. "N1 — NAS, relayed by the gNB" .-> AMF
    CU == "N3 — GTP-U tunnel" ==> UPF
    CU -. "N2 — NGAP" .-> AMF
    UPF == "N6" ==> DN
    CU -. "Xn — handover, direct gNB to gNB" .-> GNB2
    CU -. "NRPPa" .-> LMF
```

Two things to read off it. First, **NAS goes past the gNB, not through it**: the N1 line starts at the
UE and ends at the AMF, and the gNB only forwards the sealed envelope. Second, **user data touches
exactly one core function**, the UPF; every other box in the core is signalling only. That is the
user-plane/control-plane split drawn as geography.

---

## Part II — The radio: a resource to be shared

### II.1 Where 5G lives in the spectrum

**Spectrum** is the range of usable radio frequencies; regulators sell operators exclusive rights to
**bands** (named ranges) within it. 5G defines two families:

- **FR1** — *Frequency Range 1*, 410 MHz to 7.125 GHz. The workhorse. Our thesis uses 3.5 GHz, in the
  middle of this range, which is the main 5G band worldwide.
- **FR2** — 24.25 GHz to 71 GHz, called **mmWave** (*millimetre wave*, because the wavelength is a few
  millimetres). Enormous bandwidth, but blocked by walls, bodies and rain, so it is used for hotspots.

**Bandwidth** is how wide a slice of spectrum a carrier occupies. Ours is 100 MHz, the largest common
FR1 channel.

**Duplexing** is how uplink and downlink are separated so they do not collide:

- **FDD** — *Frequency Division Duplex*: uplink and downlink use **different frequencies**, both
  active at once. Their channels are genuinely different, which is exactly why the UE must *measure*
  the downlink channel and *report* it back — the base station cannot infer it from what it receives.
  **This is the entire reason CSI feedback exists, and why the thesis is FDD.**
- **TDD** — *Time Division Duplex*: same frequency, alternating in time. Because both directions use
  the same frequency, the base station can estimate the downlink channel from the uplink it just
  received (*channel reciprocity*), and needs far less feedback.

### II.2 How the radio is cut into pieces

5G divides its resource in both time and frequency; the units below are the vocabulary of every
scheduler.

**In frequency:**

- **Subcarrier** — one narrow tone. The spacing between tones, **SCS** (*subcarrier spacing*), is
  Δf and it is configurable: 15, 30, 60, 120 or 240 kHz. The choice is called the **numerology**,
  labelled μ, with Δf = 15 × 2^μ kHz. We use 30 kHz (μ = 1). Wider spacing means shorter symbols,
  which resists fast movement and phase noise but costs more overhead in cyclic prefix.
- **Resource block (RB)** — always exactly **12 subcarriers**. This is the unit the scheduler
  allocates; nobody assigns single subcarriers. At 30 kHz an RB is 360 kHz wide, and a 100 MHz
  carrier holds 273 of them (3276 subcarriers).
- **Bandwidth part (BWP)** — a contiguous chunk of the carrier that a particular UE is told to
  operate in. A cheap or idle device can be given a narrow BWP so it does not have to keep a 100 MHz
  receiver running.

**In time:**

- **OFDM symbol** — the T_u + T_cp block from the thesis: at 30 kHz, 33.3 µs of useful part plus
  ~2.3 µs of cyclic prefix.
- **Slot** — always **14 OFDM symbols**. At 30 kHz a slot is 0.5 ms.
- **Subframe** — always **1 ms**, containing 2^μ slots (two slots at 30 kHz).
- **Frame** — always **10 ms**, so 10 subframes. Frames are numbered 0–1023 (the **SFN**, *System
  Frame Number*), which is how UE and gNB agree on absolute time.

**The intersection:**

- **Resource element (RE)** — one subcarrier during one OFDM symbol. The smallest addressable thing
  in the system. Each RE carries exactly one complex value — in the thesis's notation, one `s_k(f)`
  per layer if it is a data RE. That value is a **QAM** symbol (*Quadrature Amplitude Modulation*: a
  point on a grid in the complex plane, whose amplitude and phase together encode several bits — 4
  bits for the 16-point grid, 6 for 64 points, 8 for 256).
- **Resource grid** — the whole time-by-frequency table, one per antenna port. This is the picture in
  Figure 2c of the walkthrough.

### II.3 What is always on the air

Even with no user connected, a cell transmits certain signals so that phones can find it.

- **SSB** — *Synchronization Signal Block*, sent periodically (typically every 20 ms). It contains:
  - **PSS** and **SSS** (*Primary/Secondary Synchronization Signal*) — two fixed patterns the UE can
    detect without knowing anything. Finding them gives the UE the timing of the cell, its frequency
    reference, and the **PCI** (*Physical Cell Identity*, a number 0–1007 identifying the cell).
  - **PBCH** — *Physical Broadcast Channel*, carrying the **MIB** (*Master Information Block*), about
    24 bits saying where to look for the next piece of information.
- **SIB1** — *System Information Block 1*, the cell's public notice board: which frequencies to use
  for uplink, how to perform random access, which operator owns the cell, whether the cell is barred.
- **Reference signals** — known patterns used for measuring rather than carrying data:
  - **CSI-RS** — *Channel State Information Reference Signal*. The downlink pilot the UE measures to
    estimate the channel. **This is the signal that produces the thesis's `H`.**
  - **DM-RS** — *Demodulation Reference Signal*. Sent *through the same precoder as the data*, so the
    UE can estimate the effective channel it actually experiences without knowing the precoder.
  - **SRS** — *Sounding Reference Signal*, sent by the UE so the gNB can measure the uplink.
  - **PT-RS**, **TRS** — smaller helpers for phase noise and fine time/frequency tracking.

In FR2 and in massive-**MIMO** FR1 — *Multiple Input, Multiple Output*, meaning many antennas at both
ends of the link, "massive" when the base station has tens or hundreds — the SSB is repeated in
several **beams** pointing in different
directions, so a UE anywhere in the sector can find at least one. The index of the SSB it found is
the network's first, coarse knowledge of where the UE is — relevant background for the thesis's
beam-management experiments.

### II.4 Channels: logical, transport, physical

This trips up everybody, so state it plainly. "Channel" is used at three levels, and they are
different things:

- **Logical channel** — *what kind of information* it is: control or user data. Example: **DTCH**
  (dedicated traffic channel), **CCCH** (common control channel).
- **Transport channel** — *how it is packaged and protected* for transmission: **DL-SCH**
  (downlink shared channel), **UL-SCH**, **PCH** (paging), **BCH** (broadcast), **RACH**.
- **Physical channel** — *the actual waveform and REs on the air*:
  - **PDSCH** — *Physical Downlink Shared Channel*: user data, downlink. The thesis's payload.
  - **PDCCH** — *Physical Downlink Control Channel*: the scheduler's instructions.
  - **PUSCH** / **PUCCH** — the uplink equivalents (data / control). **CSI reports travel here.**
  - **PRACH** — *Physical Random Access Channel*: the UE's first "hello".
  - **PBCH** — the broadcast channel described above.

"Shared" in PDSCH means the resource is not dedicated to one user; the scheduler reassigns it every
slot. That is fundamental to how 5G works: nothing is reserved, everything is granted per slot.

**CORESET** — *Control Resource Set*: the region of the grid where a UE looks for PDCCH. Because the
UE cannot search the whole grid, it is told a small set of candidate locations and it tries to decode
each one — a process called **blind decoding**.

**RNTI** — *Radio Network Temporary Identifier*, a 16-bit number that says *whom a PDCCH message is
for*. The identity is not written in the message; instead the error-check bits are scrambled with the
RNTI, so only the intended UE gets a valid checksum. Different RNTIs exist for different purposes:
**C-RNTI** (this specific connected UE), **SI-RNTI** (system information for everyone), **P-RNTI**
(paging), **RA-RNTI** (random-access response).

---

## Part III — The protocol stack: what happens to a packet on the way down

A **protocol stack** is a pile of software layers. Each layer takes the unit handed down from above,
adds its own small header, and passes the result down; on the receiving side each layer strips its
own header and hands the rest up. The word **header** just means a few bytes of bookkeeping placed in
front of the payload.

Two pieces of vocabulary used constantly in specs:

- **SDU** — *Service Data Unit*: what a layer receives from above (its input, not yet touched).
- **PDU** — *Protocol Data Unit*: what a layer produces (input + its own header).
  So "the RLC PDU" means "the block RLC created". One layer's PDU is the next layer's SDU.

### III.1 The layers, top to bottom (user plane)

**Figure 2 — the user-plane stack, drawn as peers.** Each layer talks to *its own counterpart* on the
other side (the dashed horizontal lines): PDCP in the UE is decrypted by PDCP in the gNB, and neither
knows what RLC below them is doing. Vertical arrows are "hand the block down / up". The gNB's copy of
the stack is split across CU, DU and RU exactly as in Figure 1.

```mermaid
flowchart LR
    subgraph UEs["UE"]
        direction TB
        A0["Application<br/>IP packet"] --> A1["SDAP<br/>QoS flow to radio bearer"]
        A1 --> A2["PDCP<br/>ciphering, sequence numbers,<br/>header compression, duplicate removal"]
        A2 --> A3["RLC<br/>segmentation, ARQ"]
        A3 --> A4["MAC<br/>multiplexing, HARQ, timing advance"]
        A4 --> A5["PHY<br/>coding, modulation, MIMO, OFDM"]
    end

    subgraph GNBs["gNB"]
        direction TB
        B0["GTP-U / UDP / IP<br/>tunnel to the core"] --> B1["SDAP  (CU)"]
        B1 --> B2["PDCP  (CU)"]
        B2 --> B3["RLC  (DU)"]
        B3 --> B4["MAC  (DU)<br/>the scheduler lives here"]
        B4 --> B5["PHY  (DU + RU)"]
    end

    subgraph UPFs["UPF"]
        direction TB
        C0["GTP-U / UDP / IP"] --> C1["IP forwarding<br/>to the data network"]
    end

    A1 -. "SDAP peer" .- B1
    A2 -. "PDCP peer — ciphering ends here" .- B2
    A3 -. "RLC peer" .- B3
    A4 -. "MAC peer" .- B4
    A5 -. "the air — Uu" .- B5
    B0 -. "N3" .- C0

    style A5 stroke-width:3px
    style B5 stroke-width:3px
```

Read the vertical arrows as **the transmit direction on each side**: each side walks its own stack
downwards to send and upwards to receive. The horizontal dashed lines are the peer relationships, and
they line up layer with layer. The two thick boxes are the PHY layers — everything in the thesis's
Figure 1 is inside them, and everything else on this page sits above them.

- **SDAP** — *Service Data Adaptation Protocol*. New in 5G. It reads the **QoS flow** marking on each
  packet (see IV.E) and puts the packet on the right **radio bearer**. A *bearer* is a pipe with
  agreed properties — "this bearer is for voice, low delay, no retransmission" — and *QoS* is
  *Quality of Service*, the formal promise about delay, loss and rate.
- **PDCP** — *Packet Data Convergence Protocol*. Encrypts the payload, protects control messages
  against tampering (**integrity protection**), numbers packets so they can be reordered, removes
  duplicates, and compresses repetitive IP headers. It is also the layer that keeps data alive across
  a handover, because it sits above the parts that get rebuilt.
- **RLC** — *Radio Link Control*. Cuts big blocks into pieces that fit the size the scheduler just
  granted (**segmentation**) and, in its acknowledged mode, retransmits pieces that were lost
  (**ARQ**, *Automatic Repeat reQuest*).
- **MAC** — *Medium Access Control*. The scheduler's layer, operating per slot: it decides which UEs
  transmit, assembles data from several bearers into one transport block, and runs **HARQ**
  (*Hybrid ARQ*) — fast retransmission with combining, described in IV.F.
- **PHY** — *Physical layer*. Coding, modulation, MIMO, OFDM, the actual waveform. Everything in the
  thesis's Figure 1 is inside this box.

**Transport block (TB)** — the unit MAC hands to PHY: all the bits to be sent to one UE in one slot on
one carrier. Its size is computed from the allocation, which is the "budget of resource elements"
mentioned in the walkthrough.

### III.2 The control-plane stack

The same lower layers, with different things on top — and one crucial asymmetry: **RRC terminates at
the gNB, NAS does not.**

**Figure 3 — the control-plane stack.** Note the two peer links at the top: RRC pairs UE with gNB,
NAS pairs UE with AMF straight over the gNB's head. Below RRC the layers are the same ones as in
Figure 2, minus SDAP (there are no QoS flows to map for signalling).

```mermaid
flowchart LR
    subgraph UEc["UE"]
        direction TB
        U1["NAS<br/>registration, authentication, sessions"]
        U2["RRC<br/>connection, measurements, handover"]
        U3["PDCP<br/>ciphering + integrity protection"]
        U4["RLC"]
        U5["MAC"]
        U6["PHY"]
        U1 --> U2 --> U3 --> U4 --> U5 --> U6
    end

    subgraph GNBc["gNB"]
        direction TB
        G1["NGAP + SCTP / IP<br/>relays the NAS envelope"]
        G2["RRC"]
        G3["PDCP"]
        G4["RLC"]
        G5["MAC"]
        G6["PHY"]
        G1 --> G2 --> G3 --> G4 --> G5 --> G6
    end

    subgraph AMFc["AMF"]
        direction TB
        M1["NAS"] --> M2["NGAP"] --> M3["SCTP / IP"]
    end

    U1 -. "N1 — NAS peer, straight past the gNB" .- M1
    U2 -. "RRC peer — terminates at the gNB" .- G2
    U3 -. " " .- G3
    U4 -. " " .- G4
    U5 -. " " .- G5
    U6 -. "Uu" .- G6
    G1 -. "N2" .- M3
```

**SCTP** (*Stream Control Transmission Protocol*) is simply the transport used between gNB and core —
a relative of TCP designed for signalling, so that one lost message does not stall the others.
**NGAP** (*NG Application Protocol*) is the gNB↔AMF message set itself: "here is a UE's initial NAS
message", "set up this data tunnel", "page this UE".

- **RRC** — *Radio Resource Control*. The gNB↔UE conversation: connection setup, measurement
  configuration, handover commands, which BWP to use, how to report CSI. Almost every message named
  in Part IV is an RRC message.
- **NAS** — as introduced: the UE↔core conversation, forwarded transparently by the gNB.

**RRC states** — the UE is always in exactly one of three:

| State | What it means | Battery | Network knows your position to within |
|---|---|---|---|
| **RRC_IDLE** | No connection. Wakes periodically to check for pages. | Best | A *tracking area* (many cells) |
| **RRC_INACTIVE** | Connection suspended but its context is stored, so resuming is fast. | Good | A *RAN notification area* |
| **RRC_CONNECTED** | Actively scheduled, sending or receiving. | Worst | The exact cell and beam |

RRC_INACTIVE is a 5G addition motivated by apps that send small packets often: full setup from IDLE
costs tens of milliseconds and a lot of signalling, and INACTIVE avoids repeating it.

**Figure 4 — the RRC state machine**, with the message that causes each transition.

```mermaid
stateDiagram-v2
    [*] --> RRC_IDLE : power on, cell search
    RRC_IDLE --> RRC_CONNECTED : RACH + RRCSetup
    RRC_CONNECTED --> RRC_IDLE : RRCRelease
    RRC_CONNECTED --> RRC_INACTIVE : RRCRelease with suspendConfig
    RRC_INACTIVE --> RRC_CONNECTED : RRCResumeRequest / RRCResume
    RRC_INACTIVE --> RRC_IDLE : context discarded, or release
    note right of RRC_IDLE
        Network knows: tracking area
        UE listens: paging occasions only
    end note
    note right of RRC_INACTIVE
        Context kept on both sides
        Small data can be sent without
        full resume [R17 SDT]
    end note
    note right of RRC_CONNECTED
        Scheduled every slot
        CSI reporting active
    end note
```

**SDT** (*Small Data Transmission*, Release 17) lets a device in RRC_INACTIVE send a short packet —
a meter reading, a keep-alive — inside the random-access procedure itself, without ever going to
RRC_CONNECTED. It exists because for such devices the signalling used to cost more energy than the
data.

---

## Part IV — The story: from power-on to data, message by message

This is the part that gives the system its shape. Read it in order.

### IV.A Cell search — finding a network at all

The UE knows nothing: not the operator, not the frequency, not the time.

1. It scans the frequencies it supports, looking for the **PSS** pattern. PSS is short and fixed, so
   it can be detected by correlation — sliding a known pattern along the received samples and
   watching for a peak. Finding it gives coarse timing and one third of the cell identity.
2. It then finds **SSS**, which completes the **PCI** and confirms the frame timing.
3. It decodes **PBCH**, obtaining the **MIB**: the SFN, the subcarrier spacing to use for the initial
   control region, and where CORESET#0 is.
4. In CORESET#0 it finds a PDCCH addressed to **SI-RNTI**, which points to a PDSCH carrying **SIB1**.
   SIB1 tells it the operator identity (**PLMN**, *Public Land Mobile Network*, the operator's code),
   whether it may camp here, the uplink frequency, and the random-access parameters.

At this point the UE is **camped on the cell**: it can receive broadcast and be paged, but it has no
connection and cannot send anything except a random-access attempt.

**Figure 5 — cell search and system information.** Everything here is downlink-only; the UE has not
transmitted a single symbol yet.

```mermaid
sequenceDiagram
    autonumber
    participant UE
    participant gNB

    Note over gNB: SSB is broadcast every 20 ms<br/>in several beams, whether or not<br/>any UE is listening
    gNB-->>UE: PSS  (one of 3 fixed sequences)
    Note over UE: correlate, find symbol timing<br/>and coarse frequency
    gNB-->>UE: SSS  (one of 336 sequences)
    Note over UE: PCI = 3 x 336 = 1008 possible cell identities<br/>frame timing now known
    gNB-->>UE: PBCH carrying the MIB
    Note over UE: SFN, subcarrier spacing,<br/>where CORESET#0 is
    gNB-->>UE: PDCCH in CORESET#0, scrambled with SI-RNTI
    gNB-->>UE: PDSCH carrying SIB1
    Note over UE: PLMN (operator), cell barred or not,<br/>uplink frequency, RACH parameters
    Note over UE,gNB: UE is now CAMPED — can be paged,<br/>cannot yet transmit
```


### IV.B Random access — the first transmission

The UE has never transmitted. It does not know how far away it is, so it does not know how early to
transmit for its signal to arrive aligned with the gNB's slot boundaries. The **RACH** procedure
fixes exactly that. In its classic four-message form:

- **Msg1 — preamble.** The UE picks one of 64 predefined **preamble** patterns at random and sends it
  on **PRACH**. Random, because several UEs might do this in the same slot and the network needs to
  tell them apart. The preamble is designed so the gNB can measure its arrival time precisely.
- **Msg2 — Random Access Response (RAR).** The gNB replies (addressed to **RA-RNTI**, derived from
  *when* the preamble arrived) with three things: the **timing advance** (**TA**) — how much earlier
  the UE must transmit from now on to compensate its propagation delay — a small uplink **grant**
  (permission to transmit, with the exact REs to use), and a temporary identity, **TC-RNTI**.
- **Msg3 — RRC Setup Request.** The UE's first real uplink message, using that grant. It contains a
  random number plus a reason ("I have data", "I was paged").
- **Msg4 — contention resolution.** If two UEs picked the same preamble, both sent Msg3 and both are
  waiting. The gNB echoes back the identity from the Msg3 it managed to decode; the UE that sees its
  own number keeps the connection, the other backs off and retries. The temporary identity becomes
  the permanent-for-this-connection **C-RNTI**.

There is also a **2-step RACH** (msgA = preamble + data together, msgB = the response), added to cut
latency.

*Why the timing advance matters here and nowhere else in this document:* every UE's signal must arrive
inside the same cyclic prefix window at the gNB, or the orthogonality described in the walkthrough
breaks in the uplink. TA is how a cell of radius hundreds of metres keeps that true.

### IV.C RRC connection setup

The gNB sends **RRCSetup**, giving the UE its initial radio configuration; the UE answers
**RRCSetupComplete**, and inside that message it carries the first sealed NAS envelope for the core.
The UE is now in **RRC_CONNECTED**.

**Figure 6 — random access and connection setup**, four-step form, ending with the first NAS message
travelling onwards to the core.

```mermaid
sequenceDiagram
    autonumber
    participant UE
    participant gNB
    participant AMF

    Note over UE: picks 1 of 64 preambles at random<br/>and the SSB beam it heard best
    UE->>gNB: Msg1 — PRACH preamble
    Note over gNB: measures arrival time -> timing advance
    gNB-->>UE: Msg2 — RAR on PDSCH (addressed to RA-RNTI)
    Note over UE,gNB: RAR carries: timing advance, uplink grant, TC-RNTI
    UE->>gNB: Msg3 — RRCSetupRequest on PUSCH (random ID + cause)
    gNB-->>UE: Msg4 — contention resolution + RRCSetup
    Note over UE,gNB: the UE that sees its own random ID keeps the<br/>connection, any collided UE backs off and retries.<br/>TC-RNTI becomes C-RNTI
    UE->>gNB: RRCSetupComplete  { NAS: Registration Request }
    Note over UE: state is now RRC_CONNECTED
    gNB->>AMF: NGAP Initial UE Message  { the same sealed NAS envelope }
    Note over gNB,AMF: the gNB never opens it — see Figure 3
```

**Two-step random access [R16].** Msg1 and Msg3 are merged into a single **msgA** (preamble plus a
small data payload) and Msg2/Msg4 into **msgB**. It saves one round trip, which matters most for
low-latency and for large cells.

```mermaid
sequenceDiagram
    autonumber
    participant UE
    participant gNB
    UE->>gNB: msgA — preamble + PUSCH payload together
    gNB-->>UE: msgB — RAR + contention resolution + RRCSetup
    Note over UE,gNB: falls back to the 4-step flow if<br/>the payload part cannot be decoded
```

### IV.D Registration, authentication and security

The gNB forwards the NAS envelope to an **AMF** over the N2 interface.

1. **Registration Request** — the UE identifies itself. If it has no valid temporary identity it
   sends the **SUCI**: its permanent identity encrypted with the operator's public key. (In earlier
   generations the permanent identity — then called the **IMSI**, *International Mobile Subscriber
   Identity* — was sometimes sent in the clear, which allowed a fake base station to harvest the
   identities of everyone nearby, the so-called "IMSI catcher" attack; SUCI is the fix.)
2. **Authentication.** The AMF asks the **AUSF/UDM** for a challenge. The core sends a random number;
   the SIM computes a response using the secret key it shares with the operator, and only the genuine
   SIM can produce it. Crucially the UE *also* verifies the network's response — **mutual
   authentication** — so a fake base station cannot pass itself off as the operator. The procedure is
   called **5G-AKA** (*Authentication and Key Agreement*).
3. **NAS Security Mode Command / Complete** — from the shared secret both sides derive keys and
   switch on ciphering and integrity protection for NAS messages.
4. **AS Security Mode Command / Complete** — the gNB does the same for the radio link, using a key
   (**K_gNB**) that the core derives and hands to it. From now on RRC messages are integrity-protected
   and user data is encrypted at PDCP.
5. **Registration Accept** — the UE is registered, and receives a temporary identity (**5G-GUTI**) to
   use instead of its permanent one next time.

**Figure 7 — registration, authentication and security.** Two security layers are switched on, in
this order and never the other way round: NAS first (UE↔core), then AS (UE↔gNB), because the radio
key is derived from the core key.

```mermaid
sequenceDiagram
    autonumber
    participant UE
    participant gNB
    participant AMF
    participant AUSF as AUSF + UDM

    UE->>AMF: Registration Request { SUCI or 5G-GUTI }
    Note over UE,AMF: SUCI = permanent identity encrypted with the<br/>operator public key, so it cannot be harvested
    AMF->>AUSF: authentication request
    AUSF-->>AMF: challenge (random number + expected answer)
    AMF-->>UE: Authentication Request { RAND, AUTN }
    Note over UE: the SIM checks AUTN — this is where the UE<br/>verifies the NETWORK, blocking fake base stations
    UE->>AMF: Authentication Response { RES* }
    AMF->>AUSF: verify RES*
    AUSF-->>AMF: success + key material
    Note over UE,AMF: both sides now hold the same keys — 5G-AKA

    AMF-->>UE: NAS Security Mode Command
    UE->>AMF: NAS Security Mode Complete
    Note over UE,AMF: NAS messages ciphered and integrity-protected

    AMF->>gNB: NGAP Initial Context Setup { K_gNB, UE capabilities }
    gNB-->>UE: RRC SecurityModeCommand
    UE->>gNB: RRC SecurityModeComplete
    Note over UE,gNB: AS security on: RRC integrity-protected,<br/>user data ciphered at PDCP

    gNB-->>UE: RRCReconfiguration { measurement config, CSI reporting config }
    UE->>gNB: RRCReconfigurationComplete
    AMF-->>UE: Registration Accept { 5G-GUTI, allowed slices }
    UE->>AMF: Registration Complete
```

### IV.E Getting a data connection: the PDU session

Registration proves who you are; it does not give you an IP address. That is a separate step.

- The UE sends **PDU Session Establishment Request** (NAS, to the **SMF**).
- The SMF picks a **UPF**, tells it the rules over the N4 interface, and allocates an IP address.
- The result is a **PDU session**: the end-to-end pipe from UE to the data network.
- Inside the session, traffic is sorted into **QoS flows**, each labelled with a **QFI** (*QoS Flow
  Identifier*) and characterized by a **5QI** (*5G QoS Identifier*) — a standardized number meaning
  something like "delay budget 100 ms, packet loss 10⁻³, non-guaranteed rate". Voice, video and
  background sync get different 5QIs.
- The gNB maps QoS flows onto **DRBs** (*Data Radio Bearers*) — the radio pipes with matching
  behaviour — and it is **SDAP** that performs this mapping, which is why that layer exists.

Now user data can flow: internet → UPF → (N3, using a tunnelling protocol called **GTP-U**) → gNB →
radio → UE.

**Figure 8 — PDU session establishment.** The radio bearer is created *last*: the core decides what
the session is, and only then does the gNB build the radio pipe that carries it.

```mermaid
sequenceDiagram
    autonumber
    participant UE
    participant gNB
    participant AMF
    participant SMF
    participant UPF
    participant DN as Data Network

    UE->>AMF: NAS PDU Session Establishment Request { slice, session type }
    AMF->>SMF: create session
    SMF->>UPF: N4 rules — how to treat this UE's packets
    UPF-->>SMF: acknowledged, tunnel endpoint assigned
    SMF-->>AMF: session accepted { IP address, QoS profiles }
    AMF->>gNB: NGAP PDU Session Resource Setup Request
    Note over gNB: decides how many DRBs to create and<br/>which QoS flows go on each one
    gNB-->>UE: RRCReconfiguration { DRB setup, SDAP mapping rules }
    UE->>gNB: RRCReconfigurationComplete
    gNB-->>AMF: NGAP PDU Session Resource Setup Response { gNB tunnel endpoint }
    AMF->>SMF: forward
    SMF->>UPF: N4 update — where to send downlink packets
    AMF-->>UE: NAS PDU Session Establishment Accept { IP address, QFI list }
    Note over UE,DN: user plane is now open:<br/>UE - gNB - (GTP-U) - UPF - internet
    DN-->>UPF: first downlink packet
    UPF-->>gNB: N3 GTP-U
    gNB-->>UE: PDSCH
```

### IV.F Data transfer: what happens every 0.5 ms

> **This section is self-contained and assumes nothing.** Every term it uses is defined here, even if
> it appeared earlier in the document, so the scheduling loop can be read on its own.

#### F.0 How to read this section

It is built as a **ladder**. Level 1 is a picture anyone can follow after one reading. Each level
after it **zooms into one box of the previous level's figure** and answers the questions that figure
left open — and each level ends with a short list of exactly those questions, saying which level
answers them. Read straight down and nothing will appear before it has been explained. Figures are
numbered **F-1** to **F-9** and belong only to this section.

The last subsection, **F.16**, collapses the whole ladder back into a single reference diagram, at
full engineering detail. It is the one to come back to later, and the one to jump straight to if you
already know 5G.

#### F.1 The loop in six sentences

Data arrives from the internet for your phone. A piece of software in the base station, the
**scheduler**, decides every half-millisecond which phones get which slice of the radio, and how much
data each slice can carry. It announces that decision. It sends the data. Your phone answers "got it"
or "failed". Then it does all of that again, half a millisecond later, for as long as you are
connected.

Everything below is detail on those six sentences.

#### F.2 Look-up table

Skim this once and come back to it whenever a term appears. Nothing here needs to be memorized now.

| Term | What it is |
|---|---|
| **Slot** | The scheduling period: 14 OFDM symbols. At 30 kHz subcarrier spacing, 0.5 ms. Every decision below is remade once per slot. |
| **RB** — resource block | 12 adjacent subcarriers. The unit the scheduler hands out; nobody allocates single subcarriers. 100 MHz at 30 kHz = 273 RBs. |
| **RE** — resource element | One subcarrier during one OFDM symbol: the smallest cell of the grid, holding exactly one complex value. |
| **PDCCH** — Physical Downlink Control Channel | Where the gNB puts its instructions. Carries the DCI. |
| **DCI** — Downlink Control Information | The instruction itself: a message of 40–70 bits saying "UE X, here is your allocation, with these parameters". |
| **PDSCH** — Physical Downlink Shared Channel | Where the user data goes. "Shared" = not reserved for anyone; reassigned every slot. |
| **PUCCH** — Physical Uplink Control Channel | The UE's small return path: acknowledgements, CSI reports, scheduling requests. |
| **PUSCH** — Physical Uplink Shared Channel | Uplink user data. Large CSI reports ride here too, because they do not fit on PUCCH. |
| **UCI** — Uplink Control Information | The collective name for what a UE sends on PUCCH: HARQ-ACK, CSI, scheduling request. |
| **C-RNTI** | The UE's 16-bit identity in this cell. It is never written inside a DCI; instead the DCI's error-check bits are scrambled with it, so only the right UE gets a valid checksum. |
| **CORESET** — Control Resource Set | The region of the grid where PDCCH may appear: 1–3 OFDM symbols wide, a configured set of RBs. The UE searches only here. |
| **Search space** | The list of candidate positions inside the CORESET that the UE must try to decode, and how often. |
| **CCE / REG** | The building blocks of a PDCCH. A **REG** is one RB in one symbol (12 REs). A **CCE** is 6 REGs. One PDCCH occupies 1, 2, 4, 8 or 16 CCEs — the **aggregation level**. More CCEs = more repetition = more robust, used for UEs at the cell edge. |
| **DM-RS** — Demodulation Reference Signal | Known symbols embedded *inside* the PDSCH allocation and sent **through the same precoder as the data**, so the UE can estimate the effective channel `[H_eff]_kk` without ever knowing `W`. |
| **CSI-RS** — CSI Reference Signal | A separate known signal, **not** precoded (or precoded differently), used to measure the raw channel `H` for reporting. This is the signal that produces the thesis's channel matrix. |
| **MCS** — Modulation and Coding Scheme | A 5-bit index into a 32-entry table. Each entry gives two things at once: the modulation order (QPSK / 16-QAM / 64-QAM / 256-QAM) and the target code rate. |
| **TB** — transport block | All the bits sent to one UE in one slot on one carrier: the unit that gets one CRC and one HARQ process. |
| **HARQ process** | One "slot" of retransmission bookkeeping: a buffer holding one transport block's soft information while its acknowledgement is pending. Up to 16 run in parallel per UE. |
| **RV** — redundancy version | Which portion of the encoder's output is transmitted this time. Retransmissions use a different RV, so the receiver gets *new* parity rather than a copy. |
| **K0, K1, K2** | Timing offsets in slots: PDCCH→PDSCH (K0), PDSCH→acknowledgement (K1), uplink grant→PUSCH (K2). All are signalled, not fixed. |
| **UPF, CU, DU, RU, N3, F1, Uu** | The boxes and cables of the network. Introduced in Level 2 — ignore them until then. |

---

#### F.3 Level 1 — the conversation

Two participants only: your phone and the base station. This is the whole section in one picture.

**Figure F-1 — the loop, with nothing else in the way.**

```mermaid
sequenceDiagram
    autonumber
    participant UE as your phone
    participant gNB as the base station

    Note over gNB: data for this phone has arrived<br/>and is waiting in a queue

    loop every 0.5 ms
        gNB-->>UE: a known test signal, so the phone can see how good the radio is
        UE->>gNB: a report of what it saw
        Note over gNB: the scheduler decides: how much radio this phone gets,<br/>and how densely the data may be packed into it
        gNB-->>UE: the announcement of that decision
        gNB-->>UE: the data itself
        UE->>gNB: got it, or failed
        Note over gNB: if failed, send more of it<br/>if fine, move on to the next piece<br/>and adjust the density for next time
    end
```

Every arrow has an official name and a precise location on the air. Those arrive in Level 5.

**What this raises.**

- Where does the waiting data come from, and how did it reach the base station? → **Level 2**
- The base station is drawn as one box. What is actually inside it? → **Level 2**, then **Level 3**
- What happens to a packet on the way through? → **Level 3**
- The "announcement" and the "got it" are not user data. Who produces them? → **Level 4**
- What are these arrows actually called, and what do they look like? → **Level 5** and **Level 6**
- What exactly does the announcement say? → **Level 7**
- All six arrows in half a millisecond — is that literally true? → **Level 8**

---

#### F.4 Level 2 — where the actors are

Figure F-2 expands the two boxes of Figure F-1 outwards, to show what is behind them.

**Figure F-2 — the path from a server to your phone.** Thick arrows carry user data.

```mermaid
flowchart LR
    DN["a server on the internet<br/>e.g. a video service"]
    UPF["UPF<br/>the operator's gateway.<br/>Every packet for every phone<br/>enters the network here"]

    subgraph GNB["the gNB — one base station, built as three boxes"]
        direction LR
        CU["CU — central unit<br/>in a data centre,<br/>possibly far away.<br/>Serves many sites"]
        DU["DU — distributed unit<br/>in a cabinet at the foot<br/>of the mast.<br/>THE LOOP OF FIGURE F-1<br/>RUNS ENTIRELY HERE"]
        RU["RU — radio unit<br/>at the top of the mast:<br/>antennas, amplifiers,<br/>the analogue signal"]
        CU == "F1<br/>fibre, per packet" ==> DU
        DU == "fronthaul<br/>fibre, per sample" ==> RU
    end

    UE["your phone"]

    DN == "ordinary internet routing" ==> UPF
    UPF == "N3<br/>a tunnel across the operator's<br/>own network" ==> CU
    RU == "Uu — the air" ==> UE
```

Reading it in words:

- **UPF** — *User Plane Function*. The gateway between the internet and the operator. It knows which
  phone owns which IP address, and it is the **only** part of the operator's core network that user
  data passes through. Everything else in the core handles signalling.
- **N3** — the name of the link from the UPF to the base station. Physically ordinary fibre carrying
  ordinary IP; logically a **tunnel**, meaning each packet is wrapped in an extra header saying which
  phone and which base station it belongs to, so the network can route it without inspecting the
  packet inside.
- **gNB** — the base station, and it is three boxes rather than one because they have very different
  timing requirements. The **RU** must sit at the antennas. The **DU** must be close, because it has
  to decide, transmit and hear an answer within a few hundred microseconds. The **CU** can be
  kilometres away, because nothing it does is that urgent. Level 3 shows exactly which work sits in
  which box, and Level 4 explains why the line is drawn there.
- **Uu** — the name of the radio link itself. This is where the thesis lives.

**What this raises.**

- What does each of those three boxes actually *do* to the packet? → **Level 3**
- If the loop runs in the DU, what is the CU for? → **Level 3** and **Level 4**
- The announcement and the acknowledgement are not packets from the internet. Where are they made?
  → **Level 4**

---

#### F.5 Level 3 — what happens to the packet inside each box

Figure F-3 opens up the **gNB box of Figure F-2** and the **phone**, and shows the software layers
inside each. A layer takes what the layer above hands it, does one job, adds a small header of its
own, and passes it down; on the other side each layer undoes its counterpart's work. The dashed
horizontal lines pair each layer with the one it is talking to.

**Figure F-3 — the user-data path, layer by layer.**

```mermaid
flowchart LR
    subgraph CUx["gNB — CU"]
        direction TB
        cS["SDAP<br/>which pipe does this<br/>packet belong to"]
        cP["PDCP<br/>encrypt, number the packets"]
        cS --> cP
    end

    subgraph DUx["gNB — DU"]
        direction TB
        dR["RLC<br/>cut into pieces that fit<br/>the size just granted"]
        dM["MAC<br/>THE SCHEDULER.<br/>Builds one block per slot"]
        dY["PHY<br/>error-correcting code, QAM,<br/>precoding, OFDM"]
        dR --> dM --> dY
    end

    subgraph UEx["your phone"]
        direction TB
        uY["PHY<br/>demodulate, decode,<br/>check for errors"]
        uM["MAC<br/>unpack the block"]
        uR["RLC<br/>reassemble the pieces"]
        uP["PDCP<br/>decrypt, put back in order"]
        uS["SDAP"]
        uA["the app"]
        uY --> uM --> uR --> uP --> uS --> uA
    end

    UPFx["UPF"] ==> cS
    cP == "F1" ==> dR
    dY == "the air" ==> uY

    cP -. "PDCP peer — encryption ends here" .- uP
    dR -. "RLC peer" .- uR
    dM -. "MAC peer" .- uM
    dY -. "PHY peer" .- uY
```

What each layer is for, in one line each:

- **SDAP** — sorts packets into the right pipe, because one phone can have several with different
  quality promises (a video call must not queue behind a file download).
- **PDCP** — encrypts, numbers the packets so they can be reordered, and discards duplicates. This is
  where your data stops being readable by anyone in between.
- **RLC** — cuts a packet into pieces that fit whatever the scheduler granted this slot, and
  retransmits pieces that go missing.
- **MAC** — the scheduler. Once per slot it decides who gets what, gathers bits from the queues and
  builds exactly one block of bits per phone.
- **PHY** — turns that block into a waveform: error-correcting code, QAM mapping, precoding across
  the 64 antennas, OFDM. Everything the thesis models is inside this box.

Now the CU/DU split of Level 2 explains itself. **PDCP and above do not know that slots exist** —
they work per packet, and a millisecond of fibre delay changes nothing for them. **MAC and PHY live
and die by the slot clock**, so they must be at the mast.

**What this raises.**

- The announcement and the acknowledgement never came from the app. Which layer invents them?
  → **Level 4**
- If MAC produces one block per slot, what decides how big that block is? → **Level 6** and **Level 7**

---

#### F.6 Level 4 — where the control messages are born

Figure F-3 followed the user data. Figure F-4 is the same three stacks with the **user data removed**
and only the loop's own control traffic drawn. The question it answers is *where each arrow of
Figure F-1 comes from*, and the answer is the single most useful fact in this section.

**Figure F-4 — the control traffic of the loop, and the layer each message is born in.** The boxes sit
left to right in the same order as Figure F-2. Arrows 2 and 4 are the phone's own messages, as their
labels say; arrows 1 and 3 come from the base station.

```mermaid
flowchart LR
    subgraph CUy["gNB — CU"]
        direction TB
        rrc["RRC<br/>configured all of this<br/>in advance and is<br/>now doing nothing"]
    end

    subgraph DUy["gNB — DU"]
        direction TB
        dM2["MAC — the scheduler<br/>*** the grant is BORN here ***<br/>also the HARQ manager<br/>and link adaptation"]
        dY2["PHY<br/>sends it, receives the answers"]
        dM2 --> dY2
    end

    subgraph UEy["your phone"]
        direction TB
        uY2["PHY<br/>*** the channel report is BORN here ***<br/>measures the test signal,<br/>decodes and checks the data"]
        uM2["MAC<br/>*** the acknowledgement is BORN here ***<br/>packs report + acknowledgement together"]
        uY2 --> uM2
    end

    dY2 -. "1. the test signal" .-> uY2
    dY2 <-. "2. the channel report — sent BY the phone" .-> uM2
    dY2 -. "3. the grant" .-> uM2
    dY2 <-. "4. got it or failed — sent BY the phone" .-> uM2
    dY2 -. "delivered up to" .-> dM2

    rrc -. "milliseconds to minutes earlier:<br/>where to look for grants,<br/>how often to report,<br/>which resources to answer on" .-> dM2
    rrc -. "the same configuration,<br/>sent once to the phone" .-> uM2
```

**Nothing in this loop goes above MAC.** The grant, the acknowledgement, the channel report and the
decision to retransmit are all born and consumed in **MAC and PHY**. RRC — the layer that sets up
connections — configured the machinery earlier and then stepped out; it is not involved again unless
something needs reconfiguring. PDCP and SDAP see only user data and do not know a slot exists.

That is also the real reason for the CU/DU split: the scheduler must decide, transmit and receive an
acknowledgement within a few hundred microseconds, while PDCP tolerates the latency of a long fibre.
**The split is drawn exactly where the timing requirement changes.**

**What this raises.**

- These four messages travel on the same radio at the same time as the data. How do they not collide?
  → **Level 5** (they have their own named channels) and **Level 6** (their own resource elements)

---

#### F.7 Level 5 — what appears on the air

Each arrow of Figure F-4 now gets its official name. The names come in three layers, because 3GPP
separates three questions: *what kind of information it is* (logical channel), *how it is packaged and
protected* (transport channel), and *what physically appears on the air* (physical channel).

**Figure F-5 — from the queue to the air, downlink.** This expands the "the air" arrow of Figure F-3.

```mermaid
flowchart TB
    subgraph L["what it is — logical channels"]
        DTCH["DTCH<br/>dedicated traffic channel<br/>= one UE's user data"]
        DCCH["DCCH<br/>dedicated control channel<br/>= RRC messages for one UE"]
    end
    subgraph T["how it is packaged — transport channels"]
        DLSCH["DL-SCH<br/>one transport block per slot<br/>CRC + LDPC + rate matching + HARQ"]
    end
    subgraph P["what is on the air — physical channels and signals"]
        PDSCHn["PDSCH<br/>the allocated REs"]
        DMRSn["DM-RS<br/>inside the same allocation"]
        PDCCHn["PDCCH<br/>in the CORESET"]
        CSIRSn["CSI-RS<br/>its own REs"]
    end

    DTCH --> DLSCH
    DCCH --> DLSCH
    DLSCH --> PDSCHn
    PDSCHn -. "sent through the SAME precoder" .- DMRSn
    SCHED["MAC scheduler<br/>decides the allocation"] --> DCIb["DCI<br/>CRC scrambled with C-RNTI<br/>Polar coded"]
    DCIb --> PDCCHn
    PHYc["PHY configuration<br/>set by RRC"] --> CSIRSn
```

Three things to read off it. **The grant does not come from the data path at all** — the scheduler
generates it and it is coded separately, which is why it uses a different error-correcting code
(Polar, good for tens of bits) than the data (LDPC, good for thousands). **DM-RS is not a channel**,
it is extra resource elements inside the PDSCH allocation. And **CSI-RS is independent of any
allocation**: it is configured by RRC and transmitted on its own schedule whether or not this phone
is being served.

Mapping back to Figure F-1: arrow 1 is CSI-RS, arrow 2 is a CSI report on PUCCH, arrow 3 is a DCI on
PDCCH, arrow 4 is PDSCH with DM-RS inside it, and arrow 5 is HARQ-ACK on PUCCH.

**What this raises.**

- Where in the grid does each of these sit, and how much room is left for data? → **Level 6**

---

#### F.8 Level 6 — where exactly in the grid

Figure F-6 expands one box of Figure F-5 into resource elements: one resource block — 12 subcarriers
— across one 14-symbol slot, in the downlink. This is what makes "the grant says which REs" concrete.

**Figure F-6 — the resource grid of one RB in one downlink slot.** Rows are subcarriers, columns are
OFDM symbols (time runs left to right).

| SC \ sym | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 11 | C | C | D | · | · | · | · | · | · | · | · | · | · | · |
| 10 | C | C | D | · | · | · | · | · | · | · | · | · | · | · |
| 9  | C | C | D | · | · | · | · | · | · | R | · | · | · | · |
| 8  | C | C | D | · | · | · | · | · | · | R | · | · | · | · |
| 7  | C | C | D | · | · | · | · | · | · | · | · | · | · | · |
| 6  | C | C | D | · | · | · | · | · | · | · | · | · | · | · |
| 5  | C | C | D | · | · | · | · | · | · | · | · | · | · | · |
| 4  | C | C | D | · | · | · | · | · | · | · | · | · | · | · |
| 3  | C | C | D | · | · | · | · | · | · | R | · | · | · | · |
| 2  | C | C | D | · | · | · | · | · | · | R | · | · | · | · |
| 1  | C | C | D | · | · | · | · | · | · | · | · | · | · | · |
| 0  | C | C | D | · | · | · | · | · | · | · | · | · | · | · |

`C` = CORESET, where PDCCH candidates live (symbols 0–1 here; 1 to 3 symbols is configurable).
`D` = DM-RS, "front-loaded" at symbol 2 so the UE can start estimating the channel before the data
arrives — for a fast-moving UE, extra DM-RS symbols are added later in the slot.
`R` = CSI-RS, four REs of a 4-port resource; a 32-port resource uses more.
`·` = PDSCH data: **one QAM symbol per RE per layer.**

Count them: 168 REs in the RB, of which 24 are control, 12 are DM-RS, 4 are CSI-RS, and 128 carry
data. That ratio — roughly 75–85% of REs carrying payload — is what turns "273 RBs at 16-QAM" into an
actual bit count, and Level 9 does that arithmetic.

**What this raises.**

- The grant has to describe all of this in a few dozen bits. How? → **Level 7**

---

#### F.9 Level 7 — what the grant says

A downlink grant in the common format (**DCI format 1_1**) is a fixed-length bit string. Its main
fields, and who consumes each:

| Field | Bits | Meaning |
|---|---|---|
| Frequency domain resource assignment | ~16 | *Which RBs* — a bitmap or a compact (start, length) code |
| Time domain resource assignment | 0–4 | Index into a configured table giving **K0** (which slot), the start symbol and the length |
| MCS | 5 | Modulation order **and** target code rate, from the MCS table |
| New data indicator (NDI) | 1 | Toggles when this is a *new* transport block; unchanged means *retransmission* |
| Redundancy version | 2 | Which part of the encoder output is being sent this time |
| HARQ process number | 4 | Which of the 16 buffers this belongs to |
| Antenna ports / number of layers | 4–6 | How many layers, and which DM-RS ports carry them |
| TCI state | 0–3 | Which beam / which reference signal this transmission is spatially related to |
| PDSCH-to-HARQ timing indicator | 0–3 | **K1**: in how many slots to send the acknowledgement |
| PUCCH resource indicator | 3 | *Where* on PUCCH to send it |
| TPC command | 2 | Adjust uplink power up or down |
| CRC | 24 | Scrambled with the C-RNTI — the addressing mechanism |

Read the NDI row twice: **that single bit is how the UE knows whether to clear its soft buffer or
combine into it.** Everything about HARQ hangs on it.

Note also that the grant never contains the phone's identity as a field. The UE finds its own grant by
**blind decoding**: it tries every candidate position in its search space, at every aggregation level,
and the CRC — scrambled with its C-RNTI — tells it which attempt, if any, was addressed to it.
Something like 44 attempts per slot, of which normally zero or one succeed.

**What this raises.**

- Figure F-1 drew six arrows inside one slot. With decoding time, is that possible? → **Level 8**

---

#### F.10 Level 8 — when each thing happens

**Figure F-7 — one transaction, showing which slot each step happens in.** This is Figure F-1 with
the timing made honest. Slot numbers assume K0 = 0 (data in the same slot as its grant) and K1 = 2,
both typical.

```mermaid
sequenceDiagram
    autonumber
    participant UE
    participant DU as gNB DU — scheduler + PHY
    participant CU as gNB CU — PDCP

    Note over CU: user packets waiting, ciphered and numbered
    Note over DU: slot n begins

    DU-->>UE: symbols 0-1 — PDCCH in the CORESET, DCI 1_1, CRC scrambled with C-RNTI
    Note over UE: blind-decodes its candidates,<br/>CRC passes on one of them -> this grant is mine
    DU-->>UE: symbol 2 — DM-RS, through the precoder
    Note over UE: estimates the effective channel it must equalize
    DU-->>UE: symbols 3-13 — PDSCH, one QAM symbol per RE per layer
    Note over UE: equalize, compute LLRs, descramble,<br/>LDPC decode, check CRC

    Note over UE: slot n+2 (K1 = 2)
    alt CRC passes
        UE->>DU: PUCCH — ACK
        Note over DU: free the HARQ buffer, send the next TB
    else CRC fails
        UE->>DU: PUCCH — NACK
        Note over UE: KEEP the LLRs in the soft buffer
        DU-->>UE: later slot — same HARQ process, NDI unchanged, new RV
        Note over UE: add the new LLRs to the stored ones,<br/>decode again on the combined evidence
    end

    Note over DU: link adaptation: raise or lower the MCS<br/>so about 10 percent of first attempts fail
```

**Why the acknowledgement is not immediate.** K1 exists because the UE needs time to demodulate and
run the LDPC decoder — the specification defines a minimum processing budget, and a capable UE can
manage roughly one slot while a basic one needs more. That budget, not the propagation delay, is what
sets the loop's latency. So the honest version of Figure F-1 is: the *grant and the data* are in one
slot, the *answer* is two slots later.

**Why 16 HARQ processes.** If the UE must wait 2 slots to acknowledge, and the gNB waits for the
acknowledgement before sending anything else, the link would idle two thirds of the time. Instead the
gNB starts a new transport block every slot on a *different* process number, so 16 transactions are
in flight simultaneously and the pipe never empties. Downlink HARQ is **asynchronous**: the
retransmission may come in any later slot, which is why the process number has to be carried
explicitly in the DCI.

**Why retransmissions are not repeats.** The LDPC encoder produces far more coded bits than fit in
the allocation; rate matching selects a window of them. The RV field selects *which* window, so a
retransmission delivers mostly parity the receiver has never seen. Combined with the stored LLRs, the
effective code rate drops with each attempt — the second try is not a second coin flip at the same
odds, it is a genuinely stronger code.

---

#### F.11 The same loop, uplink

Two extra steps at the front, because the gNB cannot see the UE's buffer:

1. **Scheduling request (SR)** — a single bit on a preassigned PUCCH resource, meaning "I have
   something to send". The UE gets such an opportunity periodically (every few slots).
2. **Buffer status report (BSR)** — once it has any grant at all, the UE reports *how much* data is
   queued, per group of logical channels, as a **MAC control element** (a small control message
   inserted alongside data in the same transport block).
3. The gNB then sends an **uplink grant** (DCI format 0_1) on PDCCH, and the UE transmits on **PUSCH**
   K2 slots later, with its own DM-RS. Uplink HARQ works the same way.

For our FDD system this happens on the *other* carrier, simultaneously — uplink and downlink do not
compete for slots, which is one of the simplifications FDD buys.

#### F.12 Two timescales: what is configured and what is operated

Everything in Levels 1–8 happens every slot. But the machinery it runs on — where to look for grants,
how often to report, which resources to answer on — was set up long before, by RRC, and changing any
of it costs a signalling exchange.

**Figure F-8 — the two timescales.**

```mermaid
flowchart LR
    subgraph slow["RRC — configuration, rare"]
        direction TB
        r1["CORESET + search space<br/>where to look for grants"]
        r2["CSI reporting configuration<br/>which CSI-RS, how often,<br/>which quantities, PUCCH resource"]
        r3["DRB and logical channel setup"]
        r4["HARQ and PUCCH resources,<br/>MCS table choice"]
    end

    subgraph fast["MAC + PHY — operation, every slot"]
        direction TB
        m1["measure CSI-RS -> report"]
        m2["scheduler: who, how many RBs,<br/>which MCS, how many layers"]
        m3["build + send DCI, PDSCH, DM-RS"]
        m4["decode, ACK or NACK, combine"]
        m1 --> m2 --> m3 --> m4
        m4 -. "next slot" .-> m2
    end

    r1 --> m3
    r2 --> m1
    r3 --> m2
    r4 --> m4

    slow -. "an RRCReconfiguration<br/>is needed to change any of this" .-> fast
```

The practical consequence for the thesis: a learned CSI encoder would be **configured** on the left —
which model, which codeword size, which reporting periodicity, all of it RRC signalling — and would
**run** on the right, once per report, inside PHY. Any proposal that requires changing the model
configuration per slot is a non-starter for exactly this reason.

#### F.13 Level 9 — one slot, with real numbers

Putting Levels 6, 7 and 8 together for a 100 MHz carrier at 30 kHz spacing, 16-QAM, code rate 0.6,
two layers, using the resource grid of Figure F-6:

| Step | Arithmetic | Result |
|---|---|---|
| Data REs per RB per slot | from Figure F-6 | 128 of 168 |
| RBs in the carrier | 100 MHz at 30 kHz | 273 |
| Data REs per slot, per layer | 273 × 128 | 34 944 |
| Coded bits per layer | × 4 bits (16-QAM) | 139 776 |
| Two layers | × 2 | 279 552 coded bits |
| Information bits | × 0.6 (code rate) | ≈ 167 700 bits |
| Per second | ÷ 0.5 ms | **≈ 335 Mbit/s** |

Two sanity checks on that number. It is **below** the 367 Mbit/s quoted earlier in this document for
a single layer, because that figure counted every subcarrier as data and ignored coding; multiplying
it by the 128/168 occupancy ratio gives 280 Mbit/s of coded bits per layer, which is exactly what the
table produces. And the transport block is not literally 167 700 bits: the size is rounded to one of
a standardized set, then cut into **code blocks** of at most 8448 bits each — about twenty of them —
because LDPC decoders are built for a fixed maximum block length and the pieces can be decoded in
parallel.

This is also where the thesis's stakes become visible. Going from 16-QAM to 64-QAM on the same
allocation multiplies the middle rows by 1.5, and adding layers multiplies them again. **Both depend
on the channel information the gNB has**, which is the subject of Level 10.

#### F.14 Everything on the air in this loop, in one table

| Information | Direction | Physical channel | Coding | Read by |
|---|---|---|---|---|
| The grant (DCI) | DL | PDCCH, in CORESET | Polar + CRC scrambled with C-RNTI | The UE's blind decoder |
| User data (transport block) | DL | PDSCH | LDPC + CRC | The UE's LDPC decoder |
| Effective-channel pilot | DL | DM-RS, inside the PDSCH REs | none — known sequence | The UE's equalizer |
| Raw-channel pilot | DL | CSI-RS, its own REs | none — known sequence | The UE's CSI computation |
| ACK / NACK | UL | PUCCH (short format) | tiny block code | The gNB's HARQ manager |
| CSI report | UL | PUCCH (long format) or PUSCH | Polar or LDPC | The gNB's scheduler and precoder |
| Scheduling request | UL | PUCCH | 1 bit, on/off | The gNB's scheduler |
| Buffer status | UL | inside PUSCH, as a MAC CE | with the transport block | The gNB's scheduler |

#### F.15 Level 10 — where the thesis touches this loop

Exactly two places, and it is worth being precise about them.

- **The CSI-RS → CSI report path** — arrows 1 and 2 of Figure F-1, rows 4 and 6 of the table above —
  is what the thesis replaces. Its encoder runs where the UE computes its report, inside the PHY box
  of Figure F-4; its decoder runs in the gNB, where the report becomes `W(f)`. Everything else in
  Levels 1–9 stays as it is.
- **The MCS and layer count** — the link-adaptation line of Figure F-7 and the middle rows of the
  table in F.13 — is what a better reconstruction *buys*. Improved CSI does not only aim the beam
  better; it lets the scheduler pick a denser modulation and more layers at the same error rate. That
  is the practical channel through which reconstruction quality becomes throughput, and it is why sum
  rate — not NMSE — is the honest end metric.

Everything else in this section — HARQ, blind decoding, the CORESET, K0/K1/K2, the buffer status
report — is assumed to work and is untouched by the thesis.

#### F.16 The reference diagram — the whole transfer in one picture

Figure F-9 collapses the whole ladder into one drawing, in which every frame is **drawn rather than
described**: each protocol data unit is a bar of labelled header segments, printed with its real field
sizes. The network builds the frame downward on the left, the phone takes it apart upward on the right,
and a line across the middle at every layer names what dies there.

**The control plane is not a separate diagram.** Each control frame is drawn inside the row of the
layer that creates it, in a shaded band: the RLC status report at RLC, the grant and the acknowledgement
at MAC, CSI-RS and the CSI report at PHY. Putting them there rather than in a section of their own is
what turns a claim into something visible — there are only three shaded bands, and **none of them is
above MAC**. In this phase nothing above MAC produces a single bit on the air.

**The two planes do not follow one another; they interleave.** The figure's vertical axis is the
protocol stack, not the clock, so the order in time is given by numbered marks placed on the elements
themselves — which is why CSI-RS carries a 2 even though it is drawn near the bottom. The order runs
like this. RRC configures everything. CSI-RS goes out and the report comes back, so the scheduler has
something to choose with. The packet then crosses the core and comes to rest in the DU's RLC buffer,
with no slot clock involved at all — that much can happen milliseconds early. There it stops, because
RLC cannot cut it until it knows how much room it will be given. The grant is issued. Only then do RLC,
MAC and PHY run, every size in them dictated by that grant. The acknowledgement follows two slots later.

So the crossing point is **RLC**, and it is marked on the figure: above that line a packet travels on
its own, below it nothing can move until a control message says how big it may be. It is the same
boundary the CU/DU split follows, and the reason the split is drawn where it is.

The figure carries its own legend. It is dense on purpose, so open it at full size; read it after the
ladder, not instead of it. Its elements are opened up one at a time — the slot clock across the top, how
CSI-RS is generated and measured, how a complex number becomes a radio wave, and why the band holds 273
resource blocks rather than 277 — in `5g-frame-waterfall-walkthrough.md`.

[![One integrated diagram of a 5G downlink transfer, with every frame drawn as a bar of labelled header segments. Numbered marks placed on the elements give the order in time, since the vertical axis is the protocol stack rather than the clock, and they show that user plane and control plane interleave: RRC configures, CSI-RS and the report let the scheduler choose, the packet reaches the DU with no slot clock, the grant is issued, the packet is then cut, coded and sent, and the phone answers two slots later. Below that, a slot timeline and what RRC set up in advance. The body follows one 1400-byte IP packet layer by layer: the UPF wraps it in outer IP, UDP, GTP-U with a TEID and a PDU Session Container carrying the QFI for the N3 hop, SDAP adds one byte, PDCP adds three bytes and ciphers everything after them, F1-U wraps it again for the hop to the DU, RLC adds three to five bytes around one segment, MAC adds subheaders around the segment, a timing advance control element and padding, which together are one transport block, and the physical layer adds a CRC, cuts it into 20 code blocks, LDPC encodes, rate matches, scrambles, maps to 16-QAM on two layers and onto resource elements before the RU applies the beamforming weights, takes the IFFT, adds the cyclic prefix and transmits. The right-hand column shows the phone undoing every step in reverse, and a dashed line at each layer names what dies there. The payload keeps one colour throughout, so it is visibly the only thing that crosses the whole path. Control frames are drawn inside the row of the layer that creates them, in shaded bands: the RLC status report at RLC, the grant and the acknowledgement at MAC, CSI-RS and the CSI report at PHY. There are no such bands above MAC.](../../figures/5g_frame_waterfall.svg)](../../figures/5g_frame_waterfall.svg)

**Figure F-9 — one packet, every frame, both planes.**

Two more things are worth reading off it deliberately.

**The payload is the only thing that survives.** Every other segment is added by one layer and removed
by its counterpart: the GTP-U wrapper dies at the CU, the SDAP header and the ciphering at the phone's
SDAP and PDCP, the segmentation at its RLC, the subheaders at its MAC, and the transport block does not
exist above PHY at all. That is why the payload keeps one colour in every bar — the 1400 bytes that left
the server are the one thing that arrives. The GTP-U, F1-U and eCPRI segments are marked as single hops
for the same reason: they have no counterpart in the phone at all, because they only move a unit across
one link of the operator's own network. Mistaking them for protocol layers is the most common way to
misread a 5G stack diagram.

**There are three feedback loops, not one**, and all three are drawn. HARQ answers in about a
millisecond and repairs a transport block, with a new redundancy version rather than a copy. ARQ answers
in tens of milliseconds, through the RLC status report, and repairs the byte ranges HARQ abandoned. Link
adaptation answers over many slots, by moving the MCS until the first loop keeps failing at exactly the
rate it was designed to fail at. The thesis feeds the third one — better channel information buys a
denser MCS and more layers at the same error rate — and touches the first two only by making them fire
less often.

One deliberate simplification is worth naming. A CSI-RS resource carries at most 32 ports, which is the
standard's limit, so a 64-element array is exposed to the phone as 32 virtual ports. The thesis works
with the full 64-element channel instead. That is the usual idealization in the CSI-feedback literature
and it changes no conclusion about compression, but a deployment would either restrict the model to 32
ports or measure the array in two stages.

### IV.G CSI reporting — where the thesis begins

The gNB is transmitting from 64 antennas and needs to know how to weight them. In **FDD** it cannot
measure the downlink itself, so:

1. The gNB transmits **CSI-RS** on known REs.
2. The UE estimates the downlink channel from them.
3. The UE **compresses** that estimate into a report and sends it on PUCCH or PUSCH. The report
   contains some of:
   - **CQI** — *Channel Quality Indicator*: "I could decode this modulation and code rate at 10%
     error." Effectively a quantized SINR.
   - **PMI** — *Precoding Matrix Indicator*: an index into a **codebook** — a standardized list of
     precoding matrices both sides know — saying "use approximately this beam for me".
   - **RI** — *Rank Indicator*: how many independent streams (**layers**) this channel can support.
   - **CRI** — which beam/CSI-RS resource was best.
4. The gNB combines the reports of all co-scheduled UEs and computes the actual precoder.

The codebooks come in grades: **Type I** (coarse, cheap, one beam per user) and **Type II** (a
weighted combination of several beams, far more accurate, far more feedback bits). **Enhanced Type II**
(eType-II) adds compression across frequency. The thesis's whole premise — a neural encoder in the UE
producing a compressed codeword, and a decoder in the gNB reconstructing the channel — is a proposed
replacement for this step, and eType-II is the baseline it must beat.

**Figure 10 — the CSI loop, and where a learned encoder replaces the codebook.** The upper half is
what Release 15–19 does today; the lower half is the thesis.

```mermaid
sequenceDiagram
    autonumber
    participant UE
    participant gNB

    rect rgb(240, 240, 240)
        Note over UE,gNB: standardized path — Type II codebook
        gNB-->>UE: CSI-RS
        Note over UE: estimate H, then search the codebook<br/>for the closest entry
        UE->>gNB: PMI (an index) + CQI + RI on PUCCH/PUSCH
        Note over gNB: look the index up, build W(f)
    end

    rect rgb(225, 235, 245)
        Note over UE,gNB: the thesis — learned compression [R18 study, R19 normative]
        gNB-->>UE: CSI-RS
        Note over UE: neural ENCODER compresses H<br/>into a codeword of B bits
        UE->>gNB: codeword (B bits, same feedback budget)
        Note over gNB: neural DECODER reconstructs H-hat<br/>-> RZF precoder W(f)
        Note over gNB: SAME codeword -> localization head -> UE position<br/>(the ISAC part: free, no extra signalling)
    end
```

The comparison the thesis must win is drawn by that figure: **same number of feedback bits**, better
reconstruction — and one extra output that the standardized path cannot produce at all without
separate positioning signals.

### IV.H Mobility: staying connected while moving

- The gNB configures the UE with **measurement objects** (which frequencies and cells to watch) and
  **reporting events**, each a condition with a threshold and a **hysteresis** — an extra margin that
  the neighbour must exceed, so that two cells of nearly equal strength do not keep swapping. The
  standard one is **A3**: "a neighbour cell became better than my current cell by X dB, and stayed
  that way for Y ms" (Y is the *time-to-trigger*). Both guards exist to prevent **ping-ponging**,
  bouncing back and forth between two cells.
- The measured quantities: **RSRP** (*Reference Signal Received Power* — how strong), **RSRQ**
  (*…Quality* — strength relative to total interference), **SINR**.
- When the condition fires the UE sends a **Measurement Report**. The source gNB asks the target gNB
  over **Xn**: **Handover Request** → **Handover Request Acknowledge**. The source then sends the UE
  an **RRCReconfiguration** containing `reconfigurationWithSync` — the actual handover command,
  including a preallocated preamble so the UE can access the target cell without contention.
- The UE performs RACH on the target, sends **RRCReconfigurationComplete**, and the core is told to
  switch the user-plane path (**Path Switch**) so packets now go to the new gNB. Packets in flight
  are forwarded from old to new so nothing is lost — that is why PDCP sequence numbers survive
  handover.
- **Beam management** is mobility at a smaller scale: within one cell the UE tracks which SSB or
  CSI-RS beam is strongest and reports it, and the gNB switches beams without any handover. Fast, and
  the subject of the thesis's beam-management experiment.

**Figure 11 — Xn handover.** The whole point is that the UE is never disconnected: the target cell is
prepared *before* the UE is told to move, and packets in flight are forwarded rather than dropped.

```mermaid
sequenceDiagram
    autonumber
    participant UE
    participant S as source gNB
    participant T as target gNB
    participant AMF
    participant UPF

    S-->>UE: RRCReconfiguration { measurement objects, event A3 }
    Note over UE: measures RSRP/RSRQ of neighbours continuously
    Note over UE: neighbour exceeds serving cell by X dB<br/>for Y ms (hysteresis + time-to-trigger)
    UE->>S: MeasurementReport
    Note over S: decides to hand over
    S->>T: Xn Handover Request { UE context, bearers, security }
    Note over T: admission control — can I serve this UE?
    T-->>S: Xn Handover Request Acknowledge { preallocated preamble }
    S-->>UE: RRCReconfiguration with reconfigurationWithSync = the handover command
    S->>T: SN Status Transfer + forward buffered packets
    Note over UE: detach from source, apply new configuration
    UE->>T: RACH using the preallocated preamble (contention-free)
    UE->>T: RRCReconfigurationComplete
    Note over UE,T: radio link is now on the target
    T->>AMF: NGAP Path Switch Request
    AMF->>UPF: switch the downlink tunnel to the target gNB
    UPF-->>T: downlink packets now arrive here
    AMF-->>T: Path Switch Request Acknowledge
    T->>S: Xn UE Context Release
```

**Lower-layer triggered mobility (LTM) [R18/R19].** The flow above costs tens of milliseconds,
because it runs through RRC. In LTM the target cells are configured in advance and the actual switch
is commanded by a **MAC control element** — a small control message inside a normal data
transmission — cutting the interruption to about a millisecond. Conceptually it turns a handover into
something closer to a beam switch, which is why it matters for dense deployments.

### IV.I When nothing is happening

- **DRX** — *Discontinuous Reception*: the UE is told it need only listen during short, agreed
  windows, and may sleep in between. The single biggest factor in battery life.
- If a UE stays quiet, it is moved to **RRC_INACTIVE** or released to **RRC_IDLE**.
- **Paging** — when data arrives for an idle UE, the core knows only its **tracking area** (a group of
  cells), so all of them broadcast a page addressed to **P-RNTI** at the times DRX says that UE is
  listening. The UE wakes, runs RACH, and the connection is re-established.
- **Tracking area update** — the UE reports when it crosses into a new tracking area, so that paging
  does not have to cover the whole country.

**Figure 12 — an idle UE is woken by incoming data.** Compare the length of this flow with Figure 9:
this is why RRC_INACTIVE exists.

```mermaid
sequenceDiagram
    autonumber
    participant DN as Data Network
    participant UPF
    participant AMF
    participant gNB as every gNB in the tracking area
    participant UE

    Note over UE: RRC_IDLE — receiver off except<br/>during its paging occasions (DRX)
    DN-->>UPF: a packet arrives for this UE
    UPF->>AMF: downlink data notification
    AMF->>gNB: NGAP Paging { UE identity, paging area }
    gNB-->>UE: Paging message on PDSCH (scrambled with P-RNTI)
    Note over UE: wakes at its next paging occasion,<br/>sees its own identity
    UE->>gNB: RACH — Msg1 ... Msg4 (Figure 6)
    UE->>gNB: RRCSetupComplete { NAS Service Request }
    gNB->>AMF: NGAP Initial UE Message
    AMF-->>gNB: Initial Context Setup — restore the bearers
    gNB-->>UE: RRCReconfiguration
    Note over UE,gNB: RRC_CONNECTED again — the buffered packet is delivered
```

From **RRC_INACTIVE** the same wake-up is much shorter: the UE sends **RRCResumeRequest** and the gNB
answers **RRCResume**, because both sides kept the context — no authentication, no bearer rebuild.

### IV.J Positioning, since the thesis produces a position

Location has its own vertical path through the system. The **LMF** in the core orchestrates it,
speaking **LPP** (*LTE Positioning Protocol*, reused in 5G) to the UE and **NRPPa** to the gNB. The
methods:

- **DL-TDOA** — the UE measures arrival-time *differences* of **PRS** (*Positioning Reference Signal*)
  from several gNBs; each difference defines a hyperbola, and their intersection is the position.
- **UL-TDOA** — the same in reverse, with several gNBs measuring the UE's **SRS**.
- **Multi-RTT** — both ends measure round-trip time to several gNBs, giving true ranges rather than
  differences. More robust, because it does not require the gNBs' clocks to be perfectly synchronized.
- **DL-AoD / UL-AoA** — angle-based, using the array's ability to tell direction.
- **E-CID** — crude: cell identity plus signal strength and timing advance.

All of these are the "classical baseline" the thesis compares against. The thesis's own approach —
inferring position directly from the CSI feedback codeword — corresponds to what 3GPP calls **direct
AI/ML positioning** (*AI/ML* = artificial intelligence / machine learning; "direct" meaning the model
outputs the coordinates itself rather than producing an improved measurement for a classical solver),
and in the architecture it would sit either in the UE or, more likely for a network-side model, at
the LMF. Getting position out of a signal the network already receives, rather than out of dedicated
positioning transmissions, is what the thesis calls **ISAC** — *Integrated Sensing and
Communication*: one waveform serving both purposes.

**Figure 13 — a positioning session, and the shortcut the thesis proposes.** Count the messages in
the upper block: that is the overhead the ISAC argument is claiming back.

```mermaid
sequenceDiagram
    autonumber
    participant UE
    participant gNB
    participant AMF
    participant LMF

    Note over LMF: triggered by an emergency call, an app,<br/>or the network itself
    LMF->>AMF: request location of this UE
    AMF->>LMF: location request forwarded
    LMF->>gNB: NRPPa — request positioning capabilities and PRS configuration
    gNB-->>LMF: PRS configuration of this cell and its neighbours
    LMF-->>UE: LPP Request Capabilities
    UE->>LMF: LPP Provide Capabilities
    LMF-->>UE: LPP Provide Assistance Data { where the PRS of each gNB are }
    LMF-->>UE: LPP Request Location Information
    loop over several gNBs
        gNB-->>UE: PRS transmissions
        Note over UE: measure arrival times (DL-TDOA),<br/>angles (DL-AoD), or round trip (Multi-RTT)
    end
    UE->>LMF: LPP Provide Location Information { measurements }
    Note over LMF: solve the geometry -> position estimate
    LMF-->>AMF: location report

    rect rgb(225, 235, 245)
        Note over UE,gNB: the thesis's alternative
        gNB-->>UE: CSI-RS (already being sent for Figure 10)
        UE->>gNB: CSI codeword (already being sent for Figure 10)
        Note over gNB: localization head reads the SAME codeword<br/>-> position, with no PRS, no LPP exchange,<br/>no extra spectrum
    end
```

### IV.K What the later releases added (and which of it touches this thesis)

Everything above is the Release 15 skeleton, which has not changed. 5G-Advanced — the informal name
for Release 18 onwards — added capability on top of it. The items that matter here:

| Release | Addition | Why it matters to this thesis |
|---|---|---|
| **R16** | 2-step RACH; NR positioning introduced (DL-TDOA, UL-TDOA, Multi-RTT, DL-AoD, UL-AoA); URLLC enhancements; integrated access and backhaul | Created the positioning framework of §IV.J — the classical baseline the thesis compares against. |
| **R17** | Positioning accuracy down to the decimetre range; RedCap (reduced-capability devices); Small Data Transmission; coverage enhancements; FR2 extension to 71 GHz | The accuracy targets the thesis quotes (`38.857`) come from this line of work. |
| **R18** | **AI/ML for the air interface — study item** covering exactly three use cases: **CSI feedback compression**, **beam management**, **positioning accuracy**; network energy saving; lower-layer triggered mobility; duplex evolution | This is the thesis's home. Its three use cases are, one for one, the thesis's three contributions. Documented in **TR 38.843**, which you have locally. |
| **R19** | Normative work on the AI/ML features studied in R18 (life-cycle management, model identification, two-sided model handling for CSI); ambient IoT; ISAC **study** (TR 22.837 requirements, channel-model work); further positioning and MIMO evolution | Turns "can a neural CSI encoder work" into "how would two vendors ever deploy a two-sided model" — the practical objection the thesis should acknowledge. The ISAC study is the standards home of the sensing half. |
| **R20** | First 6G study cycle alongside continued 5G-Advanced maintenance | Beyond scope; relevant only as the direction of travel. |

The one structural point worth carrying away: a **two-sided model** — encoder in the UE, decoder in
the gNB, trained together — is unlike anything 3GPP standardized before, because it requires two
different manufacturers' products to share a learned representation. That is why Release 19's work is
as much about *how* to specify such a model (dataset delivery, model identification, versioning,
performance monitoring, fallback to Type-II when the model fails) as about the compression itself.
The thesis produces exactly such a model, and the honest framing of its contribution is "the
algorithm side of a problem whose deployment side is still open".

---

## Part V — One packet, all the way down

Putting Parts III and IV together, here is the actual path of one piece of user data, downlink,
ending exactly where the thesis's Figure 1 begins.

1. **A server sends an IP packet** to your address. It reaches the **UPF**, which recognizes the
   address as belonging to a PDU session.
2. The UPF wraps it in a **GTP-U** tunnel header and sends it over **N3** to the gNB serving you.
3. In the gNB, **SDAP** reads the QoS marking and places the packet on the right **DRB**.
4. **PDCP** numbers it, compresses the IP header, and **encrypts** it.
5. **RLC** buffers it. It will be cut to whatever size the scheduler grants.
6. **MAC** — this slot, the scheduler decides you get 50 RBs with 16-QAM at code rate 0.6. MAC pulls
   exactly that many bits from RLC (across all your bearers), builds one **transport block**, and
   picks a HARQ process.
7. **PHY, bit processing:** add a **CRC** (*Cyclic Redundancy Check*, error-detection bits); split
   into code blocks; encode each with **LDPC** (*Low-Density Parity-Check*, the data code — control
   messages use **Polar** codes instead); **rate-match** the output to exactly the number of bits the
   allocation holds; **scramble** with a sequence derived from your C-RNTI so neighbouring cells do
   not interfere systematically.
8. **PHY, symbol processing:** **QAM-map** those bits — 4 bits → one 16-QAM point — producing exactly
   one symbol per allocated data RE. **Layer-map** them onto the RI layers.
9. **Precode:** at each subcarrier, mix the co-scheduled users'/layers' symbols into 64 antenna values
   with `W(f)`. ← **The thesis's chain starts here.**
10. **Map to the resource grid**, inserting DM-RS, avoiding REs used by CSI-RS or control.
11. **IDFT per antenna**, add **cyclic prefix**, serialize.
12. **D/A conversion**, **up-conversion** to 3.5 GHz, amplification, and out of the 64 antenna elements.
13. In the UE the whole sequence runs in reverse, and the packet, decrypted and reassembled, is handed
    to the app.

The thesis concerns steps 9–12 and the feedback loop that supplies `Ŵ` — but every other step is
happening around it, and several of them (the MCS in step 6, the number of layers in step 8) are
*chosen on the basis of the CSI the thesis is trying to improve*. That is the practical argument for
why reconstruction quality matters: it does not only change the beam, it changes how much data the
scheduler dares to send.

---

## Part VI — Where this thesis sits in that picture

| System element | The thesis's relationship to it |
|---|---|
| **CSI-RS + UE channel estimation** | Assumed ideal. The thesis starts from the estimated channel `H`, generated by ray tracing rather than measured. |
| **CSI report (PMI/CQI, Type-II codebook)** | **Replaced.** The neural encoder's codeword takes the place of the codebook index; eType-II is the baseline. |
| **PUCCH/PUSCH feedback capacity** | The bit budget the codeword must fit into — the overhead axis of the Pareto study. |
| **gNB precoder computation** | Kept, in the form of RZF applied to the reconstructed channel. |
| **PDSCH throughput** | The end metric: the sum rate the reconstruction supports. |
| **LMF / LPP positioning** | **Duplicated for free.** The localization head produces the position that would otherwise require PRS, extra measurements and a separate protocol exchange — which is the ISAC argument. |
| **Beam management** | The downstream user of the position: knowing where the UE is removes most of the beam-sweep overhead. |
| **HARQ, RLC, PDCP, the core** | Out of scope entirely; assumed to work. |

The honest framing: the thesis modifies **one report and one inference step** inside an enormous
machine, and the reason that is worth a thesis is that the report in question — accurate downlink CSI
in FDD — is the single thing standing between a 64-antenna array and its theoretical capacity, and
the inference in question comes at no extra spectrum cost.

---

## Glossary

Every acronym used above, in alphabetical order.

| Term | Expansion | One-line meaning |
|---|---|---|
| **5GC** | 5G Core | The non-radio half of the network: identity, sessions, policy. |
| **5G-AKA** | Authentication and Key Agreement | The mutual-authentication procedure between SIM and network. |
| **5G-GUTI** | Globally Unique Temporary Identity | A temporary identity used instead of the permanent one. |
| **5QI** | 5G QoS Identifier | Standardized number encoding a delay/loss/rate promise. |
| **ACK / NACK** | Acknowledgement / Negative ack. | "Received correctly" / "failed, retransmit". |
| **AMF** | Access and Mobility Management Function | The UE's control-plane contact point in the core. |
| **ARQ** | Automatic Repeat reQuest | Retransmission of lost blocks (RLC layer). |
| **AS** | Access Stratum | Everything concerning the UE↔gNB radio link. |
| **AUSF** | Authentication Server Function | Runs the authentication challenge. |
| **BWP** | Bandwidth Part | The slice of the carrier a given UE operates in. |
| **C-RNTI** | Cell RNTI | The identifier of one connected UE in one cell. |
| **CCE / REG** | Control Channel Element / Resource Element Group | The building blocks of a PDCCH: a REG is one RB in one symbol, a CCE is 6 REGs. |
| **CORESET** | Control Resource Set | Where in the grid a UE looks for control messages. |
| **CQI** | Channel Quality Indicator | Quantized "what modulation and rate can I decode". |
| **CRC** | Cyclic Redundancy Check | Error-detection bits appended before coding. |
| **CRI** | CSI-RS Resource Indicator | Which beam/resource the UE found best. |
| **COUNT / HFN** | — / Hyper Frame Number | PDCP's 32-bit ciphering counter: the hyper frame number followed by the sequence number. |
| **CSI** | Channel State Information | Knowledge of the channel; the subject of the thesis. |
| **CSI-RS** | CSI Reference Signal | The downlink pilot used to measure the channel. |
| **CU / DU / RU** | Central / Distributed / Radio Unit | The three physical parts of a split base station. |
| **DCI** | Downlink Control Information | The scheduling grant carried on PDCCH. |
| **DL / UL** | Downlink / Uplink | Network→UE / UE→network. |
| **DL-TDOA / UL-TDOA** | (Up/Down)link Time Difference of Arrival | Position from arrival-time differences across several gNBs. |
| **DL-AoD / UL-AoA** | Angle of Departure / Arrival | Position from direction rather than timing. |
| **DTCH / CCCH / DL-SCH / PCH** | — | Examples of logical and transport channel names (§II.4). |
| **DM-RS** | Demodulation Reference Signal | Pilot sent through the precoder, for coherent detection. |
| **DN** | Data Network | The internet or a private network beyond the core. |
| **DRB** | Data Radio Bearer | A radio pipe with agreed quality properties. |
| **DRX** | Discontinuous Reception | Scheduled sleep, to save battery. |
| **eCPRI** | enhanced Common Public Radio Interface | The protocol on the DU↔RU fronthaul link. |
| **FDD / TDD** | Frequency / Time Division Duplex | UL and DL separated in frequency / in time. |
| **FR1 / FR2** | Frequency Range 1 / 2 | Sub-7 GHz / millimetre-wave bands. |
| **gNB** | next-generation NodeB | The 5G base station. |
| **GTP-U** | GPRS Tunnelling Protocol, User plane | Tunnels user packets between gNB and UPF. |
| **HARQ** | Hybrid ARQ | Fast retransmission with soft combining, at MAC/PHY. |
| **E-CID** | Enhanced Cell ID | Crude positioning from cell identity, signal strength and timing advance. |
| **IDFT / DFT** | (Inverse) Discrete Fourier Transform | The OFDM modulator / demodulator. |
| **IMSI** | International Mobile Subscriber Identity | The pre-5G permanent identity; replaced over the air by SUCI. |
| **ISAC** | Integrated Sensing and Communication | One waveform used for both data and sensing/positioning. |
| **LDPC / Polar** | — | The error-correcting codes for data / control. |
| **LCID** | Logical Channel ID | The 6-bit tag in a MAC subheader saying which logical channel or control element follows it. |
| **LMF** | Location Management Function | The core function that computes UE position. |
| **LPP / NRPPa** | LTE Positioning Protocol / NR Positioning Protocol A | Positioning signalling to the UE / to the gNB. |
| **LTM** | Lower-layer Triggered Mobility | Rel-18/19 fast cell switch commanded by MAC instead of RRC. |
| **MAC** | Medium Access Control | Scheduling, multiplexing, HARQ. |
| **MAC CE** | MAC Control Element | A short control message carried inside an ordinary data transmission. |
| **MAC-I** | Message Authentication Code for Integrity | The 32-bit tag proving a PDCP PDU was not altered in transit. |
| **MCS** | Modulation and Coding Scheme | Index selecting modulation order and code rate together. |
| **MIB / SIB** | Master / System Information Block | The cell's broadcast configuration. |
| **MIMO** | Multiple Input, Multiple Output | Many antennas at both ends; "massive" = tens to hundreds at the gNB. |
| **Multi-RTT** | Multiple Round-Trip Time | Positioning from true ranges to several gNBs. |
| **NAS** | Non-Access Stratum | UE↔core signalling, relayed transparently by the gNB. |
| **NF** | Network Function | One program in the core with one job. |
| **NR user plane protocol** | — | The CU↔DU flow-control frames on F1-U (TS 38.425). Its sequence number is called the NR-U SN — unrelated to NR-Unlicensed. |
| **NSSF** | Network Slice Selection Function | Chooses which network slice serves the UE. |
| **OFDM** | Orthogonal Frequency Division Multiplexing | The waveform: thousands of narrow, mutually orthogonal tones. |
| **numerology (μ)** | — | The subcarrier-spacing family: Δf = 15·2^μ kHz. |
| **PBCH / PDCCH / PDSCH** | Physical Broadcast / Downlink Control / Downlink Shared Channel | Broadcast / control / data, downlink. |
| **PCF** | Policy Control Function | Rules, quotas, charging. |
| **PCI** | Physical Cell Identity | The cell's number as seen on the air. |
| **PDCP** | Packet Data Convergence Protocol | Ciphering, sequence numbers, header compression. |
| **PDU / SDU** | Protocol / Service Data Unit | What a layer outputs / receives. |
| **PDU session** | — | The end-to-end data pipe from UE to data network. |
| **PLMN** | Public Land Mobile Network | The operator's identity code. |
| **PMI / RI** | Precoding Matrix / Rank Indicator | Which codebook beam / how many layers. |
| **PRACH** | Physical Random Access Channel | Where the UE's first "hello" is sent. |
| **PRS** | Positioning Reference Signal | Downlink pilot dedicated to positioning. |
| **PT-RS / TRS** | Phase-Tracking / Tracking Reference Signal | Fine phase and time/frequency tracking. |
| **PUCCH / PUSCH** | Physical Uplink Control / Shared Channel | Uplink control (incl. CSI) / uplink data. |
| **QAM** | Quadrature Amplitude Modulation | Bits encoded as a point in the complex plane; 16-QAM = 4 bits per symbol. |
| **QFI / QoS** | QoS Flow Identifier / Quality of Service | The flow's label / the service promise itself. |
| **RACH** | Random Access Channel (procedure) | How a UE gets its first uplink permission and timing. |
| **RAN** | Radio Access Network | The base stations. |
| **RAR** | Random Access Response | Msg2: timing advance, grant, temporary identity. |
| **RB / RE** | Resource Block / Element | 12 subcarriers / one subcarrier × one symbol. |
| **RLC** | Radio Link Control | Segmentation and retransmission. |
| **RNTI** | Radio Network Temporary Identifier | Says whom a control message is for. Variants: **C-RNTI** (one connected UE), **SI-RNTI** (system info), **P-RNTI** (paging), **RA-RNTI** / **TC-RNTI** (random access). |
| **ROHC** | Robust Header Compression | Squeezes repetitive IP/UDP/RTP headers down to a few bytes, inside PDCP. |
| **RRC** | Radio Resource Control | The UE↔gNB control conversation. |
| **RSRP / RSRQ / SINR** | Reference Signal Received Power / Quality / Signal-to-Interference-plus-Noise Ratio | The measurement quantities behind handover. |
| **RZF** | Regularized Zero Forcing | The precoder used in the thesis. |
| **NGAP** | NG Application Protocol | The gNB↔AMF message set on N2. |
| **RedCap** | Reduced Capability | Rel-17 device class: cheaper, narrower, longer battery. |
| **SCS** | Subcarrier Spacing | Δf; 30 kHz here. |
| **SCTP** | Stream Control Transmission Protocol | The transport carrying signalling between gNB and core. |
| **SDT** | Small Data Transmission | Rel-17: send a short packet from RRC_INACTIVE without full setup. |
| **SDAP** | Service Data Adaptation Protocol | Maps QoS flows onto radio bearers. |
| **SFN** | System Frame Number | The 10 ms frame counter, 0–1023. |
| **SIM / USIM** | (Universal) Subscriber Identity Module | The card holding the permanent secret key. |
| **SMF** | Session Management Function | Sets up PDU sessions, assigns IP addresses. |
| **SRS** | Sounding Reference Signal | Uplink pilot the gNB measures. |
| **SSB** | Synchronization Signal Block | PSS + SSS + PBCH; how a UE finds a cell. |
| **SUPI / SUCI** | Subscription Permanent / Concealed Identifier | The permanent identity / its encrypted form. |
| **TA** | Timing Advance | How early a UE must transmit to arrive aligned. |
| **SI / SO** | Segmentation Info / Segment Offset | The RLC header fields saying that a PDU is a piece of a larger SDU, and where the piece starts. |
| **TB** | Transport Block | The bits sent to one UE in one slot. |
| **TEID** | Tunnel Endpoint Identifier | The number in a GTP-U header saying which tunnel — hence which UE and bearer — a packet belongs to. |
| **UDM** | Unified Data Management | The subscriber database. |
| **UE** | User Equipment | The device. |
| **UPF** | User Plane Function | The gateway user packets actually flow through. |
| **Uu / N2 / N3 / N4 / Xn** | — | Radio / gNB↔AMF / gNB↔UPF / SMF↔UPF / gNB↔gNB interfaces. |
