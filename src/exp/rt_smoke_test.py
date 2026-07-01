"""Sionna 2.0.1 RT smoke test (implementation-order step 1).

Goal: prove the RT environment + API work end-to-end BEFORE building the real
data-generation module (`sionna_rt_gen.py`). This script:

  1. Loads the Munich scene and configures the gNB 8x8 UPA (64 ports) + omni UE.
  2. Places a handful of UEs as Receivers and runs ONE PathSolver call.
  3. Extracts the CFR via paths.cfr(out_type="numpy") and asserts shape
     (num_rx, 64, N_SUB).
  4. Sanity-checks a LOS UE: first-path delay from cir() vs geometric ||gnb-ue||/c.

Run inside the `venv` env (sionna 2.0.1). Cell-style (#%%) like the rest of the repo.
"""
#%% Imports & config
import numpy as np
import sionna
from sionna.rt import (load_scene, PlanarArray, Transmitter, Receiver,
                       PathSolver, subcarrier_frequencies)

FC = 3.5e9               # FDD DL carrier
N_TX_ROWS = 8
N_TX_COLS = 8            # -> 64 ports, single-pol V
N_SUB = 240              # smoke-test subcarrier count (20 PRBs x 12)
SUBCARRIER_SPACING = 30e3
GNB_POS = [8.5, 21, 27]  # rooftop -> macro NLOS (Sionna Introduction tutorial)
UE_HEIGHT = 1.5
SEED = 40
C = 299792458.0          # speed of light [m/s]

print(f"sionna {sionna.__version__}")

#%% Build scene + arrays
scene = load_scene(sionna.rt.scene.munich, merge_shapes=True)
scene.frequency = FC

# gNB = transmitter (downlink). 8x8 UPA, single-pol V -> exactly 64 ports.
scene.tx_array = PlanarArray(num_rows=N_TX_ROWS, num_cols=N_TX_COLS,
                             vertical_spacing=0.5, horizontal_spacing=0.5,
                             pattern="tr38901", polarization="V")
# UE = receiver, single omni antenna (n_rx = 1).
scene.rx_array = PlanarArray(num_rows=1, num_cols=1,
                             vertical_spacing=0.5, horizontal_spacing=0.5,
                             pattern="iso", polarization="V")

gnb = Transmitter("gnb", position=GNB_POS)
scene.add(gnb)

# Report scene extents (useful later for UE position sampling).
try:
    print(f"scene.center={np.array(scene.center)}  scene.size={np.array(scene.size)}")
except Exception as e:
    print(f"(scene extents unavailable: {e})")

solver = PathSolver()
freqs = subcarrier_frequencies(num_subcarriers=N_SUB,
                               subcarrier_spacing=SUBCARRIER_SPACING)

#%% Place a few UEs and ray trace (single PathSolver call handles all receivers)
# Hand-picked positions near the tutorial RX; a mix of likely LOS/NLOS.
ue_xy = np.array([
    [45.0,  90.0],
    [60.0,  40.0],
    [-30.0, 50.0],
    [20.0, -40.0],
], dtype=np.float32)

rx_names = []
for i, (x, y) in enumerate(ue_xy):
    scene.add(Receiver(f"rx{i}", position=[float(x), float(y), UE_HEIGHT]))
    rx_names.append(f"rx{i}")

paths = solver(scene, max_depth=5, los=True,
               specular_reflection=True, diffuse_reflection=True,
               refraction=True, synthetic_array=True, seed=SEED)

#%% Extract CFR and assert shape
h = paths.cfr(frequencies=freqs, normalize=True,
              normalize_delays=True, out_type="numpy")
print(f"raw cfr shape: {h.shape}")   # expect (num_rx, 1, num_tx=1, 64, num_time=1, N_SUB)
h = h[:, 0, 0, :, 0, :]               # -> (num_rx, 64, N_SUB)
print(f"squeezed cfr shape: {h.shape}  dtype={h.dtype}")

assert h.shape == (len(ue_xy), N_TX_ROWS * N_TX_COLS, N_SUB), \
    f"unexpected CFR shape {h.shape}"

# Per-UE power: zero power => no valid path (e.g. inside a building) -> would be dropped.
powers = np.sum(np.abs(h) ** 2, axis=(1, 2))
for i, p in enumerate(powers):
    print(f"  rx{i} @ {ue_xy[i]}: CFR power = {p:.3e}  ({'has paths' if p > 0 else 'EMPTY'})")

#%% Sionna sanity: LOS first-path delay vs geometric distance/c
# normalize_delays=False so absolute delays are preserved for the geometric check.
a, tau = paths.cir(normalize_delays=False, out_type="numpy")
print(f"\ncir a shape: {a.shape}   tau shape: {tau.shape}")

gnb_xyz = np.array(GNB_POS, dtype=np.float64)
for i, (x, y) in enumerate(ue_xy):
    ue_xyz = np.array([x, y, UE_HEIGHT], dtype=np.float64)
    geo_delay = np.linalg.norm(gnb_xyz - ue_xyz) / C
    tau_i = np.asarray(tau[i]).ravel()
    tau_i = tau_i[np.isfinite(tau_i) & (tau_i > 0)]
    if tau_i.size:
        first_delay = tau_i.min()
        print(f"  rx{i}: first-path delay={first_delay*1e9:7.2f} ns  "
              f"geometric ||gnb-ue||/c={geo_delay*1e9:7.2f} ns  "
              f"(>= geometric is expected; equal => LOS)")
    else:
        print(f"  rx{i}: no finite delays (likely no paths / NLOS-blocked)")

print("\nSMOKE TEST PASSED" if (powers > 0).any() else "\nNO UE HAD PATHS - check positions")
