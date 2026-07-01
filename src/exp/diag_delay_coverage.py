"""Diagnose whether higher-bandwidth (fixed n_taps=64) truncates multipath energy.

If localization degraded because the 64-tap delay window shrank with bandwidth
(192m@100MHz -> 48m@400MHz), the per-tap energy profile of the 400 MHz set should
still be substantial at the last taps (energy being cut off), while 100 MHz has
decayed. Reports per-tap mean energy + fraction of energy in the last 16 taps.
"""
import glob
import numpy as np

SETS = [("100MHz", "data/rt_munich_64ant_40000ue"),
        ("200MHz", "data/rt_munich_64ant_40000ue_200mhz"),
        ("400MHz", "data/rt_munich_64ant_40000ue_400mhz")]

print(f"{'set':<8}{'window(m)':>10}{'E[last16]/E':>13}{'E[last8]/E':>12}{'E[tap63]/E[tap0]':>18}")
for tag, d in SETS:
    shards = sorted(glob.glob(f"{d}/shard_*.npz"))[:25]
    e = np.zeros(64)
    for s in shards:
        H = np.load(s)["H"]                       # (M, 64ant, 64taps)
        e += (np.abs(H) ** 2).sum(axis=(0, 1))    # per-tap energy
    e /= e.sum() + 1e-12
    bw = {"100MHz": 100e6, "200MHz": 200e6, "400MHz": 400e6}[tag]
    window_m = 64 / bw * 3e8
    print(f"{tag:<8}{window_m:>10.0f}{e[-16:].sum():>13.4f}{e[-8:].sum():>12.4f}"
          f"{e[63]/(e[0]+1e-12):>18.4f}")
print("\nIf E[last taps] grows with bandwidth -> the window is truncating multipath "
      "energy (coverage loss), explaining why localization got worse.")
