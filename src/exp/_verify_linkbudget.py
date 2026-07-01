"""Verification #2: is the RT per-UE channel-gain / SNR spread physically consistent
with a 3GPP TR 38.901 UMa link budget? (sanity check, not a calibration -- the RT is
site-specific Munich, and the stored gain includes 64-elem array gain + n_taps
truncation, so we check the gain-vs-distance SLOPE, the LOS/NLOS gap, and the SNR
dynamic range, NOT the absolute dBm level.)
"""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from data_feed import load_rt_shards

DATA = "data/rt_munich_64ant_10000ue_los15"
H, xy, los, indoor, meta = load_rt_shards(DATA)
fc = float(meta["fc"]); fc_ghz = fc / 1e9
gnb = np.asarray(meta["gnb_pos"], float)             # (x,y,z=27)
ue_z = 1.5

# channel power gain (dB): ||H||_F^2, normalize_cfr=False keeps true path gain
fro = np.linalg.norm(H.reshape(H.shape[0], -1), axis=1)
gain_db = 20 * np.log10(fro + 1e-30)                 # = 10 log10 ||H||^2

# 3D gNB->UE distance
d3d = np.sqrt((xy[:, 0] - gnb[0])**2 + (xy[:, 1] - gnb[1])**2 + (ue_z - gnb[2])**2)
logd = np.log10(d3d)

# TR 38.901 UMa path loss at fc (dB), d in m
def uma_los(d):
    return 28.0 + 22.0 * np.log10(d) + 20.0 * np.log10(fc_ghz)
def uma_nlos(d):
    pl_n = 13.54 + 39.08 * np.log10(d) + 20.0 * np.log10(fc_ghz) - 0.6 * (ue_z - 1.5)
    return np.maximum(uma_los(d), pl_n)

print(f"data={DATA}  N={len(H)}  fc={fc_ghz:.2f} GHz  gNB={gnb}  LOS frac={los.mean():.3f}")
print(f"channel gain (dB): p10={np.percentile(gain_db,10):.1f} med={np.median(gain_db):.1f} "
      f"p90={np.percentile(gain_db,90):.1f}  range={gain_db.max()-gain_db.min():.1f} dB")
print(f"distance (m): p10={np.percentile(d3d,10):.0f} med={np.median(d3d):.0f} p90={np.percentile(d3d,90):.0f}")

# slope of gain vs log10(d), per LOS/NLOS  (UMa: gain ~ -PL => slope ~ -22 LOS / -39 NLOS dB/decade)
for tag, m in [("LOS", los), ("NLOS", ~los)]:
    if m.sum() < 20:
        print(f"  {tag}: n={m.sum()} (too few)"); continue
    a, b = np.polyfit(logd[m], gain_db[m], 1)
    uma_slope = -22.0 if tag == "LOS" else -39.08
    print(f"  {tag}: n={m.sum():5d} | gain-vs-log10(d) slope = {a:7.1f} dB/decade "
          f"(UMa PL exponent => {uma_slope:.1f}) | median gain {np.median(gain_db[m]):.1f} dB")

los_gap = np.median(gain_db[los]) - np.median(gain_db[~los]) if los.sum() > 20 else float('nan')
print(f"LOS-minus-NLOS median gain gap = {los_gap:.1f} dB  (UMa typical 10-25 dB)")

# implied SNR under the median anchor (median UE -> 10 dB), clip [-10,40]
offset = 10.0 - np.median(gain_db)
snr = np.clip(offset + gain_db, -10, 40)
print(f"\nmedian-anchor SNR (median->10 dB): p10={np.percentile(snr,10):.1f} "
      f"med={np.median(snr):.1f} p90={np.percentile(snr,90):.1f} "
      f"| clipped@-10: {(offset+gain_db < -10).mean()*100:.1f}%  @40: {(offset+gain_db > 40).mean()*100:.1f}%")

# physical anchor cross-check: thermal noise floor + a nominal EIRP
BW = float(meta["bandwidth"]); NF = 7.0
nfloor = -174 + 10*np.log10(BW) + NF
print(f"\nthermal noise floor = -174 + 10log10({BW:.0f}) + {NF:.0f} = {nfloor:.1f} dBm")
print(f"(median-anchor implies P_tx-Nfloor = {-(np.median(gain_db))+10:.1f} dB "
      f"=> for Nfloor={nfloor:.1f} dBm, P_tx-equiv EIRP ~ {nfloor + (-(np.median(gain_db))+10):.1f} dBm)")
