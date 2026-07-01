"""Print the current generation progress/ETA from a dataset's progress.json.

Usage: python gen_progress.py [data_dir]
Default data_dir = data/rt_munich_64ant_100000ue
"""
import os
import sys
import json
import time

data_dir = sys.argv[1] if len(sys.argv) > 1 else "data/rt_munich_64ant_100000ue"
path = os.path.join(data_dir, "progress.json")

if not os.path.exists(path):
    print(f"no progress.json in {data_dir} (generation may not have started yet)")
    sys.exit(0)

with open(path) as f:
    p = json.load(f)


def hms(s):
    s = max(0, int(s)); h, r = divmod(s, 3600); m, sec = divmod(r, 60)
    return f"{h}h{m:02d}m{sec:02d}s"


frac = p.get("frac", 0.0)
bar = "#" * int(30 * frac) + "-" * (30 - int(30 * frac))
done_flag = p.get("done_flag", False)
eta = p.get("eta_s")

# Staleness: how long since the writer last updated (detects a dead run).
age = None
try:
    age = time.time() - os.path.getmtime(path)
except OSError:
    pass

print(f"[{bar}] {frac*100:.1f}%  {p.get('done')}/{p.get('total')} UE  "
      f"({p.get('shards')} shards)")
print(f"elapsed {hms(p.get('elapsed_s', 0))}  |  "
      f"ETA {'DONE' if done_flag else (hms(eta) if eta else '...')}  |  "
      f"rate {p.get('rate_ue_per_s', 0):.2f} UE/s")
print(f"last update: {p.get('updated')}"
      + (f"  ({age:.0f}s ago)" if age is not None else ""))
if not done_flag and age is not None and age > 600:
    print("WARNING: progress.json is >10 min stale -- the generation may have died.")
