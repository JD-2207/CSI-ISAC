"""One-shot watcher: wait for the GPU to go idle, then run the staged-training
comparison on the los15 100k set. Started in the background by the assistant so the
3-way A/B (loc_only vs joint_single vs joint_staged) runs as soon as the current
exp_los_compare 100k job releases the GPU -- no babysitting needed.

Polls nvidia-smi; when used memory stays below FREE_MIB for STABLE consecutive
checks, launches exp/exp_staged_compare.py. All output is appended to
results/staged_compare/launcher.log.
"""
import os
import time
import subprocess
import datetime

PY = r"C:\Users\Fernando\miniforge3\envs\venv\python.exe"
SRC = r"C:\Users\Fernando\Documents\CSI\StochasticRTcomparison\src"
DATA = "data/rt_munich_64ant_100000ue_los15"
LOG_DIR = os.path.join(SRC, "results", "staged_compare")
LOG = os.path.join(LOG_DIR, "launcher.log")
FREE_MIB = 800          # GPU considered idle below this
STABLE = 3              # consecutive idle readings required
POLL_S = 90


def log(msg):
    os.makedirs(LOG_DIR, exist_ok=True)
    line = f"[{datetime.datetime.now():%Y-%m-%d %H:%M:%S}] {msg}"
    with open(LOG, "a") as f:
        f.write(line + "\n")
    print(line, flush=True)


def gpu_used_mib():
    out = subprocess.run(
        ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
        capture_output=True, text=True, timeout=30)
    return int(out.stdout.strip().splitlines()[0])


def main():
    log(f"watcher started; waiting for GPU < {FREE_MIB} MiB x{STABLE} (poll {POLL_S}s)")
    idle = 0
    while idle < STABLE:
        try:
            used = gpu_used_mib()
        except Exception as e:
            used = 1 << 20
            log(f"nvidia-smi read failed ({e}); treating as busy")
        idle = idle + 1 if used < FREE_MIB else 0
        if used >= FREE_MIB:
            log(f"GPU busy ({used} MiB); idle streak reset")
        else:
            log(f"GPU idle ({used} MiB); streak {idle}/{STABLE}")
        if idle < STABLE:
            time.sleep(POLL_S)

    log("GPU free -> launching exp_staged_compare on " + DATA)
    with open(LOG, "a") as lf:
        rc = subprocess.run(
            [PY, "exp/exp_staged_compare.py", "--data_dir", DATA],
            cwd=SRC, stdout=lf, stderr=subprocess.STDOUT).returncode
    log(f"exp_staged_compare finished (exit {rc})")


if __name__ == "__main__":
    main()
