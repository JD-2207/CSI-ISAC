"""Minimal no-poll sequential runner for the cheap-wins chain (GPU already free).

Replaces the earlier polling orchestrator (which had a 10h wait-timeout that
skipped the headline when the user's lambda sweep overran). The GPU is free when
this is launched, so it just runs the jobs back-to-back -- no GPU polling, no wait
timeout. Configs use the loc-priority operating point the lambda sweep identified
(fixed weighting, lambda_rec=0.001, single-step joint -- staged was REJECTED), so
the #1/#5 loc levers stack on the best joint-loc base (4.8 m), not the weaker
uncertainty default.

  1. self_aided_train   -- #1 GPS-free self-aided ISAC (NLL forced) @ loc-priority
  2. self_aided_diag    -- refinement + sigma-calibration figures (needs #1 ckpt)
  3. baseline_joint_nll -- same point, NLL, NO self_aided = closed-loop A/B
  4. overhead_pareto    -- #4 feedback-overhead Pareto (code_bits sweep)

status -> results/auto/status.json ; per-job logs -> results/auto/<name>.log
"""
import os
import json
import time
import subprocess
import datetime

PY = r"C:\Users\Fernando\miniforge3\envs\venv\python.exe"
SRC = r"C:\Users\Fernando\Documents\CSI\StochasticRTcomparison\src"
DATA = "data/rt_munich_64ant_100000ue_los15"
AUTO = os.path.join(SRC, "results", "auto")
CKPT = os.path.join(SRC, "checkpoint", "auto")
STATUS = os.path.join(AUTO, "status.json")
LOG = os.path.join(AUTO, "run_chain.log")

SA_CKPT = os.path.join(CKPT, "self_aided_100k_los15.pt")
BASE_CKPT = os.path.join(CKPT, "joint_nll_100k_los15.pt")

# loc-priority operating point from the lambda sweep (single-step joint, fixed lambda)
COMMON = ["--data_dir", DATA, "--task", "joint", "--backbone", "csinet",
          "--encoded_dim", "256", "--epochs", "80", "--batch_size", "512",
          "--weighting", "fixed", "--lambda_rec", "0.001"]

JOBS = [
    dict(name="self_aided_train", needs=None, produces=SA_CKPT,
         cmd=[PY, "multitask_train.py", "--self_aided", *COMMON, "--save_path", SA_CKPT]),
    dict(name="self_aided_diag", needs="self_aided_train", produces=None,
         cmd=[PY, "exp/diag_self_aided.py", "--ckpt", SA_CKPT, "--data_dir", DATA,
              "--out_dir", os.path.join(AUTO, "self_aided")]),
    dict(name="baseline_joint_nll", needs=None, produces=BASE_CKPT,
         cmd=[PY, "multitask_train.py", "--loc_loss", "nll", *COMMON,
              "--save_path", BASE_CKPT]),
    dict(name="overhead_pareto", needs=None, produces=None,
         cmd=[PY, "exp/exp_overhead_pareto.py", "--data_dir", DATA, "--encoded_dims",
              "256", "--code_bits", "2,3,4,6", "--epochs", "60", "--backbone", "csinet",
              "--out_dir", os.path.join(AUTO, "overhead_pareto")]),
]


def log(msg):
    os.makedirs(AUTO, exist_ok=True)
    line = f"[{datetime.datetime.now():%Y-%m-%d %H:%M:%S}] {msg}"
    with open(LOG, "a") as f:
        f.write(line + "\n")
    print(line, flush=True)


def write_status(state):
    state["updated"] = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with open(STATUS, "w") as f:
        json.dump(state, f, indent=2)


def main():
    os.makedirs(AUTO, exist_ok=True)
    os.makedirs(CKPT, exist_ok=True)
    state = {"started": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
             "operating_point": "single-step joint, weighting=fixed lambda_rec=0.001 (loc-priority)",
             "jobs": [dict(name=j["name"], status="pending", exit=None,
                           start=None, end=None) for j in JOBS]}
    write_status(state)
    log(f"run_chain up; {len(JOBS)} jobs on {DATA} @ loc-priority (fixed lambda_rec=0.001)")

    done_ok = set()
    for i, job in enumerate(JOBS):
        st = state["jobs"][i]
        if job["needs"] and job["needs"] not in done_ok:
            st["status"] = "skipped (dep failed)"
            log(f"[{job['name']}] SKIP -- dependency '{job['needs']}' did not succeed")
            write_status(state)
            continue
        st["status"] = "running"
        st["start"] = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        write_status(state)
        log(f"[{job['name']}] LAUNCH: {' '.join(job['cmd'][1:])}")
        t0 = time.time()
        with open(os.path.join(AUTO, f"{job['name']}.log"), "w") as lf:
            rc = subprocess.run(job["cmd"], cwd=SRC, stdout=lf,
                                stderr=subprocess.STDOUT).returncode
        dt = (time.time() - t0) / 60.0
        st["exit"] = rc
        st["end"] = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        ok = rc == 0 and (job["produces"] is None or os.path.exists(job["produces"]))
        if ok:
            st["status"] = "done"
            done_ok.add(job["name"])
            log(f"[{job['name']}] DONE in {dt:.1f} min (exit {rc})")
        else:
            miss = job["produces"] and not os.path.exists(job["produces"])
            st["status"] = "failed" + (" (no checkpoint)" if miss else "")
            log(f"[{job['name']}] FAILED in {dt:.1f} min (exit {rc}"
                f"{', checkpoint missing' if miss else ''}) -- see {job['name']}.log")
        write_status(state)

    state["finished"] = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    write_status(state)
    log("run_chain finished; "
        + ", ".join(f"{j['name']}={s['status']}" for j, s in zip(JOBS, state['jobs'])))


if __name__ == "__main__":
    main()
