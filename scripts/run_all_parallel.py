"""Drive run_mix_caps.py as one process per (frac, k, cap), in parallel.

The annealer is a single-threaded scalar loop -- no BLAS calls worth speaking of --
so the only way to use the 18 cores here is to give each combination its own
process.  Every child writes its own log, so stdout never interleaves.

The BLAS thread counts are pinned to 1 on purpose: without that, each child would
spawn its own OpenMP pool and N children would fight over the same cores.

Usage (from Study2_Deliverable/scripts):
    python run_all_parallel.py                 # FRACS x CASES from run_mix_caps
    python run_all_parallel.py --fracs 0.04 0.05 --jobs 12
    python run_all_parallel.py --fracs 0.06 0.08 0.10 --jobs 18
"""
from __future__ import annotations

import argparse
import os
import pathlib
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

HERE = pathlib.Path(__file__).resolve().parent
LOGS = HERE.parent / "results" / "logs"

CASES = ((2, 4), (2, 16), (2, 64), (3, 4), (3, 16), (3, 64))


def launch(job, python_exe):
    frac, k, cap = job
    LOGS.mkdir(parents=True, exist_ok=True)
    log = LOGS / f"mix{int(round(frac*100))}pct_k{k}_cap{cap}.log"

    env = dict(os.environ)
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        env[var] = "1"
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"

    t0 = time.time()
    with open(log, "w", encoding="utf-8") as fh:
        proc = subprocess.run(
            [python_exe, "-u", str(HERE / "run_mix_caps.py"),
             "--frac", repr(frac), "--k", str(k), "--cap", str(cap)],
            stdout=fh, stderr=subprocess.STDOUT, env=env, cwd=str(HERE))
    return job, proc.returncode, log, time.time() - t0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fracs", type=float, nargs="+", default=[0.04, 0.05])
    ap.add_argument("--jobs", type=int, default=None,
                    help="how many children at once (default: cpu_count - 2)")
    ap.add_argument("--python", default=sys.executable)
    a = ap.parse_args()

    jobs = [(f, k, c) for f in a.fracs for k, c in CASES]
    n_cores = os.cpu_count() or 4
    workers = a.jobs if a.jobs else max(1, min(len(jobs), n_cores - 2))

    print(f"python   : {a.python}")
    print(f"cores    : {n_cores}   workers: {workers}")
    print(f"jobs     : {len(jobs)}  ({len(a.fracs)} fracs x {len(CASES)} cases)")
    print(f"logs     : {LOGS}")
    print()

    t0 = time.time()
    done = 0
    failures = []
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(launch, j, a.python) for j in jobs]
        for fut in as_completed(futs):
            job, rc, log, dt = fut.result()
            done += 1
            frac, k, cap = job
            tag = "ok " if rc == 0 else f"FAIL({rc})"
            print(f"  [{done:>2}/{len(jobs)}] {tag} frac={frac:.0%} k={k} cap={cap:<2} "
                  f"{dt:6.1f}s  -> {log.name}", flush=True)
            if rc != 0:
                failures.append((job, log))

    print()
    print(f"wall time {time.time()-t0:.0f}s   ({len(jobs)} jobs, {workers} at a time)")
    if failures:
        print(f"\n{len(failures)} failed:")
        for job, log in failures:
            print(f"  {job}  -> {log}")
        return 1

    # summarise from the json files the children wrote
    import json
    rows = []
    for frac, k, cap in jobs:
        p = HERE.parent / "results" / f"placement_k{k}_mix{int(round(frac*100))}pct_cap{cap}_retrained.json"
        if not p.is_file():
            continue
        d = json.loads(p.read_text(encoding="utf-8"))
        rows.append((frac, k, cap, d["absorbed"], d["eligible"],
                     d["rate_of_eligible"], d["bits_saved"],
                     d["n_picked"], d["absorbed_picked"], d["mean_hop"]))

    print()
    print("=" * 104)
    print(f"{'frac':>6}{'k':>3}{'cap':>6}{'absorbed':>11}{'eligible':>11}{'% elig':>9}"
          f"{'bits':>11}{'picked':>9}{'picked absorbed':>17}{'mean hop':>10}")
    print("-" * 104)
    for frac, k, cap, ab, el, rate, bits, npk, apk, mh in sorted(rows):
        print(f"{frac:>5.0%}{k:>3}{cap:>6}{ab:>11,}{el:>11,}{100*rate:>8.1f}%"
              f"{bits:>11,}{npk:>9,}{apk:>17,}{mh:>10.3f}")
    print("=" * 104)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
