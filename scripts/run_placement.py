"""Study 2, Step 4 — long anneal, both k values, saving the placement.

Reuses the vectorised annealer.  For each k it reports how many eligible
connections end up with a realised hop count exactly equal to H* = floor(d/k),
which is the only condition under which a connection can drop its delay-table
entry.
"""
import json
import pathlib
import sys
import time

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import placement_sa as sa
from placement_fast import anneal_fast, realised_matrix

OUT = HERE.parent / "results"
SIDE = 8
ITERS = 1_000_000
RESTARTS = 5


def run(k):
    d = sa.load_delays()
    hs = sa.hstar(d, k)
    hop = sa.hop_table(SIDE)
    n_cores = SIDE * SIDE
    per_core = sa.N_HIDDEN // n_cores
    eligible = hs >= 1
    n_elig = int(eligible.sum())

    print(f"\n=== k = {k} ===")
    print(f"eligible: {n_elig:,} / {d.size:,}   H* max: {hs.max()}")

    best, best_s = None, -1
    for r in range(RESTARTS):
        t0 = time.time()
        start = sa.construct(hs, eligible, SIDE, per_core, seed=r)
        s0 = int(realised_matrix(start, hop, hs, eligible).sum())
        asg, s = anneal_fast(start, hop, hs, eligible, ITERS, 6.0, 0.999995, seed=r)
        dt = time.time() - t0
        print(f"  restart {r+1}: construct {s0:,} -> anneal {s:,} "
              f"({100*s/n_elig:5.1f}%)  {dt:5.1f}s")
        if s > best_s:
            best_s, best = s, asg

    H = hop[best[:, None], best[None, :]]
    matched = eligible & (H == hs)
    print(f"  best: {best_s:,} / {n_elig:,} = {100*best_s/n_elig:.1f}% "
          f"({100*best_s/d.size:.1f}% of all)")

    print(f"  {'H*':>4} {'eligible':>9} {'matched':>8} {'rate':>7}")
    for h in range(1, 15):
        e = int((hs == h).sum())
        if not e:
            continue
        mm = int(((hs == h) & matched).sum())
        print(f"  {h:>4} {e:>9,} {mm:>8,} {100*mm/e:>6.1f}%")

    OUT.mkdir(exist_ok=True)
    stem = f"placement_k{k}_{SIDE}x{SIDE}"
    np.savez(OUT / f"{stem}.npz", assign=best, matched=matched, hstar=hs,
             delays=d, hop=hop, eligible=eligible)
    with open(OUT / f"{stem}.json", "w", encoding="utf-8") as f:
        json.dump({
            "k": k, "side": SIDE, "per_core": per_core,
            "iters": ITERS, "restarts": RESTARTS,
            "connections": int(d.size), "eligible": n_elig,
            "matched": best_s,
            "rate_over_eligible": best_s / n_elig,
            "rate_over_all": best_s / d.size,
            "by_hstar": {int(h): int(((hs == h) & matched).sum()) for h in range(1, 15)},
            "eligible_by_hstar": {int(h): int((hs == h).sum()) for h in range(1, 15)},
        }, f, indent=2)
    print(f"  saved -> {stem}.npz / .json")
    return best_s, n_elig


if __name__ == "__main__":
    t_start = time.time()
    results = {}
    for k in (2, 3):
        results[k] = run(k)

    print("\n" + "=" * 56)
    print(f"{'k':>3} {'matched':>10} {'eligible':>10} {'rate':>8}")
    print("-" * 56)
    for k, (s, n) in results.items():
        print(f"{k:>3} {s:>10,} {n:>10,} {100*s/n:>7.1f}%")
    print(f"\ntotal wall time: {time.time()-t_start:.0f}s")
