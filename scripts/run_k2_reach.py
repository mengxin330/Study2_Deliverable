"""Re-run the annealer for k=2 with unreachable targets excluded.

At k=2 the ideal hop count reaches 21 for the longest delays, but an 8x8 mesh
tops out at 14.  Those connections can never be matched, so including them only
dilutes the search.  Here `eligible` is narrowed to 1 <= H* <= 14.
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
HMAX = 14


def run(k, hmax=HMAX, tag=""):
    d = sa.load_delays()
    hs = sa.hstar(d, k)
    hop = sa.hop_table(SIDE)
    per_core = sa.N_HIDDEN // (SIDE * SIDE)

    reachable = hs <= hmax
    eligible = (hs >= 1) & reachable
    n_elig = int(eligible.sum())
    n_unreach = int(((hs >= 1) & ~reachable).sum())

    print(f"\n=== k = {k}{tag} ===")
    print(f"  H* max {hs.max()}, reachable ceiling H <= {hmax}")
    print(f"  eligible {n_elig:,}   unreachable-and-excluded {n_unreach:,}")

    best, best_s = None, -1
    for r in range(RESTARTS):
        t0 = time.time()
        start = sa.construct(hs, eligible, SIDE, per_core, seed=r)
        s0 = int(realised_matrix(start, hop, hs, eligible).sum())
        asg, s = anneal_fast(start, hop, hs, eligible, ITERS, 6.0, 0.999995, seed=r)
        print(f"  restart {r+1}: {s0:,} -> {s:,} ({100*s/n_elig:5.1f}%)  {time.time()-t0:5.1f}s")
        if s > best_s:
            best_s, best = s, asg

    H = hop[best[:, None], best[None, :]]
    matched = eligible & (H == hs)
    print(f"  best {best_s:,} / {n_elig:,} = {100*best_s/n_elig:.1f}% of eligible, "
          f"{100*best_s/d.size:.1f}% of all")

    stem = f"placement_k{k}_{SIDE}x{SIDE}_reach{tag.replace(' ','_')}"
    np.savez(OUT / f"{stem}.npz", assign=best, matched=matched, hstar=hs,
             delays=d, hop=hop, eligible=eligible)
    with open(OUT / f"{stem}.json", "w", encoding="utf-8") as f:
        json.dump({"k": k, "side": SIDE, "per_core": per_core,
                   "hmax": hmax, "iters": ITERS, "restarts": RESTARTS,
                   "connections": int(d.size), "eligible": n_elig,
                   "excluded_unreachable": n_unreach,
                   "matched": best_s,
                   "rate_over_eligible": best_s / n_elig,
                   "rate_over_all": best_s / d.size,
                   "by_hstar": {int(h): int(((hs == h) & matched).sum())
                                for h in range(1, hmax + 1)},
                   "eligible_by_hstar": {int(h): int(((hs == h) & eligible).sum())
                                         for h in range(1, hmax + 1)}}, f, indent=2)
    print(f"  saved -> {stem}")
    return best_s, n_elig


if __name__ == "__main__":
    t = time.time()
    s2, n2 = run(2, tag="")
    print(f"\nwall time {time.time()-t:.0f}s")
    print(f"\nk=2 reachable-only: {s2:,} / {n2:,} = {100*s2/n2:.1f}%")
