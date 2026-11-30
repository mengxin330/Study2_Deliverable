"""Placement for the mixed scheme: exact r=0 plus 1 % of r=2 nudged one step later.

Scheme
------
For k = 3 a delay d falls in one of three classes:

    d % 3 == 0 :  d = 3H          exact, no buffer
    d % 3 == 1 :  cannot be written as 3H; left on the table path
    d % 3 == 2 :  d + 1 = 3(H+1)  realisable one step LATE, no buffer

Taking 1 % of the r = 2 class (rounded up) and letting it run one step late gives a
controlled probe of how sensitive SHD is to a single-step timing shift.

Ideal hop counts
----------------
    r == 0                       H* = d / 3
    r == 2 and selected          H* = d // 3 + 1

Everything else is excluded from the objective.
"""
from __future__ import annotations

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
CAP = 16
K = 3
FRAC = 0.01


def build_targets(d, seed=0):
    r = d % K
    rng = np.random.default_rng(seed)

    r0 = r == 0
    r2_idx = np.nonzero(r == 2)[0]
    n_pick = int(np.ceil(FRAC * r2_idx.size))
    picked = rng.choice(r2_idx, size=n_pick, replace=False)
    picked_mask = np.zeros(d.size, dtype=bool)
    picked_mask[picked] = True

    hs = d // K                       # every connection keeps a target, as before
    hs[picked_mask] = (d[picked_mask] + 1) // K   # the 1 % run one step late

    eligible = hs >= 1
    return hs, eligible, r0, picked_mask


def main():
    d = sa.load_delays()
    hs, eligible, r0, picked = build_targets(d.ravel(), seed=0)
    hs = hs.reshape(d.shape); eligible = eligible.reshape(d.shape)
    r0 = r0.reshape(d.shape); picked = picked.reshape(d.shape)
    hop = sa.hop_table(SIDE)
    n_elig = int(eligible.sum())

    print(f"k={K}, mixed scheme")
    print(f"  r=0 exact          : {int(r0.sum()):,}  (H* = d/3, max {int(hs[r0].max())})")
    print(f"  r=2 selected 1 %   : {int(picked.sum()):,}  (H* = d//3+1, max {int(hs[picked].max())})")
    print(f"  eligible total     : {n_elig:,}  (unchanged: all with H* >= 1)")
    print(f"  exact matches possible: {int(r0.sum()):,} (r=0) + {int(picked.sum()):,} (nudged) = {int(r0.sum())+int(picked.sum()):,}")

    # start from a fresh construction against the new targets
    start = sa.construct(hs.clip(min=0), eligible, SIDE, sa.N_HIDDEN // 64, seed=0)
    s0 = int(realised_matrix(start, hop, hs, eligible).sum())
    print(f"\n  constructed: {s0:,} ({100*s0/n_elig:.1f}%)")

    best, best_s = start, s0
    for r in range(4):
        t0 = time.time()
        asg, s = anneal_fast(start.copy(), hop, hs, eligible, 1_000_000, 6.0, 0.999995, seed=r)
        print(f"  restart {r+1}: {s:,} ({100*s/n_elig:5.1f}%)  {time.time()-t0:5.1f}s")
        if s > best_s:
            best_s, best = s, asg

    H = hop[best[:, None], best[None, :]]
    matched = eligible & (H == hs)
    print(f"\n  best {best_s:,} / {n_elig:,} = {100*best_s/n_elig:.1f}%")
    print(f"    of r=0      : {int((matched & r0).sum()):,} / {int(r0.sum()):,}")
    print(f"    of picked   : {int((matched & picked).sum()):,} / {int(picked.sum()):,}")

    stem = f"placement_k{K}_mixed_1pct"
    np.savez(OUT / f"{stem}.npz", assign=best, matched=matched, hstar=hs,
             delays=d, hop=hop, eligible=eligible,
             r0=r0, picked=picked)
    with open(OUT / f"{stem}.json", "w", encoding="utf-8") as f:
        json.dump({"k": K, "side": SIDE, "cap": CAP, "frac": FRAC,
                   "n_r0": int(r0.sum()), "n_picked": int(picked.sum()),
                   "eligible": n_elig, "matched": best_s,
                   "rate_over_eligible": best_s / n_elig,
                   "rate_over_all": best_s / d.size,
                   "matched_r0": int((matched & r0).sum()),
                   "matched_picked": int((matched & picked).sum())}, f, indent=2)
    print(f"  saved -> {stem}")


if __name__ == "__main__":
    main()
