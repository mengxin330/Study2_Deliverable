"""Placement with a relaxed core capacity (up to 16 neurons per core).

Why this is different from the equal-capacity run
-------------------------------------------------
With exactly 4 neurons on every core, the total hop count is a constant of the
mesh:

    sum_ij H_ij = n^2 * sum_{c1,c2} h(c1,c2)

so the annealer can only *redistribute* distance between connections -- making
one longer necessarily makes another shorter.  That is what caps the equal-capacity
match rate at ~15 %.

Allowing 0..16 neurons per core breaks the invariant: the annealer can move a
neuron and genuinely change the distance profile.

No hop penalty
--------------
Communication energy is small next to the access energy it would save
(Study 1, T=100/2x2: 0.061 uJ communication versus 17.55 uJ of delay access), so
the objective is the match count alone.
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

OUT = HERE.parent / "results"
SIDE = 8
CAP = 16


def realised(assign, hop, hs, eligible):
    H = hop[assign[:, None], assign[None, :]]
    return eligible & (H == hs)


def run(k, iters, restarts, cap=CAP, seed0=0):
    d = sa.load_delays()
    hs = sa.hstar(d, k)
    hop = sa.hop_table(SIDE)
    eligible = (hs >= 1) & (hs <= 14)
    n_elig = int(eligible.sum())
    n = sa.N_HIDDEN
    n_cores = SIDE * SIDE
    rng = np.random.default_rng(seed0)

    print(f"k={k}  cap={cap}/core  eligible={n_elig:,}  H* range 1..{int(hs[eligible].max())}")

    # start from the equal-capacity construction, then let the annealer move
    start = sa.construct(hs, eligible, SIDE, n // n_cores, seed=seed0)
    best_global, best_s = None, -1
    load = np.bincount(start, minlength=n_cores)

    for r in range(restarts):
        assign = best_global.copy() if best_global is not None else start.copy()
        load = np.bincount(assign, minlength=n_cores)
        real = realised(assign, hop, hs, eligible)
        cur = int(real.sum())
        best, best_s_r = assign.copy(), cur
        T = 6.0
        damp = 0.99999
        t0 = time.time()

        for step in range(iters):
            a = int(rng.integers(0, n))
            ca = assign[a]

            # two moves: relocate (if room) or swap with an arbitrary neuron
            if rng.random() < 0.5:
                # relocate
                c = int(rng.integers(0, n_cores))
                if c == ca or load[c] >= cap:
                    T *= damp
                    continue
                b = -1
            else:
                b = int(rng.integers(0, n))
                if assign[b] == ca:
                    T *= damp
                    continue
                c = assign[b]

            touched = (a,) if b < 0 else (a, b)
            before = int(sum(real[i, :].sum() + real[:, i].sum() for i in touched))
            before -= int(sum(real[i, j] for i in touched for j in touched))

            assign[a] = c
            if b >= 0:
                assign[b] = ca
                load[ca] -= 1
                load[c] += 1
            else:
                load[ca] -= 1
                load[c] += 1

            for i in touched:
                ri = assign[i]
                real[i, :] = eligible[i] & (hop[ri, assign] == hs[i])
                real[:, i] = eligible[:, i] & (hop[assign, ri] == hs[:, i])

            after = int(sum(real[i, :].sum() + real[:, i].sum() for i in touched))
            after -= int(sum(real[i, j] for i in touched for j in touched))

            delta = after - before
            if delta >= 0 or rng.random() < np.exp(delta / max(T, 1e-9)):
                cur += delta
                if cur > best_s_r:
                    best_s_r, best = cur, assign.copy()
            else:
                assign[a] = ca
                if b >= 0:
                    assign[b] = c
                load[ca] += 1
                load[c] -= 1
                for i in touched:
                    ri = assign[i]
                    real[i, :] = eligible[i] & (hop[ri, assign] == hs[i])
                    real[:, i] = eligible[:, i] & (hop[assign, ri] == hs[:, i])
            T *= damp

        print(f"  restart {r+1}: {best_s_r:,} ({100*best_s_r/n_elig:5.1f}%)  "
              f"load max {load.max()}  {time.time()-t0:5.1f}s")
        if best_s_r > best_s:
            best_s, best_global = best_s_r, best

    H = hop[best_global[:, None], best_global[None, :]]
    matched = eligible & (H == hs)
    load = np.bincount(best_global, minlength=n_cores)
    print(f"  best {best_s:,} / {n_elig:,} = {100*best_s/n_elig:.1f}% of eligible, "
          f"{100*best_s/d.size:.1f}% of all")
    print(f"  mean hop {H[hs >= 1].mean():.3f} (equal-capacity reference: 5.250)")
    print(f"  cores used {int((load > 0).sum())}/64, max load {load.max()}")

    stem = f"placement_k{k}_{SIDE}x{SIDE}_cap{cap}"
    np.savez(OUT / f"{stem}.npz", assign=best_global, matched=matched, hstar=hs,
             delays=d, hop=hop, eligible=eligible, load=load)
    with open(OUT / f"{stem}.json", "w", encoding="utf-8") as f:
        json.dump({"k": k, "side": SIDE, "cap": cap, "iters": iters,
                   "restarts": restarts, "eligible": n_elig, "matched": best_s,
                   "rate_over_eligible": best_s / n_elig,
                   "rate_over_all": best_s / d.size,
                   "mean_hop": float(H[hs >= 1].mean()),
                   "cores_used": int((load > 0).sum()),
                   "max_load": int(load.max()),
                   "by_hstar": {int(h): int(((hs == h) & matched).sum())
                                for h in range(1, 15)}}, f, indent=2)
    print(f"  saved -> {stem}")
    return best_s, n_elig


if __name__ == "__main__":
    t = time.time()
    res = {}
    for k in (2, 3):
        res[k] = run(k, iters=1_000_000, restarts=4)
    print("\n" + "=" * 52)
    print(f"{'k':>3} {'matched':>10} {'eligible':>10} {'rate':>8}")
    print("-" * 52)
    for k, (s, n) in res.items():
        print(f"{k:>3} {s:>10,} {n:>10,} {100*s/n:>7.1f}%")
    print(f"\nwall time {time.time()-t:.0f}s")
