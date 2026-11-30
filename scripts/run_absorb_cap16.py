"""Placement, capacity 16 per core, objective = delays carried without a buffer.

This is a separate program from the 4-per-core run because the neighbourhood is
different.  With exactly 4 neurons on every core a neuron can only be *swapped*
with another; moving one would break the load.  Allowing up to 16 breaks that
invariant, so *relocation* becomes a legal move as well:

    swap        two neurons exchange cores      (load unchanged)
    relocate    one neuron moves to a core that is below capacity

Relocation is what lets the search change the distance profile itself instead of
merely redistributing it.  With 4/core the total hop count is a mesh constant:

    sum_ij H_ij = n^2 * sum_{c1,c2} h(c1,c2)

so a swap only trades distance between connections.

Objective
---------
Identical to the 4/core run and deliberately narrow:

    eligible = (d >= k) & (d % k == 0) & (d/k <= 14)
    score    = #{ eligible connections with k*H_ij == d_ij }

A connection counts only if the path carries its delay *exactly*, because that is
the only case in which the delay-table entry can be deleted.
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
HMAX = 2 * (SIDE - 1)
ITERS = 1_000_000
RESTARTS = 5


def build(k):
    d = sa.load_delays()
    hop = sa.hop_table(SIDE)
    hs = d // k
    eligible = (d >= k) & (d % k == 0) & (hs <= HMAX)
    assert np.array_equal((k * hs)[eligible], d[eligible])
    return d, hop, hs, eligible


def anneal_cap(assign, hop, hs, eligible, iters, T0, damp, cap, seed=0):
    """Metropolis with swap + relocate and a hard per-core capacity."""
    rng = np.random.default_rng(seed)
    n = assign.size
    n_cores = hop.shape[0]

    H = hop[assign[:, None], assign[None, :]]
    real = eligible & (H == hs)
    cur = int(real.sum())
    best, best_s = assign.copy(), cur
    load = np.bincount(assign, minlength=n_cores)
    T = T0

    for _ in range(iters):
        a = int(rng.integers(n))
        ca = assign[a]

        if rng.random() < 0.5:                       # relocate
            c = int(rng.integers(n_cores))
            if c == ca or load[c] >= cap:
                T *= damp
                continue
            b = -1
        else:                                        # swap
            b = int(rng.integers(n))
            if assign[b] == ca:
                T *= damp
                continue
            c = assign[b]

        touched = (a,) if b < 0 else (a, b)
        before = int(sum(real[i, :].sum() + real[:, i].sum() for i in touched))
        before -= int(sum(real[i, j] for i in touched for j in touched))

        if b >= 0:
            # swap: the two cores exchange one neuron each, load is unchanged
            assign[a], assign[b] = c, ca
        else:
            # relocate: one core loses a neuron, the target gains one
            assign[a] = c
            load[ca] -= 1
            load[c] += 1

        for i in touched:
            r = assign[i]
            real[i, :] = eligible[i] & (hop[r, assign] == hs[i])
            real[:, i] = eligible[:, i] & (hop[assign, r] == hs[:, i])

        after = int(sum(real[i, :].sum() + real[:, i].sum() for i in touched))
        after -= int(sum(real[i, j] for i in touched for j in touched))
        delta = after - before

        if delta >= 0 or rng.random() < np.exp(delta / max(T, 1e-9)):
            cur += delta
            if cur > best_s:
                best_s, best = cur, assign.copy()
        else:
            if b >= 0:
                assign[a], assign[b] = ca, c
            else:
                assign[a] = ca
                load[ca] += 1
                load[c] -= 1
            for i in touched:
                r = assign[i]
                real[i, :] = eligible[i] & (hop[r, assign] == hs[i])
                real[:, i] = eligible[:, i] & (hop[assign, r] == hs[:, i])
        T *= damp

    return best, best_s


def run(k):
    d, hop, hs, eligible = build(k)
    n_elig = int(eligible.sum())

    print(f"\n=== k={k}  cap={CAP}/core ===")
    print(f"  eligible (d%{k}==0, d>={k}, d/{k}<={HMAX}) : {n_elig:,}")

    start = sa.construct(hs.clip(min=0), eligible, SIDE, sa.N_HIDDEN // (SIDE * SIDE), seed=0)
    H0 = hop[start[:, None], start[None, :]]
    s0 = int((eligible & (H0 == hs)).sum())
    print(f"  constructed : {s0:,} ({100*s0/n_elig:.1f}%)")

    best, best_s = start, s0
    for r in range(RESTARTS):
        t0 = time.time()
        asg, s = anneal_cap(start.copy(), hop, hs, eligible, ITERS, 6.0, 0.999995, CAP, seed=r)
        H = hop[asg[:, None], asg[None, :]]
        s_chk = int((eligible & (H == hs)).sum())
        assert s == s_chk, f"score drift {s} vs {s_chk}"
        load = np.bincount(asg, minlength=SIDE * SIDE)
        assert load.max() <= CAP, f"capacity violated: {load.max()} > {CAP}"
        print(f"  restart {r+1}: {s:,} ({100*s/n_elig:5.1f}%)  "
              f"max load {load.max()}  cores used {int((load>0).sum())}  {time.time()-t0:5.1f}s")
        if s > best_s:
            best_s, best = s, asg

    H = hop[best[:, None], best[None, :]]
    absorbed = eligible & (H == hs)
    n_abs = int(absorbed.sum())
    assert n_abs == best_s
    assert np.array_equal((k * hs)[absorbed], d[absorbed])
    load = np.bincount(best, minlength=SIDE * SIDE)
    assert load.max() <= CAP

    print(f"\n  absorbed {n_abs:,} / {n_elig:,} = {100*n_abs/n_elig:.1f}% of eligible, "
          f"{100*n_abs/d.size:.1f}% of all")
    print(f"  bits saved {n_abs*6:,} of {d.size*6:,} ({100*n_abs/d.size:.1f}%)")
    print(f"  mean hop {H[eligible].mean():.3f}   cores used {int((load>0).sum())}/64  "
          f"max load {load.max()}")

    print(f"\n  {'H*':>4} {'eligible':>10} {'absorbed':>10} {'rate':>7}")
    for h in range(1, HMAX + 1):
        e = int((eligible & (hs == h)).sum())
        if not e:
            continue
        a_ = int((absorbed & (hs == h)).sum())
        print(f"  {h:>4} {e:>10,} {a_:>10,} {100*a_/e:>6.1f}%")

    stem = f"placement_k{k}_absorb_cap{CAP}"
    np.savez(OUT / f"{stem}.npz", assign=best, absorbed=absorbed, hstar=hs,
             delays=d, hop=hop, eligible=eligible, load=load)
    with open(OUT / f"{stem}.json", "w", encoding="utf-8") as f:
        json.dump({"k": k, "side": SIDE, "cap": CAP, "hmax": HMAX,
                   "iters": ITERS, "restarts": RESTARTS,
                   "connections": int(d.size), "eligible": n_elig,
                   "absorbed": n_abs, "rate_of_eligible": n_abs / n_elig,
                   "rate_of_all": n_abs / d.size, "bits_saved": int(n_abs * 6),
                   "mean_hop": float(H[eligible].mean()),
                   "cores_used": int((load > 0).sum()), "max_load": int(load.max()),
                   "by_hstar": {int(h): int((absorbed & (hs == h)).sum())
                                for h in range(1, HMAX + 1)}}, f, indent=2)
    print(f"  saved -> {stem}")
    return n_abs, n_elig


if __name__ == "__main__":
    t = time.time()
    res = {}
    for k in (3, 2):
        res[k] = run(k)
    print("\n" + "=" * 64)
    print(f"{'k':>3}{'absorbed':>11}{'eligible':>11}{'% elig':>9}{'bits':>11}")
    print("-" * 64)
    for k, (a, e) in res.items():
        print(f"{k:>3}{a:>11,}{e:>11,}{100*a/e:>8.1f}%{a*6:>11,}")
    print(f"\nwall time {time.time()-t:.0f}s")
