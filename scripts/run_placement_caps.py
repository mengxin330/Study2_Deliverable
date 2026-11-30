"""Run the delay-absorption placement sweep on the retrained delays.

Three per-core capacities x two holds:

    cap = 4    every core gets exactly 4 neurons (256 / 64 cores).  Relocate is
               inert here because every core is always full, so the search is
               swap-only -- this is the "4 per core" configuration.
    cap = 16   at most 16 neurons per core; relocate can move a neuron into a
               lightly loaded core.
    cap = 64   effectively unconstrained (all 256 neurons may pile onto one
               core); the annealer is free to spread them however H* wants.

    k = 2, 3   the router hold, in time steps per hop.

A connection is absorbed iff k*H_ij == d_ij, i.e. (d >= k) & (d % k == 0) &
(H == d // k).  The last constraint requires d // k <= 14 on an 8x8 mesh.

Results land in results/placement_k{k}_cap{cap}_retrained.{npz,json}.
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
HMAX = 2 * (SIDE - 1)
ITERS = 1_000_000
RESTARTS = 5
CAPS = (4, 16, 64)
KS = (2, 3)


def build(k):
    d = sa.load_delays()
    hop = sa.hop_table(SIDE)
    hs = d // k
    eligible = (d >= k) & (d % k == 0) & (hs <= HMAX)
    assert np.array_equal((k * hs)[eligible], d[eligible])
    return d, hop, hs, eligible


def anneal_cap(assign, hop, hs, eligible, iters, T0, damp, cap, seed=0):
    """Metropolis with swap + relocate and a hard per-core capacity.

    When ``cap`` equals the per-core population (256/64 = 4, the "4 per core"
    configuration) every core is permanently full, so a relocate can never be
    accepted.  Drawing one would burn half the iteration budget on a guaranteed
    no-op and leave only 500k effective swap moves instead of 1M, which is how
    run_absorb.py's numbers were produced (it calls anneal_fast, swap-only).
    Detect that case and skip the relocate branch entirely.
    """
    rng = np.random.default_rng(seed)
    n = assign.size
    n_cores = hop.shape[0]
    allow_relocate = cap > (n // n_cores)

    H = hop[assign[:, None], assign[None, :]]
    real = eligible & (H == hs)
    cur = int(real.sum())
    best, best_s = assign.copy(), cur
    load = np.bincount(assign, minlength=n_cores)
    T = T0

    for _ in range(iters):
        a = int(rng.integers(n))
        ca = assign[a]

        if allow_relocate and rng.random() < 0.5:    # relocate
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
            assign[a], assign[b] = c, ca
        else:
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


def run(k, cap):
    d, hop, hs, eligible = build(k)
    n_elig = int(eligible.sum())
    per_core = sa.N_HIDDEN // (SIDE * SIDE)

    print(f"\n=== k={k}  cap={cap}/core ===", flush=True)
    print(f"  eligible (d%{k}==0, d>={k}, d/{k}<={HMAX}) : {n_elig:,} "
          f"({100*n_elig/d.size:.1f}% of all)", flush=True)

    start = sa.construct(hs.clip(min=0), eligible, SIDE, per_core, seed=0)
    H0 = hop[start[:, None], start[None, :]]
    s0 = int((eligible & (H0 == hs)).sum())
    print(f"  constructed : {s0:,} ({100*s0/n_elig:.1f}%)", flush=True)
    assert np.bincount(start, minlength=SIDE * SIDE).max() <= cap, \
        f"the greedy seed already exceeds cap={cap}"

    best, best_s = start, s0
    for r in range(RESTARTS):
        t0 = time.time()
        asg, s = anneal_cap(start.copy(), hop, hs, eligible, ITERS, 6.0, 0.999995, cap, seed=r)
        H = hop[asg[:, None], asg[None, :]]
        s_chk = int((eligible & (H == hs)).sum())
        assert s == s_chk, f"score drift {s} vs {s_chk}"
        load = np.bincount(asg, minlength=SIDE * SIDE)
        assert load.max() <= cap, f"capacity violated: {load.max()} > {cap}"
        print(f"  restart {r+1}: {s:,} ({100*s/n_elig:5.1f}%)  "
              f"max load {load.max()}  cores used {int((load>0).sum())}  "
              f"{time.time()-t0:5.1f}s", flush=True)
        if s > best_s:
            best_s, best = s, asg

    H = hop[best[:, None], best[None, :]]
    absorbed = eligible & (H == hs)
    n_abs = int(absorbed.sum())
    assert n_abs == best_s
    # every absorbed connection must be exactly reachable
    assert np.array_equal((k * hs)[absorbed], d[absorbed])
    load = np.bincount(best, minlength=SIDE * SIDE)
    assert load.max() <= cap

    print(f"\n  absorbed {n_abs:,} / {n_elig:,} = {100*n_abs/n_elig:.1f}% of eligible, "
          f"{100*n_abs/d.size:.1f}% of all", flush=True)
    print(f"  bits saved {n_abs*6:,} of {d.size*6:,}", flush=True)
    print(f"  mean hop {H[eligible].mean():.3f}   cores used {int((load>0).sum())}/64  "
          f"max load {load.max()}", flush=True)

    stem = f"placement_k{k}_cap{cap}_retrained"
    np.savez(OUT / f"{stem}.npz", assign=best, absorbed=absorbed, hstar=hs,
             delays=d, hop=hop, eligible=eligible, load=load)
    with open(OUT / f"{stem}.json", "w", encoding="utf-8") as fh:
        json.dump({"k": k, "side": SIDE, "cap": cap, "hmax": HMAX,
                   "iters": ITERS, "restarts": RESTARTS,
                   "delays_source": "checkpoints/delay_T100/final_delays.npz",
                   "delay_max": int(d.max()), "delay_mean": float(d.mean()),
                   "connections": int(d.size), "eligible": n_elig,
                   "absorbed": n_abs, "rate_of_eligible": n_abs / n_elig,
                   "rate_of_all": n_abs / d.size, "bits_saved": int(n_abs * 6),
                   "mean_hop": float(H[eligible].mean()),
                   "cores_used": int((load > 0).sum()), "max_load": int(load.max()),
                   "by_hstar": {int(h): int((absorbed & (hs == h)).sum())
                                for h in range(1, HMAX + 1)}}, fh, indent=2)
    print(f"  saved -> {stem}", flush=True)
    return n_abs, n_elig, float(H[eligible].mean())


if __name__ == "__main__":
    t = time.time()
    res = {}
    for k in KS:
        for cap in CAPS:
            res[(k, cap)] = run(k, cap)

    print("\n" + "=" * 78)
    print(f"{'k':>3}{'cap':>6}{'absorbed':>11}{'eligible':>11}{'% elig':>9}"
          f"{'bits':>11}{'mean hop':>10}")
    print("-" * 78)
    for (k, cap), (a, e, mh) in res.items():
        print(f"{k:>3}{cap:>6}{a:>11,}{e:>11,}{100*a/e:>8.1f}%{a*6:>11,}{mh:>10.3f}")
    print(f"\nwall time {time.time()-t:.0f}s")
