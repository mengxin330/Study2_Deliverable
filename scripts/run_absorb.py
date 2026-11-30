"""Placement whose only objective is: maximise the number of delays carried without a buffer.

Physics
-------
A router holds a packet for k time steps, so a path of H hops carries k*H steps of
delay.  A connection needs d steps.  The delay is carried **entirely by the path** —
no buffer, no late arrival — if and only if

    k * H_ij == d_ij

That is the only condition under which the delay-table entry can be deleted.
Connections with d % k != 0 always leave a remainder, so they are excluded from the
objective: no placement can every make them buffer-free.

Eligible set
------------
    eligible = (d >= k) & (d % k == 0)          # 21,612 for k=3
    H*       = d / k                            # must be <= side-1 hop budget

Anything with H* > 14 is dropped too: an 8x8 mesh cannot reach it.

There is no second objective and no comparison mode.  The score is the count of
eligible connections with H == H*.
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
K = 3
HMAX = 2 * (SIDE - 1)      # 8x8 corner-to-corner = 7 + 7 = 14
ITERS = 1_000_000
RESTARTS = 5


def build(k=K, hmax=HMAX):
    d = sa.load_delays()                       # (256, 256) int
    hops = sa.hop_table(SIDE)                  # (64, 64)
    hs = d // k
    eligible = (d >= k) & (d % k == 0) & (hs <= hmax)
    # sanity: every eligible connection has k*hs == d exactly
    assert np.array_equal((k * hs)[eligible], d[eligible]), "k*H* != d on eligible set"
    return d, hops, hs, eligible


def run(k=K, iters=ITERS, restarts=RESTARTS, seed0=0, tag=""):
    d, hops, hs, eligible = build(k)
    n_elig = int(eligible.sum())
    n_all = d.size

    print(f"\n=== k={k}{tag} ===")
    print(f"  connections total            : {n_all:,}")
    print(f"  d % {k} == 0 and d >= {k}       : {int(((d>=k)&(d%k==0)).sum()):,}")
    print(f"  ... also H* = d/{k} <= {HMAX}     : {n_elig:,}  <- eligible")
    print(f"  H* range on eligible         : {int(hs[eligible].min())}..{int(hs[eligible].max())}")

    start = sa.construct(hs.clip(min=0), eligible, SIDE, sa.N_HIDDEN // (SIDE * SIDE), seed=seed0)
    s0 = int(realised_matrix(start, hops, hs, eligible).sum())
    print(f"  constructed                  : {s0:,} ({100*s0/n_elig:.1f}%)")

    best, best_s = start, s0
    for r in range(restarts):
        t0 = time.time()
        asg, s = anneal_fast(start.copy(), hops, hs, eligible, iters, 6.0, 0.999995, seed=seed0 + r)
        # recompute honestly from the returned assignment
        s_chk = int(realised_matrix(asg, hops, hs, eligible).sum())
        assert s == s_chk, f"score bookkeeping drift: {s} vs {s_chk}"
        print(f"  restart {r+1}: {s:,} ({100*s/n_elig:5.1f}%)  {time.time()-t0:5.1f}s")
        if s > best_s:
            best_s, best = s, asg

    H = hops[best[:, None], best[None, :]]
    absorbed = eligible & (H == hs)
    n_abs = int(absorbed.sum())

    # independent verification, recomputed from scratch
    assert n_abs == best_s, f"absorbed {n_abs} != best_s {best_s}"
    assert np.array_equal((k * hs)[absorbed], d[absorbed]), "absorbed set violates k*H == d"
    assert bool(eligible[absorbed].all()), "absorbed set contains ineligible"

    print(f"\n  absorbed (k*H == d)          : {n_abs:,}")
    print(f"  of eligible                  : {100*n_abs/n_elig:.1f}%")
    print(f"  of all connections           : {100*n_abs/n_all:.1f}%")
    print(f"  delay-table bits saved       : {n_abs*6:,} of {n_all*6:,} "
          f"({100*n_abs/n_all:.1f}%)")

    print(f"\n  by H*:")
    print(f"  {'H*':>4} {'eligible':>10} {'absorbed':>10} {'rate':>7}")
    for h in range(1, HMAX + 1):
        e = int((eligible & (hs == h)).sum())
        if not e:
            continue
        a = int((absorbed & (hs == h)).sum())
        print(f"  {h:>4} {e:>10,} {a:>10,} {100*a/e:>6.1f}%")

    stem = f"placement_k{k}_absorb{tag.replace(' ','_')}"
    np.savez(OUT / f"{stem}.npz", assign=best, absorbed=absorbed, hstar=hs,
             delays=d, hop=hops, eligible=eligible)
    with open(OUT / f"{stem}.json", "w", encoding="utf-8") as f:
        json.dump({"k": k, "side": SIDE, "hmax": HMAX, "iters": iters,
                   "restarts": restarts, "connections": int(n_all),
                   "eligible": n_elig, "absorbed": n_abs,
                   "rate_of_eligible": n_abs / n_elig,
                   "rate_of_all": n_abs / n_all,
                   "bits_saved": int(n_abs * 6),
                   "by_hstar": {int(h): int((absorbed & (hs == h)).sum())
                                for h in range(1, HMAX + 1)},
                   "eligible_by_hstar": {int(h): int((eligible & (hs == h)).sum())
                                         for h in range(1, HMAX + 1)}}, f, indent=2)
    print(f"  saved -> {stem}")
    return n_abs, n_elig


if __name__ == "__main__":
    t = time.time()
    out = {}
    for k in (3, 2):
        out[k] = run(k)
    print("\n" + "=" * 62)
    print(f"{'k':>3}{'absorbed':>11}{'eligible':>11}{'% elig':>9}{'bits':>11}")
    print("-" * 62)
    for k, (a, e) in out.items():
        print(f"{k:>3}{a:>11,}{e:>11,}{100*a/e:>8.1f}%{a*6:>11,}")
    print(f"\nwall time {time.time()-t:.0f}s")
