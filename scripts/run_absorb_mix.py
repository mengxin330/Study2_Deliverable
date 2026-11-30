"""Placement, capacity 16 per core, with 1 % of the r=2 class allowed one step late.

This is a third, separate program.  It reuses the capacity-16 neighbourhood
(swap + relocate) but changes the eligible set:

    r == 0                 d = 3H           exact, no buffer
    r == 2, 1 % picked     d + 1 = 3H       realisable one step LATE, no buffer
    r == 1                 cannot be written as 3H at all — excluded
    r == 2, the rest       would need a 2-slot buffer — excluded

So the eligible set is 21,612 + 218 = 21,830 connections, and every one of them
can be carried by the path alone.  The 218 are the probe: they cost one step of
timing shift, and Step 6 measures what that does to accuracy.

Nothing is double-booked here: `eligible` and `countable` are the same set, so the
score cannot be inflated by counting connections the path cannot carry.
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
K = 3
FRAC = 0.02
ITERS = 1_000_000
RESTARTS = 5


def build(k=K, frac=FRAC, seed=0):
    d = sa.load_delays()
    hop = sa.hop_table(SIDE)
    r = d % k

    # r = k-1 is the class that becomes realisable one step late: d = kH + k-1,
    # so d+1 = k(H+1).  Draw ONE permutation and take its prefix, so the picked
    # set of a smaller frac is a strict subset of a larger one.  Drawing
    # rng.choice(..., size=n) independently for each frac would give two
    # disjoint subsets -- the 1 % and 2 % mixes then share zero connections and
    # their accuracy deltas cannot be compared.
    target_r = k - 1
    idx = np.nonzero((r == target_r).ravel())[0]
    n_pick = int(np.ceil(frac * idx.size))
    rng = np.random.default_rng(seed)
    perm = rng.permutation(idx)              # one shuffle, reused across fracs
    picked = np.zeros(d.size, dtype=bool)
    picked[perm[:n_pick]] = True
    picked = picked.reshape(d.shape)

    hs = d // k                              # r=0 -> d/k
    hs[picked] = (d[picked] + 1) // k        # picked r=k-1 -> (d+1)/k = H+1

    eligible = ((r == 0) | picked) & (hs >= 1) & (hs <= HMAX)
    d_target = np.where(picked, d + 1, d)
    assert np.array_equal((k * hs)[eligible], d_target[eligible]), "k*H* != target on eligible"
    return d, hop, hs, eligible, picked, d_target


def anneal_cap(assign, hop, hs, eligible, iters, T0, damp, cap, seed=0):
    """Swap + relocate under a hard per-core capacity."""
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

        if b >= 0:                                   # swap: load unchanged
            assign[a], assign[b] = c, ca
        else:                                        # relocate: move the load
            assign[a] = c
            load[ca] -= 1
            load[c] += 1

        for i in touched:
            rr = assign[i]
            real[i, :] = eligible[i] & (hop[rr, assign] == hs[i])
            real[:, i] = eligible[:, i] & (hop[assign, rr] == hs[:, i])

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
                rr = assign[i]
                real[i, :] = eligible[i] & (hop[rr, assign] == hs[i])
                real[:, i] = eligible[:, i] & (hop[assign, rr] == hs[:, i])
        T *= damp

    return best, best_s


def run(frac=FRAC):
    d, hop, hs, eligible, picked, d_target = build(frac=frac)
    n_elig = int(eligible.sum())
    n_r0 = int(((d % K == 0) & eligible).sum())
    n_pick = int((picked & eligible).sum())

    print(f"=== mix, k={K}, cap={CAP}/core ===")
    print(f"  eligible      : {n_elig:,}  (= r0 {n_r0:,} + picked r2 {n_pick:,})")
    print(f"  r=0 class     : {n_r0:,}   (exact, no shift)")
    print(f"  picked r=2    : {n_pick:,}   (one step late)")
    print(f"  H* range      : {int(hs[eligible].min())}..{int(hs[eligible].max())}")

    start = sa.construct(hs.clip(min=0), eligible, SIDE, sa.N_HIDDEN // (SIDE * SIDE), seed=0)
    H0 = hop[start[:, None], start[None, :]]
    s0 = int((eligible & (H0 == hs)).sum())
    print(f"  constructed   : {s0:,} ({100*s0/n_elig:.1f}%)")

    best, best_s = start, s0
    for r in range(RESTARTS):
        t0 = time.time()
        asg, s = anneal_cap(start.copy(), hop, hs, eligible, ITERS, 6.0, 0.999995, CAP, seed=r)
        H = hop[asg[:, None], asg[None, :]]
        s_chk = int((eligible & (H == hs)).sum())
        assert s == s_chk, f"score drift {s} vs {s_chk}"
        load = np.bincount(asg, minlength=SIDE * SIDE)
        assert load.max() <= CAP
        print(f"  restart {r+1}: {s:,} ({100*s/n_elig:5.1f}%)  max load {load.max()}  "
              f"cores {int((load>0).sum())}  {time.time()-t0:5.1f}s")
        if s > best_s:
            best_s, best = s, asg

    H = hop[best[:, None], best[None, :]]
    absorbed = eligible & (H == hs)
    n_abs = int(absorbed.sum())
    assert np.array_equal((K * hs)[absorbed], d_target[absorbed])
    assert n_abs == best_s

    a_r0 = int((absorbed & (d % K == 0)).sum())
    a_pick = int((absorbed & picked).sum())
    print(f"\n  absorbed {n_abs:,} / {n_elig:,} = {100*n_abs/n_elig:.1f}% of eligible, "
          f"{100*n_abs/d.size:.1f}% of all")
    print(f"    r=0 exact       : {a_r0:,} / {n_r0:,}")
    print(f"    picked r=2 (+1) : {a_pick:,} / {n_pick:,}")
    print(f"  bits saved {n_abs*6:,} of {d.size*6:,} ({100*n_abs/d.size:.1f}%)")

    stem = f"placement_k{K}_absorb_mix{int(round(frac*100))}pct_cap{CAP}_retrained"
    np.savez(OUT / f"{stem}.npz", assign=best, absorbed=absorbed, hstar=hs,
             delays=d, hop=hop, eligible=eligible, picked=picked,
             d_target=d_target, load=np.bincount(best, minlength=SIDE * SIDE))
    with open(OUT / f"{stem}.json", "w", encoding="utf-8") as f:
        json.dump({"k": K, "cap": CAP, "frac": frac, "iters": ITERS,
                   "restarts": RESTARTS, "eligible": n_elig,
                   "n_r0": n_r0, "n_picked": n_pick,
                   "absorbed": n_abs, "absorbed_r0": a_r0, "absorbed_picked": a_pick,
                   "rate_of_eligible": n_abs / n_elig,
                   "rate_of_all": n_abs / d.size, "bits_saved": int(n_abs * 6),
                   "delays_source": "checkpoints/delay_T100/final_delays.npz",
                   "delay_max": int(d.max()), "delay_mean": float(d.mean())},
                  f, indent=2)
    print(f"  saved -> {stem}")
    return n_abs, n_elig, n_pick, a_pick


if __name__ == "__main__":
    t = time.time()
    res = {}
    # 1 % first, then 2 %.  build() shares one seeded permutation, so the 1 %
    # picked set is a strict subset of the 2 % one and the two accuracy deltas
    # become directly comparable (same connections, only more of them).
    for frac in (0.01, 0.02):
        res[frac] = run(frac)

    print("\n" + "=" * 78)
    print(f"{'frac':>6}{'picked':>9}{'absorbed':>11}{'eligible':>11}{'% elig':>9}"
          f"{'picked absorbed':>17}{'bits':>11}")
    print("-" * 78)
    for frac, (a, e, npk, ap) in res.items():
        print(f"{frac:>5.0%}{npk:>9,}{a:>11,}{e:>11,}{100*a/e:>8.1f}%"
              f"{ap:>17,}{a*6:>11,}")
    print(f"\nwall time {time.time()-t:.0f}s")
