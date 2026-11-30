"""The 1 %-shift mix on every placement except k=3/cap=16 (which run_absorb_mix.py did).

The mix widens the eligible set with one step of timing slack:

    r == 0                d = kH          exact, no buffer
    r == k-1, 1 % picked  d + 1 = k(H+1)  realisable one step LATE, no buffer
    r == 1 .. k-2         cannot be written as kH at all -- excluded
    r == k-1, the rest    would need a (k-1)-slot buffer -- excluded

For k=3 that is the r=2 class (22,054, 1 % = 221); for k=2 it is the r=1 class
(32,555, 1 % = 326, of which 267 also satisfy (d+1)/2 <= 14).

Each picked connection costs one step of timing shift; Step 6 measures what that
does to accuracy.  The carried set is `eligible` itself, so the score cannot be
inflated by counting connections the path cannot carry.

Results: results/placement_k{k}_mix_cap{cap}_retrained.{npz,json}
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
FRAC = 0.03
FRACS = (0.04, 0.05)

# k=3/cap=16 already ran as run_absorb_mix.py -> placement_k3_absorb_mix_cap16_retrained
CASES = ((2, 4), (2, 16), (2, 64), (3, 4), (3, 16), (3, 64))


def build(k, frac=FRAC, seed=0):
    d = sa.load_delays()
    hop = sa.hop_table(SIDE)
    r = d % k

    # r = k-1 is the class that becomes realisable one step late: d = kH + k-1,
    # so d+1 = k(H+1).  Draw ONE permutation and take its prefix, so a smaller
    # frac is a strict subset of a larger one and the two are comparable.
    target_r = k - 1
    idx = np.nonzero((r == target_r).ravel())[0]
    n_pick = int(np.ceil(frac * idx.size))
    rng = np.random.default_rng(seed)
    perm = rng.permutation(idx)
    picked = np.zeros(d.size, dtype=bool)
    picked[perm[:n_pick]] = True
    picked = picked.reshape(d.shape)

    hs = d // k                              # r=0 -> d/k
    hs[picked] = (d[picked] + 1) // k        # picked r=k-1 -> (d+1)/k = H+1

    eligible = ((r == 0) | picked) & (hs >= 1) & (hs <= HMAX)
    d_target = np.where(picked, d + 1, d)
    assert np.array_equal((k * hs)[eligible], d_target[eligible]), \
        "k*H* != target on eligible"
    return d, hop, hs, eligible, picked, d_target


def anneal_cap(assign, hop, hs, eligible, iters, T0, damp, cap, seed=0):
    """Swap + relocate under a hard per-core capacity.

    cap == per-core population (256/64 = 4) makes every relocate impossible, so
    drawing one would waste half the budget on a guaranteed no-op; skip it.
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


def run(k, cap, frac=FRAC):
    d, hop, hs, eligible, picked, d_target = build(k, frac=frac)
    n_elig = int(eligible.sum())
    n_r0 = int(((d % k == 0) & eligible).sum())
    n_pick = int((picked & eligible).sum())

    print(f"\n=== mix  k={k}  cap={cap}/core ===", flush=True)
    print(f"  r={k-1} total      : {int(((d % k) == (k-1)).sum()):,}", flush=True)
    print(f"  eligible          : {n_elig:,}  (= r0 {n_r0:,} + picked {n_pick:,})",
          flush=True)
    print(f"  H* range          : {int(hs[eligible].min())}..{int(hs[eligible].max())}",
          flush=True)

    per_core = sa.N_HIDDEN // (SIDE * SIDE)
    start = sa.construct(hs.clip(min=0), eligible, SIDE, per_core, seed=0)
    H0 = hop[start[:, None], start[None, :]]
    s0 = int((eligible & (H0 == hs)).sum())
    print(f"  constructed       : {s0:,} ({100*s0/n_elig:.1f}%)", flush=True)
    assert np.bincount(start, minlength=SIDE * SIDE).max() <= cap

    best, best_s = start, s0
    for r in range(RESTARTS):
        t0 = time.time()
        asg, s = anneal_cap(start.copy(), hop, hs, eligible, ITERS, 6.0, 0.999995, cap, seed=r)
        H = hop[asg[:, None], asg[None, :]]
        s_chk = int((eligible & (H == hs)).sum())
        assert s == s_chk, f"score drift {s} vs {s_chk}"
        load = np.bincount(asg, minlength=SIDE * SIDE)
        assert load.max() <= cap, f"capacity violated: {load.max()} > {cap}"
        print(f"  restart {r+1}: {s:,} ({100*s/n_elig:5.1f}%)  max load {load.max()}  "
              f"cores {int((load>0).sum())}  {time.time()-t0:5.1f}s", flush=True)
        if s > best_s:
            best_s, best = s, asg

    H = hop[best[:, None], best[None, :]]
    absorbed = eligible & (H == hs)
    n_abs = int(absorbed.sum())
    assert np.array_equal((k * hs)[absorbed], d_target[absorbed])
    assert n_abs == best_s

    a_r0 = int((absorbed & (d % k == 0)).sum())
    a_pick = int((absorbed & picked).sum())
    load = np.bincount(best, minlength=SIDE * SIDE)

    print(f"\n  absorbed {n_abs:,} / {n_elig:,} = {100*n_abs/n_elig:.1f}% of eligible, "
          f"{100*n_abs/d.size:.1f}% of all", flush=True)
    print(f"    r=0 exact       : {a_r0:,} / {n_r0:,}", flush=True)
    print(f"    picked r={k-1} (+1): {a_pick:,} / {n_pick:,}", flush=True)
    print(f"  bits saved {n_abs*6:,} of {d.size*6:,}", flush=True)
    print(f"  mean hop {H[eligible].mean():.3f}   cores {int((load>0).sum())}/64  "
          f"max load {load.max()}", flush=True)

    stem = f"placement_k{k}_mix{int(round(frac*100))}pct_cap{cap}_retrained"
    np.savez(OUT / f"{stem}.npz", assign=best, absorbed=absorbed, hstar=hs,
             delays=d, hop=hop, eligible=eligible, picked=picked,
             d_target=d_target, load=load)
    with open(OUT / f"{stem}.json", "w", encoding="utf-8") as fh:
        json.dump({"k": k, "cap": cap, "frac": frac, "iters": ITERS,
                   "restarts": RESTARTS, "mode": "mix",
                   "eligible": n_elig, "n_r0": n_r0, "n_picked": n_pick,
                   "absorbed": n_abs, "absorbed_r0": a_r0, "absorbed_picked": a_pick,
                   "rate_of_eligible": n_abs / n_elig,
                   "rate_of_all": n_abs / d.size, "bits_saved": int(n_abs * 6),
                   "mean_hop": float(H[eligible].mean()),
                   "cores_used": int((load > 0).sum()), "max_load": int(load.max()),
                   "delays_source": "checkpoints/delay_T100/final_delays.npz",
                   "delay_max": int(d.max()), "delay_mean": float(d.mean())}, fh, indent=2)
    print(f"  saved -> {stem}", flush=True)
    return n_abs, n_elig, n_pick, a_pick


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--frac", type=float, default=None)
    ap.add_argument("--k", type=int, default=None)
    ap.add_argument("--cap", type=int, default=None)
    a = ap.parse_args()

    # Single-combination mode, for the parallel driver: one process per (frac, k, cap).
    if a.frac is not None and a.k is not None and a.cap is not None:
        run(a.k, a.cap, a.frac)
        raise SystemExit(0)
    if any(v is not None for v in (a.frac, a.k, a.cap)):
        raise SystemExit("--frac, --k and --cap must be given together")

    # Serial sweep over every (frac, k, cap).
    t0 = time.time()
    res = {}
    for frac in FRACS:
        print("\n" + "#" * 84)
        print(f"# frac = {frac:.0%}")
        print("#" * 84)
        for k, cap in CASES:
            res[(frac, k, cap)] = run(k, cap, frac)

    print("\n" + "=" * 96)
    print(f"{'frac':>6}{'k':>3}{'cap':>6}{'absorbed':>11}{'eligible':>11}{'% elig':>9}"
          f"{'bits':>11}{'picked':>9}{'picked absorbed':>17}")
    print("-" * 96)
    for (frac, k, cap), (av, e, npk, apk) in res.items():
        print(f"{frac:>5.0%}{k:>3}{cap:>6}{av:>11,}{e:>11,}{100*av/e:>8.1f}%"
              f"{av*6:>11,}{npk:>9,}{apk:>17,}")
    print(f"\nwall time {time.time()-t0:.0f}s")
