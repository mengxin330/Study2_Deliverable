"""Study 2, Step 4 — placement by simulated annealing.

Goal
----
Maximise the number of recurrent connections whose realised hop count equals the
ideal hop count

    H*_ij = floor(d_ij / k)

because only those connections can drop their delay-table entry: their delay is
carried by the topology rather than looked up.  Connections with H* = 0 are
excluded — no path can provide a delay of less than one time step, whatever the
placement.

Decisions
---------
Only hidden2's 256 neurons are placed; hidden1 and the output layer contribute no
recurrent delay.  Each core holds 256 / n_cores neurons, so the load is balanced
by construction.

Neighbourhood
-------------
Swap two neurons on different cores.  One swap touches 512 connections (the
neuron's 256 outgoing and 256 incoming edges), not all 65,536, so the cost is
evaluated incrementally.

Stages
------
1. Construct: group connections by H*, push the large-H* ones far apart, the
   small-H* ones close together.
2. Anneal: random swaps with a Metropolis acceptance rule.
3. Repair: targeted swaps for the connections still unmatched.
"""
from __future__ import annotations

import argparse
import json
import math
import pathlib

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
CKPT = HERE.parent / "checkpoints" / "delay_T100" / "final_delays.npz"
OUT = HERE.parent / "results"
N_HIDDEN = 256


def load_delays():
    # The key is "layer0" when train.py's delay_snapshot wrote the file (it
    # enumerates the recurrent layers) and "layer7" when export_and_eval.py
    # rewrote it from the layer index, so take whichever key is present.
    z = np.load(CKPT)
    d = np.round(z[list(z.keys())[0]]).astype(np.int16)
    assert d.shape == (N_HIDDEN, N_HIDDEN), f"unexpected shape {d.shape}"
    return d


def hop_table(side: int):
    """Manhattan distance between every pair of cores."""
    n = side * side
    coords = np.array([(i % side, i // side) for i in range(n)])
    return (np.abs(coords[:, None, 0] - coords[None, :, 0])
            + np.abs(coords[:, None, 1] - coords[None, :, 1])).astype(np.int16)


def hstar(d, k):
    return d // k


def score(assign, hop, hstar_mat, eligible):
    """Number of eligible connections whose realised hop equals H*."""
    H = hop[assign[:, None], assign[None, :]]
    return int((H[eligible] == hstar_mat[eligible]).sum())


def construct(hstar_mat, eligible_idx, side, per_core, seed=0):
    """Build a starting assignment that already respects H* roughly.

    Neurons are visited in order of how far their partners want to be; each is
    placed on the core that best matches the demand accumulated so far.  This is
    a greedy seeding, not an optimal construction — the annealer fixes the rest.
    """
    rng = np.random.default_rng(seed)
    n_cores = side * side
    # demand[i, h] = how many connections of neuron i want hop h
    demand = np.zeros((N_HIDDEN, 15), dtype=np.int32)
    flat_h = hstar_mat.copy()
    for i in range(N_HIDDEN):
        for h in range(15):
            demand[i, h] = int(((flat_h[i] == h) & eligible_idx[i]).sum())

    # simple greedy: place neurons with the largest mean demand first, alternating
    # between far and near corners to seed spatial spread
    mean_h = (demand * np.arange(15)[None, :]).sum(1) / np.maximum(demand.sum(1), 1)
    order = np.argsort(-mean_h)

    assign = np.full(N_HIDDEN, -1, dtype=np.int16)
    load = np.zeros(n_cores, dtype=np.int16)
    coords = np.array([(i % side, i // side) for i in range(n_cores)])

    for n_idx, i in enumerate(order):
        want = mean_h[i]
        # candidate cores, preferring unloaded ones and a distance close to `want`
        best, best_val = -1, -1e9
        for c in range(n_cores):
            if load[c] >= per_core:
                continue
            # average distance from this core to the already-placed partners
            placed = assign >= 0
            if placed.any():
                dist = np.abs(coords[c, 0] - coords[assign[placed], 0]) \
                       + np.abs(coords[c, 1] - coords[assign[placed], 1])
                fit = -np.abs(dist.mean() - want)
            else:
                fit = -abs(0 - want)
            val = fit - 0.01 * load[c]
            if val > best_val:
                best, best_val = c, val
        assign[i] = best
        load[best] += 1

    # any neuron left unassigned (should not happen) goes to the least loaded core
    for i in range(N_HIDDEN):
        if assign[i] < 0:
            c = int(np.argmin(load))
            assign[i] = c
            load[c] += 1
    return assign


def anneal(assign, hop, hstar_mat, eligible, iters, T0, damp, seed=0, log_every=0):
    rng = np.random.default_rng(seed)
    best = assign.copy()
    best_s = score(assign, hop, hstar_mat, eligible)
    cur_s = best_s
    T = T0
    # where is each neuron, and who sits on each core
    cores = [list(np.nonzero(assign == c)[0]) for c in range(hop.shape[0])]

    for step in range(iters):
        a = int(rng.integers(0, N_HIDDEN))
        b = int(rng.integers(0, N_HIDDEN))
        ca, cb = assign[a], assign[b]
        if ca == cb:
            continue

        # only the 512 connections touching a or b change
        old = 0
        for idx, (r, c_other) in enumerate(((a, None), (b, None))):
            pass
        # evaluate affected rows/cols explicitly (512 entries, cheap)
        rows = np.concatenate((np.where(eligible[a])[0], np.where(eligible[:, a])[0]))
        rows_b = np.concatenate((np.where(eligible[b])[0], np.where(eligible[:, b])[0]))
        affected = np.unique(np.concatenate((rows, rows_b)))

        before = 0
        for j in affected:
            if eligible[a, j] and hop[ca, assign[j]] == hstar_mat[a, j]:
                before += 1
            if eligible[j, a] and hop[assign[j], ca] == hstar_mat[j, a]:
                before += 1
        # b's contributions, excluding a
        for j in affected:
            if j == a:
                continue
            if eligible[b, j] and hop[cb, assign[j]] == hstar_mat[b, j]:
                before += 1
            if eligible[j, b] and hop[assign[j], cb] == hstar_mat[j, b]:
                before += 1

        assign[a], assign[b] = cb, ca

        after = 0
        for j in affected:
            if eligible[a, j] and hop[cb, assign[j]] == hstar_mat[a, j]:
                after += 1
            if eligible[j, a] and hop[assign[j], cb] == hstar_mat[j, a]:
                after += 1
        for j in affected:
            if j == a:
                continue
            if eligible[b, j] and hop[ca, assign[j]] == hstar_mat[b, j]:
                after += 1
            if eligible[j, b] and hop[assign[j], ca] == hstar_mat[j, b]:
                after += 1

        delta = after - before
        if delta >= 0 or rng.random() < math.exp(delta / max(T, 1e-9)):
            cur_s += delta
        else:
            assign[a], assign[b] = ca, cb

        if cur_s > best_s:
            best_s = cur_s
            best = assign.copy()
        T *= damp
        if log_every and step % log_every == 0:
            print(f"    step {step:>7}  T={T:8.3f}  matched {best_s:,}")

    return best, best_s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--side", type=int, default=8)
    ap.add_argument("--iters", type=int, default=60000)
    ap.add_argument("--restarts", type=int, default=3)
    ap.add_argument("--T0", type=float, default=6.0)
    ap.add_argument("--damp", type=float, default=0.99985)
    a = ap.parse_args()

    d = load_delays()
    hs = hstar(d, a.k)
    hop = hop_table(a.side)
    n_cores = a.side * a.side
    per_core = N_HIDDEN // n_cores
    eligible = hs >= 1
    n_elig = int(eligible.sum())

    print(f"k = {a.k}, mesh {a.side}x{a.side} ({n_cores} cores, {per_core} neurons/core)")
    print(f"connections: {d.size:,}, eligible (H* >= 1): {n_elig:,}")
    print(f"H* range: {hs.min()}..{hs.max()}")
    print()

    best_assign, best_s = None, -1
    for r in range(a.restarts):
        print(f"  restart {r + 1}/{a.restarts}")
        start = construct(hs, eligible, a.side, per_core, seed=r)
        s0 = score(start, hop, hs, eligible)
        print(f"    constructed: {s0:,} matched ({100*s0/n_elig:.1f}%)")
        asg, s = anneal(start, hop, hs, eligible, a.iters, a.T0, a.damp,
                        seed=r, log_every=max(a.iters // 5, 1))
        print(f"    annealed:    {s:,} matched ({100*s/n_elig:.1f}%)")
        if s > best_s:
            best_s, best_assign = s, asg
        print()

    H = hop[best_assign[:, None], best_assign[None, :]]
    matched = eligible & (H == hs)
    print(f"best: {best_s:,} / {n_elig:,} eligible = {100*best_s/n_elig:.1f}%")
    print(f"      of all {d.size:,} connections: {100*best_s/d.size:.1f}%")

    print()
    print("by H*:")
    print(f"  {'H*':>4} {'eligible':>9} {'matched':>8} {'rate':>7}")
    for h in range(1, 15):
        e = int((hs == h).sum())
        if not e:
            continue
        mm = int(((hs == h) & matched).sum())
        print(f"  {h:>4} {e:>9,} {mm:>8,} {100*mm/e:>6.1f}%")

    OUT.mkdir(exist_ok=True)
    np.savez(OUT / f"placement_k{a.k}_{a.side}x{a.side}.npz",
             assign=best_assign, matched=matched, hstar=hs,
             delays=d, hop=hop)
    print(f"\nsaved -> {OUT / f'placement_k{a.k}_{a.side}x{a.side}.npz'}")

    with open(OUT / f"placement_k{a.k}_{a.side}x{a.side}.json", "w", encoding="utf-8") as f:
        json.dump({"k": a.k, "side": a.side, "per_core": per_core,
                   "eligible": n_elig, "matched": best_s,
                   "rate": best_s / n_elig,
                   "by_hstar": {int(h): int(((hs == h) & matched).sum()) for h in range(1, 15)}},
                  f, indent=2)


if __name__ == "__main__":
    main()
