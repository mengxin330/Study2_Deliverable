"""Vectorised incremental scoring for the placement annealer.

State is kept as a boolean matrix `realized[i, j]` = "connection (i,j) is eligible
and its realised hop equals H*".  The score is just its sum.

Swapping the cores of neurons a and b can only change four slices:

    realized[a, :]   realized[:, a]   realized[b, :]   realized[:, b]

Each slice is one vectorised comparison over 256 entries, so a swap costs four
256-element numpy operations instead of 512 Python-level tests.
"""
from __future__ import annotations

import pathlib

import numpy as np


def realised_matrix(assign, hop, hs, eligible):
    H = hop[assign[:, None], assign[None, :]]
    return eligible & (H == hs)


def refresh(i, assign, hop, hs, eligible, realised):
    """Recompute row i and column i of the realised matrix."""
    r = assign[i]
    realised[i, :] = eligible[i] & (hop[r, assign] == hs[i])
    realised[:, i] = eligible[:, i] & (hop[assign, r] == hs[:, i])


def anneal_fast(assign, hop, hs, eligible, iters, T0, damp, seed=0, log_every=0):
    """Same search as placement_sa.anneal but with vectorised incremental cost."""
    rng = np.random.default_rng(seed)
    n = assign.shape[0]
    realised = realised_matrix(assign, hop, hs, eligible)
    cur = int(realised.sum())
    best, best_s = assign.copy(), cur
    T = T0

    for step in range(iters):
        a = int(rng.integers(0, n))
        b = int(rng.integers(0, n))
        if assign[a] == assign[b]:
            T *= damp
            continue

        rows = (a, b)
        before = int(realised[a, :].sum() + realised[:, a].sum()
                     + realised[b, :].sum() + realised[:, b].sum())
        # the four slices double count the two entries between a and b
        before -= int(realised[a, a] + realised[b, b] + realised[a, b] + realised[b, a])

        ca, cb = assign[a], assign[b]
        assign[a], assign[b] = cb, ca
        for i in rows:
            r = assign[i]
            realised[i, :] = eligible[i] & (hop[r, assign] == hs[i])
            realised[:, i] = eligible[:, i] & (hop[assign, r] == hs[:, i])

        after = int(realised[a, :].sum() + realised[:, a].sum()
                    + realised[b, :].sum() + realised[:, b].sum())
        after -= int(realised[a, a] + realised[b, b] + realised[a, b] + realised[b, a])

        delta = after - before
        if delta >= 0 or rng.random() < np.exp(delta / max(T, 1e-9)):
            cur += delta
            if cur > best_s:
                best_s, best = cur, assign.copy()
        else:
            assign[a], assign[b] = ca, cb
            for i in rows:
                r = assign[i]
                realised[i, :] = eligible[i] & (hop[r, assign] == hs[i])
                realised[:, i] = eligible[:, i] & (hop[assign, r] == hs[:, i])
        T *= damp
        if log_every and step % log_every == 0:
            print(f"    step {step:>7}  T={T:7.3f}  matched {best_s:,}")

    return best, best_s
