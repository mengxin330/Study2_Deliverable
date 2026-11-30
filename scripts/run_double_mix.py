"""Two-layer mix: all r=2 shifted by 1, then a slice of r=1 shifted by 2.

With k=3 the residue classes are

    r=0 : d = 3H       already exact
    r=1 : d = 3H + 1   needs +2 to become 3(H+1)
    r=2 : d = 3H + 2   needs +1 to become 3(H+1)

Layer 1 takes every r=2 connection (the single-layer scan already showed this
costs nothing in accuracy at 100 %).  Layer 2 takes a nested slice of the r=1
class, each shifted by 2 steps rather than 1.

The two layers cannot overlap: after layer 1 those r=2 entries have residue 0,
so the r=1 selection made afterwards is disjoint by construction.

Usage (from Study2_Deliverable/scripts):
    python run_double_mix.py --frac 0.10
    python run_double_mix.py --frac 0.10 --cap 16 --restarts 5 --iters 1000000
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np

import placement_sa as sa
from run_mix_caps import SIDE, anneal_cap

K = 3
HMAX = 14
SEED = 0


def build(frac, seed=SEED):
    """Target matrix for the doubled mix.  Layer 1 is always the full r=2 class."""
    d = sa.load_delays()
    hop = sa.hop_table(SIDE)
    r = d % K

    layer1 = (r == 2)                                   # every r=2 gets +1
    d_after1 = d.astype(np.int64) + layer1.astype(np.int64)

    idx_r1 = np.nonzero((r == 1).ravel())[0]            # nested slice of r=1
    n_pick = int(np.ceil(frac * idx_r1.size))
    rng = np.random.default_rng(seed)
    perm = rng.permutation(idx_r1)
    layer2 = np.zeros(d.size, dtype=bool)
    layer2[perm[:n_pick]] = True
    layer2 = layer2.reshape(d.shape)

    d_target = d_after1 + (2 * layer2).astype(np.int64)

    hs = d_target // K
    touched = layer1 | layer2
    eligible = (touched | (r == 0)) & (hs >= 1) & (hs <= HMAX)
    assert np.array_equal((K * hs)[eligible], d_target[eligible]), \
        "k*H* != target on eligible"

    return d, hop, hs, eligible, layer1, layer2, d_target


def score_of(assign, hop, hs, eligible):
    H = hop[assign[:, None], assign[None, :]]
    return eligible & (H == hs)


def run(frac, cap=16, restarts=5, iters=1_000_000, T0=2.0, damp=0.985):
    d, hop, hs, eligible, layer1, layer2, d_target = build(frac)
    n = d.shape[0]
    n_cores = hop.shape[0]
    per_core = n // n_cores
    n_elig = int(eligible.sum())

    n_l2_total = int(layer2.sum())
    n_l2_use = int((layer2 & eligible).sum())
    n_l1_use = int((layer1 & eligible).sum())
    n_r0_use = int(((d % K == 0) & eligible & ~layer1 & ~layer2).sum())

    print(f"=== double mix  k={K}  cap={cap}/core  frac_r1={frac:.0%} ===", flush=True)
    print(f"  r=0 total        : {int(((d % K) == 0).sum()):,}", flush=True)
    print(f"  r=1 total        : {int(((d % K) == 1).sum()):,}", flush=True)
    print(f"  r=2 total        : {int(layer1.sum()):,}", flush=True)
    print(f"  layer1 (all r=2) : {int(layer1.sum()):,} -> {n_l1_use:,} usable", flush=True)
    print(f"  layer2 ({frac:.0%} of r=1): {n_l2_total:,} -> {n_l2_use:,} usable", flush=True)
    print(f"  eligible         : {n_elig:,}  (= r0 {n_r0_use:,} + "
          f"L1 {n_l1_use:,} + L2 {n_l2_use:,})", flush=True)
    print(f"  H* range         : {int(hs[eligible].min())}..{int(hs[eligible].max())}", flush=True)

    assign0 = sa.construct(hs.clip(min=0), eligible, SIDE, per_core, seed=0)
    start = int(score_of(assign0, hop, hs, eligible).sum())
    print(f"  constructed      : {start:,} ({100*start/n_elig:.1f}%)", flush=True)

    best = (assign0, start)
    for s in range(restarts):
        t0 = time.time()
        assign, sc = anneal_cap(assign0.copy(), hop, hs, eligible,
                                iters, T0, damp, cap, seed=s)
        load = np.bincount(assign, minlength=n_cores)
        print(f"  restart {s+1}: {sc:,} ({100*sc/n_elig:5.1f}%)  "
              f"max load {int(load.max())}  cores {int((load>0).sum())}  "
              f"{time.time()-t0:.1f}s", flush=True)
        if sc > best[1]:
            best = (assign, sc)

    assign, score = best
    real = score_of(assign, hop, hs, eligible)
    a_r0 = int((real & ~layer1 & ~layer2).sum())
    a_l1 = int((real & layer1).sum())
    a_l2 = int((real & layer2).sum())
    load = np.bincount(assign, minlength=n_cores)

    print(flush=True)
    print(f"  absorbed {score:,} / {n_elig:,} = {100*score/n_elig:.1f}% of eligible, "
          f"{100*score/(n*n):.1f}% of all", flush=True)
    print(f"    r=0 (untouched) : {a_r0:,} / {n_r0_use:,}", flush=True)
    print(f"    layer1  r=2 (+1): {a_l1:,} / {n_l1_use:,}", flush=True)
    print(f"    layer2  r=1 (+2): {a_l2:,} / {n_l2_use:,}", flush=True)
    print(f"  bits saved {score*6:,} of {n*n*6:,}", flush=True)
    print(f"  mean hop {float(hop[assign[:,None], assign[None,:]][np.triu_indices(n,1)].mean()):.3f}  "
          f"cores {int((load>0).sum())}/{n_cores}  max load {int(load.max())}", flush=True)

    stem = f"placement_k{K}_double{int(round(frac*100))}pct_cap{cap}_retrained"
    out = sa.OUT
    out.mkdir(parents=True, exist_ok=True)
    np.savez(out / f"{stem}.npz",
             assign=assign, hop=hop, eligible=eligible, hstar=hs,
             d_target=d_target.astype(np.float32),
             layer1=layer1, layer2=layer2, absorbed=real, load=load, delays=d)
    meta = {
        "k": K, "cap": cap, "frac_r1": frac, "iters": iters, "restarts": restarts,
        "eligible": n_elig,
        "n_r0": n_r0_use, "n_layer1": n_l1_use, "n_layer2": n_l2_use,
        "n_layer2_touched": n_l2_total,
        "absorbed": score,
        "absorbed_r0": a_r0, "absorbed_layer1": a_l1, "absorbed_layer2": a_l2,
        "rate_of_eligible": score / n_elig,
        "rate_of_all": score / (n * n),
        "bits_saved": score * 6,
        "mean_hop": float(hop[assign[:, None], assign[None, :]][np.triu_indices(n, 1)].mean()),
        "cores_used": int((load > 0).sum()), "max_load": int(load.max()),
        "delays_source": "layer7",
        "delay_max": float(d.max()), "delay_mean": float(d.mean()),
    }
    (out / f"{stem}.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"  saved -> {stem}", flush=True)
    return score


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--frac", type=float, required=True,
                    help="fraction of the r=1 class to shift by 2")
    ap.add_argument("--cap", type=int, default=16)
    ap.add_argument("--restarts", type=int, default=5)
    ap.add_argument("--iters", type=int, default=1_000_000)
    a = ap.parse_args()
    t = time.time()
    run(a.frac, cap=a.cap, restarts=a.restarts, iters=a.iters)
    print(f"wall time {time.time()-t:.0f}s")
