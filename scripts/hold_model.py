"""Hold-slot storage model for delay-as-route.

Single source of truth for Problem 1.  Both `_hold_occupancy.py` (chip level)
and `_hold_per_router.py` (router level) call `compute()` — they must not
implement the arithmetic twice, because the previous duplication is exactly how
three separate口径 errors survived.

Model
-----
A packet leaves the source core at step t and is held k steps at each hop, so
the router at hop h holds it during [t + k(h-1), t + k*h).  Therefore

    occ[r, t] = k * sum_h  sum_i  spikes_i[t - k(h-1)] * A_h[i, r]

with A_h[i, r] = number of source-i packets whose h-th hop is router r.

Delay basis
-----------
The holding time is the POST-mix delay, `d_target`, which equals `k * hstar` on
the absorbed set:

    d_target[absorbed] == (k * hstar)[absorbed]     (verified True)

Using the pre-mix `delays` underestimates by 0.978 steps on average and, worse,
groups packets wrongly (7,576 groups instead of 5,445).

State
-----
"Restored": only the absorbed connections are routed; the other 56,122 stay as
trained and never enter the NoC, so they occupy no hold slot.  The loop over
`np.nonzero(absorbed[i])` enforces this.
"""
import json
import pathlib
import sys

import numpy as np

_HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))
sys.path.insert(0, str(_HERE.parent))

from net.topology import Mesh

WORKSPACE = _HERE.parent

DEFAULTS = dict(
    results_dir=WORKSPACE / "results",
    spikes=pathlib.Path(r"C:\Users\yangz\Desktop\deepseek工位\Study1_Deliverable_v2"
                        r"\checkpoints\spikes\spikes_delay_T100.npz"),
    placement="placement_k3_double100pct_cap16_retrained",
    k=3,
    side=8,
    cap=640,
    flit_bits=32,
    t_steps=100,
    table_bits_per_entry=6,
    flag_bits_per_entry=1,
)


def compute(stem=None, k=None, side=None, cap=None, flit_bits=None,
            t_steps=None, save=True, verbose=True):
    """Return per-router and chip-level hold occupancy for one placement."""
    c = dict(DEFAULTS)
    if stem is not None:
        c["placement"] = stem
    if k is not None:
        c["k"] = k
    if side is not None:
        c["side"] = side
    if cap is not None:
        c["cap"] = cap
    if flit_bits is not None:
        c["flit_bits"] = flit_bits
    if t_steps is not None:
        c["t_steps"] = t_steps

    K, SIDE, CAP, FB, TT = c["k"], c["side"], c["cap"], c["flit_bits"], c["t_steps"]
    n_cores = SIDE * SIDE

    z = np.load(c["results_dir"] / f"{c['placement']}.npz")
    ab = z["absorbed"]
    # Pure r=0 checkpoints have no `d_target` — their trained delays are already
    # multiples of k, so k*hstar reproduces them exactly.
    if "d_target" in z.files:
        d_post = z["d_target"].astype(np.int32)
    else:
        d_post = (K * z["hstar"]).astype(np.int32)
    hs = z["hstar"]
    assign = z["assign"]
    assert np.array_equal(d_post[ab], (K * hs)[ab]), "d_target != k*hstar on absorbed"

    topo = Mesh(SIDE)
    maxH = 0
    pairs = []
    for i in range(assign.size):
        tgt = np.nonzero(ab[i])[0]
        if tgt.size == 0:
            continue
        src_core = int(assign[i])
        seen = set()
        for j in tgt.tolist():
            dst_core = int(assign[j])
            d = int(d_post[i][j])
            if (dst_core, d) in seen:
                continue
            seen.add((dst_core, d))
            path = topo.path_rd(src_core, dst_core)
            if path is None or len(path) < 2:
                continue
            routers = path[1:]
            assert len(routers) == int(hs[i][j]), "path length != hstar"
            maxH = max(maxH, len(routers))
            pairs.append((i, routers))

    A_by_hop = np.zeros((maxH, assign.size, n_cores), dtype=np.float32)
    for i, routers in pairs:
        for h, r in enumerate(routers):
            A_by_hop[h, i, r] += 1.0

    sp = np.load(c["spikes"])
    keep = sp["layer"] == 1
    neu, tt, samp = sp["neuron"][keep], sp["time_step"][keep], sp["sample"][keep]
    n_samp = int(samp.max()) + 1

    C = np.zeros((n_samp, TT, assign.size), dtype=np.float32)
    np.add.at(C, (samp, tt, neu), 1.0)

    occ = np.zeros((n_samp, TT, n_cores), dtype=np.float32)
    for h in range(maxH):
        shift = K * h
        if shift >= TT:
            break
        delayed = np.zeros_like(C)
        delayed[:, shift:, :] = C[:, : TT - shift, :]
        occ += K * (delayed @ A_by_hop[h])

    per_router = occ.max(axis=(0, 1))
    tot = occ.sum(axis=2)
    per_router_time_mean = occ.mean(axis=(0, 1))

    saved_bits = int(ab.sum()) * c["table_bits_per_entry"]
    total_bits = assign.size * assign.size * c["table_bits_per_entry"]
    flag_bits = assign.size * assign.size * c["flag_bits_per_entry"]

    out = {
        "placement": c["placement"],
        "delay_basis": "post-mix d_target == k*hstar on the absorbed set",
        "state": "restored: absorbed routed, the rest stay local",
        "k": K,
        "absorbed": int(ab.sum()),
        "n_groups": len(pairs),
        "mean_H": float(np.mean([len(p) for _, p in pairs])),
        "max_H": int(maxH),
        "n_samples": n_samp,
        "capacity": {
            "flits_per_router": CAP,
            "routers": n_cores,
            "flits_total": CAP * n_cores,
            "flit_bits": FB,
            "kbit_per_router": CAP * FB / 1000,
            "kbit_total": CAP * n_cores * FB / 1000,
        },
        "chip": {
            "worst_flits": int(tot.max()),
            "worst_pct": 100 * float(tot.max()) / (CAP * n_cores),
            "mean_flits": float(tot.mean()),
            "mean_pct": 100 * float(tot.mean()) / (CAP * n_cores),
            "kbit_worst": int(tot.max()) * FB / 1000,
            "kbit_mean": float(tot.mean()) * FB / 1000,
        },
        "router": {
            "time_mean_max_flits": float(per_router_time_mean.max()),
            "time_mean_max_pct": 100 * float(per_router_time_mean.max()) / CAP,
            "peak_mean_flits": float(per_router.mean()),
            "peak_median_flits": float(np.median(per_router)),
            "peak_max_flits": int(per_router.max()),
            "peak_max_pct": 100 * float(per_router.max()) / CAP,
            "peak_max_kbit": int(per_router.max()) * FB / 1000,
            "routers_over_capacity": int((per_router >= CAP).sum()),
            "routers_total": n_cores,
            "percentiles": {f"p{p}": float(np.percentile(per_router, p))
                            for p in (50, 90, 95, 99, 100)},
        },
        "net_storage_kbit": {
            "table_total": total_bits / 1000,
            "table_saved": saved_bits / 1000,
            "hold_worst": -(int(tot.max()) * FB / 1000),
            "hold_mean": -(float(tot.mean()) * FB / 1000),
            "flag": -flag_bits / 1000,
            "net_worst": (saved_bits - int(tot.max()) * FB - flag_bits) / 1000,
            "net_mean": (saved_bits - float(tot.mean()) * FB - flag_bits) / 1000,
        },
    }

    if save:
        dst = c["results_dir"] / "hold_storage.json"
        dst.write_text(json.dumps(out, indent=2), encoding="utf-8")
        out["_written"] = str(dst)

    if verbose:
        print(f"placement {c['placement']}")
        print(f"  groups {out['n_groups']:,}   mean H {out['mean_H']:.3f}   max H {out['max_H']}")
        print()
        print("=== chip ===")
        print(f"  worst {out['chip']['worst_flits']:>8,} flits  {out['chip']['worst_pct']:>5.1f} %"
              f"   {out['chip']['kbit_worst']:>7.1f} kbit")
        print(f"  mean  {out['chip']['mean_flits']:>8,.0f} flits  {out['chip']['mean_pct']:>5.1f} %"
              f"   {out['chip']['kbit_mean']:>7.1f} kbit")
        print()
        print("=== router (capacity %d) ===" % CAP)
        print(f"  time-mean max {out['router']['time_mean_max_flits']:>7,.0f}  "
              f"{out['router']['time_mean_max_pct']:>5.1f} %")
        for p in ("p50", "p90", "p95", "p99", "p100"):
            v = out["router"]["percentiles"][p]
            print(f"  {p:<14}{v:>7,.0f}  {100*v/CAP:>5.1f} %")
        print(f"  over capacity {out['router']['routers_over_capacity']}/{out['router']['routers_total']}")
        print()
        n = out["net_storage_kbit"]
        print("=== net storage (kbit) ===")
        print(f"  table saved {n['table_saved']:>+9.3f}")
        print(f"  hold worst  {n['hold_worst']:>+9.3f}")
        print(f"  hold mean   {n['hold_mean']:>+9.3f}")
        print(f"  flag        {n['flag']:>+9.3f}")
        print(f"  NET worst   {n['net_worst']:>+9.3f}")
        print(f"  NET mean    {n['net_mean']:>+9.3f}")
        if save:
            print(f"\nwritten -> {out['_written']}")

    return out


if __name__ == "__main__":
    compute()
