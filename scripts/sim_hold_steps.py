"""Step-level hold-slot simulation with congestion and overflow.

Two-scale decomposition
-----------------------
Transit through one router takes ~7,481 cycles (3.74 us) while one time step is
28,000,000 cycles (14 ms) — a ratio of 2.7e-4.  Even the longest path (12 hops,
44.9 us) stays inside 0.32 % of a step.  A packet therefore cannot slip across a
step boundary because of transit, so the two scales are modelled separately:

  * transit      -> ns scale, measured by sim_step5_double.py
  * hold + queue -> integer steps, modelled here

This script never simulates cycles.

Model
-----
A "group" is one (source neuron, target core, delay) triple — one packet's worth
of connections.  Each spike of that source neuron produces one packet instance.

The packet leaves the source core at the spike step, then visits path[1..H].  At
path[h] it occupies one hold slot for exactly k steps, so H holds give k*H = d
steps of delay and it is delivered at launch + d.

A router has CAP slots.  If a packet wants a slot and all are taken it retries
the next step, and that lateness carries into every later hop.

Usage
-----
    python sim_hold_steps.py            # all samples
    python sim_hold_steps.py 20         # first 20
"""
from __future__ import annotations

import collections
import json
import pathlib
import sys
import time

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

from net.topology import Mesh

SIDE = 8
K = 3
CAP = 640
FLIT_BITS = 32
T = 100

R = pathlib.Path(r"C:\Users\yangz\Desktop\deepseek工位\Study2_Deliverable\results")
S = pathlib.Path(r"C:\Users\yangz\Desktop\deepseek工位\Study1_Deliverable_v2"
                 r"\checkpoints\spikes\spikes_delay_T100.npz")


def build_groups(stem, k=K, side=SIDE, include_immediate=True):
    """[(src_neuron, path, H, d, hold)] — one entry per packet the chip sends.

    Two kinds, because delay-as-route does not replace the baseline traffic:

      hold   one per (target core, d_target) among ABSORBED connections.
             d = k*H, hold = k.  Carries its delay in the path length.

      immediate   one per target core among the connections that are NOT
             absorbed.  d = 0 (the whole path fits inside one step -- transit
             is 3.7 us against a 14 ms step), hold = 0, node delay comes from
             the local table as before.

    A source neuron whose targets straddle both kinds sends both packets; in
    this placement all 256 do.
    """
    z = np.load(R / f"{stem}.npz")
    ab = z["absorbed"]
    d_post = (z["d_target"].astype(np.int32) if "d_target" in z.files
              else (k * z["hstar"]).astype(np.int32))
    hs, assign = z["hstar"], z["assign"]
    assert np.array_equal(d_post[ab], (k * hs)[ab])

    topo = Mesh(side)
    groups = []
    n_hold = n_imm = 0

    for i in range(assign.size):
        src_core = int(assign[i])
        tgt_abs = np.nonzero(ab[i])[0]
        tgt_all = np.arange(assign.size)

        # ---- hold packets: absorbed connections, grouped by (core, d) ----
        seen = set()
        for j in tgt_abs.tolist():
            dst_core = int(assign[j])
            d = int(d_post[i][j])
            if (dst_core, d) in seen:
                continue
            seen.add((dst_core, d))
            path = topo.path_rd(src_core, dst_core)
            if path is None or len(path) < 2:
                continue
            assert len(path) - 1 == int(hs[i][j])
            groups.append((i, tuple(path), len(path) - 1, d, k))
            n_hold += 1

        if not include_immediate:
            continue

        # ---- immediate packets: one per target core that has at least one
        #      surviving (non-absorbed) connection ----
        # Do NOT subtract the cores that also carry absorbed connections: Mehdi's
        # "the other connections to the same core still need the immediate
        # packet" means such a core needs BOTH a hold packet and an immediate one.
        cores_imm = {int(assign[j]) for j in tgt_all.tolist() if not ab[i][j]}
        for dst_core in sorted(cores_imm):
            path = topo.path_rd(src_core, dst_core)
            if path is None or len(path) < 2:
                continue
            groups.append((i, tuple(path), len(path) - 1, 0, 0))
            n_imm += 1

    return groups, n_hold, n_imm


def simulate(spikes_by_neuron, groups, k=K, cap=CAP, n_cores=SIDE * SIDE,
             slack=600):
    """One inference.

    spikes_by_neuron: {neuron: [step, ...]}
    Returns a dict with arrival / designed offsets and per-router peaks.
    """
    n_g = len(groups)

    # ---- expand groups x spike occurrences into packet instances ----
    g_src = [g[0] for g in groups]
    g_path = [g[1] for g in groups]
    g_H = [g[2] for g in groups]
    g_d = [g[3] for g in groups]
    g_hold = [g[4] for g in groups]

    inst_group = []
    inst_launch = []
    for gi in range(n_g):
        for s in spikes_by_neuron.get(g_src[gi], ()):
            inst_group.append(gi)
            inst_launch.append(s)
    n_i = len(inst_group)
    if n_i == 0:
        return None

    inst_group = np.asarray(inst_group, dtype=np.int32)
    launch = np.asarray(inst_launch, dtype=np.int32)
    H = np.asarray([g_H[g] for g in inst_group], dtype=np.int32)
    d = np.asarray([g_d[g] for g in inst_group], dtype=np.int32)
    hold = np.asarray([g_hold[g] for g in inst_group], dtype=np.int32)
    path = [g_path[g] for g in inst_group]
    is_hold = hold > 0

    hop = np.zeros(n_i, dtype=np.int32)          # routers entered so far
    ready = np.full(n_i, -1, dtype=np.int32)     # step when it may try again
    arrival = np.full(n_i, -1, dtype=np.int32)

    t_end = int(launch.max() + d.max()) + slack
    occ = np.zeros(n_cores, dtype=np.int32)
    peak = np.zeros(n_cores, dtype=np.int32)

    release_at = collections.defaultdict(list)   # step -> [(inst, router)]
    try_at = collections.defaultdict(list)       # step -> [inst]

    for inst in range(n_i):
        try_at[int(launch[inst])].append(inst)

    overflow_events = 0
    overflow_packets = 0
    # total flits held across all routers, recorded every step.  This is what
    # "peak hold occupancy" means at chip level; the per-router array answers a
    # different question (each router's own worst moment).
    chip_sum = np.zeros(t_end, dtype=np.int32)

    for step in range(t_end):
        # 1. release: packets whose k steps are up
        for inst, r in release_at.pop(step, ()):
            occ[r] -= 1
            hop[inst] += 1
            if hop[inst] == H[inst]:
                arrival[inst] = step      # delivered at the destination router
            else:
                try_at[step].append(inst)

        # 2. packets that were blocked last step are in try_at[step] too
        want = collections.defaultdict(list)
        for inst in try_at.pop(step, ()):
            if hop[inst] >= H[inst]:
                continue
            want[path[inst][hop[inst] + 1]].append(inst)

        # 3. allocate slots
        for r, plist in want.items():
            space = int(cap - occ[r])
            if space <= 0:
                overflow_events += 1
                overflow_packets += len(plist)
                try_at[step + 1].extend(plist)
                continue
            take = plist[:space]
            late = plist[space:]
            if late:
                overflow_events += 1
                overflow_packets += len(late)
                try_at[step + 1].extend(late)
            for inst in take:
                occ[r] += 1
                if occ[r] > peak[r]:
                    peak[r] = occ[r]
                # hold packets stay k steps; immediate packets leave next step
                release_at[step + max(int(hold[inst]), 1)].append((inst, r))

        chip_sum[step] = int(occ.sum())

    return {
        "arrival": arrival,
        "launch": launch,
        "designed": launch + d,
        "is_hold": is_hold,
        "inst_group": inst_group,
        "inst_path": path,
        "peak_occ": peak,
        "chip_sum": chip_sum,
        "overflow_events": overflow_events,
        "overflow_packets": overflow_packets,
        "n_instances": n_i,
    }


def main():
    n_lim = int(sys.argv[1]) if len(sys.argv) > 1 else None
    stem = sys.argv[2] if len(sys.argv) > 2 else "placement_k3_double100pct_cap16_retrained"

    t0 = time.time()
    groups, n_hold, n_imm = build_groups(stem)
    print(f"placement {stem}")
    print(f"groups    {len(groups):,}  (hold {n_hold:,} + immediate {n_imm:,})")

    sp = np.load(S)
    keep = sp["layer"] == 1
    neu, tt, samp = sp["neuron"][keep], sp["time_step"][keep], sp["sample"][keep]
    n_samp = int(samp.max()) + 1
    idx = range(n_samp) if n_lim is None else range(min(n_lim, n_samp))
    print(f"samples   {len(list(idx))} of {n_samp}")

    d_hold, d_imm = [], []
    peak_all = np.zeros(SIDE * SIDE, dtype=np.int32)
    ov_ev = ov_pk = tot_inst = never = 0
    per_routers = []

    for si in idx:
        m = samp == si
        by_neuron = collections.defaultdict(list)
        for n, t in zip(neu[m].tolist(), tt[m].tolist()):
            by_neuron[n].append(t)
        res = simulate(by_neuron, groups)
        if res is None:
            continue
        arr, des = res["arrival"], res["designed"]
        ok = arr >= 0
        dv = (arr - des).astype(np.int32)
        d_hold.append(dv[ok & res["is_hold"]])
        d_imm.append(dv[ok & ~res["is_hold"]])
        never += int((~ok).sum())
        peak_all = np.maximum(peak_all, res["peak_occ"])
        per_routers.append(res["peak_occ"])
        ov_ev += res["overflow_events"]
        ov_pk += res["overflow_packets"]
        tot_inst += res["n_instances"]

    delta = np.concatenate(d_hold) if d_hold else np.zeros(0, dtype=np.int32)
    delta_imm = np.concatenate(d_imm) if d_imm else np.zeros(0, dtype=np.int32)
    dt = time.time() - t0

    print(f"\nfinished in {dt:.1f}s")
    print(f"  instances        {tot_inst:,}")
    print(f"  delivered        {delta.size:,}")
    print(f"  never delivered  {never:,}")
    print(f"  overflow events  {ov_ev:,}")
    print(f"  congested pkts   {ov_pk:,}  ({100*ov_pk/max(tot_inst,1):.2f} %)")
    print()
    print("=== arrival offset  delta = actual - designed  (steps) ===")
    if delta.size:
        for q in (0, 50, 90, 95, 99, 99.9, 100):
            print(f"  p{q:<5}{np.percentile(delta, q):>9.1f}")
        print(f"  mean {delta.mean():>8.3f}   std {delta.std():.3f}")
        print(f"  delta == 0  {int((delta == 0).sum()):>9,}  "
              f"({100*(delta == 0).mean():.2f} %)")
    print()
    print(f"=== per-router peak (capacity {CAP}) ===")
    print(f"  max {int(peak_all.max()):,}   mean {peak_all.mean():.0f}   "
          f"routers at capacity {int((peak_all >= CAP).sum())}/64")
    for q in (50, 90, 99, 100):
        v = np.percentile(peak_all, q)
        print(f"  p{q:<4}{v:>9,.0f} flits  ({100*v/CAP:>5.1f} %)")

    out = {
        "placement": stem,
        "k": K,
        "cap": CAP,
        "flit_bits": FLIT_BITS,
        "n_groups": len(groups),
        "samples": len(list(idx)),
        "instances": tot_inst,
        "delivered": int(delta.size),
        "never_delivered": never,
        "overflow_events": ov_ev,
        "congested_packets": ov_pk,
        "delta": {
            "mean": float(delta.mean()) if delta.size else None,
            "std": float(delta.std()) if delta.size else None,
            "zero_fraction": float((delta == 0).mean()) if delta.size else None,
            "percentiles": {f"p{q}": float(np.percentile(delta, q))
                            for q in (0, 50, 90, 95, 99, 99.9, 100)}
            if delta.size else None,
        },
        "per_router_peak": [int(x) for x in peak_all],
    }
    dst = R / "hold_steps_sim.json"
    dst.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nwritten -> {dst}")


if __name__ == "__main__":
    main()
