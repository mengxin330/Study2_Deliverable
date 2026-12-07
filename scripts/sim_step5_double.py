"""Step 5 queueing simulation for the two-layer 100 % mix placement.

Same machinery as sim_step5.py, but reads the double-mix npz (which stores
`absorbed` instead of the old `matched`) and reports how far the worst packet
can slip relative to its designed slot.

Why that number matters: the delay-as-route argument assumes a packet arrives
inside the time step it was meant for.  One time step is 14 ms = 28,000,000
cycles at 2 GHz.  If the worst transit time is a few thousand cycles, the slip
is ~1e-4 of a step and cannot move a spike into the wrong slot.

Usage (from Study2_Deliverable/scripts):
    python sim_step5_double.py                # 20 samples
    python sim_step5_double.py 40             # more samples
"""
from __future__ import annotations

import json
import pathlib
import sys
import time

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "net_iq"))

from net_iq.iq_sim import simulate_network_iq
from net.topology import Mesh

RES = HERE.parent / "results"
SPIKES = (HERE.parent.parent / "Study1_Deliverable_v2" /
          "checkpoints" / "spikes" / "spikes_delay_T100.npz")

SIDE = 8
F_MHZ = 2000.0
STEP_NS = 14e6


def load_placement(frac=100):
    z = np.load(RES / f"placement_k3_double{frac}pct_cap16_retrained.npz")
    return z["assign"], z["absorbed"], z["hstar"], z["delays"], z["hop"]


def load_spikes(max_samples=None):
    z = np.load(SPIKES)
    sample, t, layer, neuron = z["sample"], z["time_step"], z["layer"], z["neuron"]
    keep = layer == 1                                    # hidden2
    sample, t, neuron = sample[keep], t[keep], neuron[keep]
    if max_samples is not None:
        m = sample < max_samples
        sample, t, neuron = sample[m], t[m], neuron[m]
    return sample, t, neuron


def build_messages(sample, t, neuron, assign, matched):
    """One message per (spike, absorbed target) that crosses a core boundary."""
    topo = Mesh(SIDE)
    msgs = []
    for s, tt, nid in zip(sample.tolist(), t.tolist(), neuron.tolist()):
        tgts = np.nonzero(matched[nid])[0]
        if tgts.size == 0:
            continue
        src = int(assign[nid])
        for j in tgts.tolist():
            dst = int(assign[j])
            if dst == src:
                continue
            msgs.append({"header": [dst], "path": topo.path_rd(src, dst),
                         "t": 0, "src": src, "dst": dst, "spike": nid})
    return msgs


def main():
    frac = 100
    n_samples = int(sys.argv[1]) if len(sys.argv) > 1 else 20
    assign, matched, hs, d, hop = load_placement(frac)
    sample, t, neuron = load_spikes(max_samples=n_samples)

    n_cross = 0
    for nid in range(256):
        tg = np.nonzero(matched[nid])[0]
        n_cross += int((assign[tg] != assign[nid]).sum())

    print(f"placement  : double{frac}pct / k=3 / cap=16")
    print(f"absorbed   : {int(matched.sum()):,} connections")
    print(f"cross-core : {n_cross:,} of them (same-core ones never touch the NoC)")
    print(f"samples    : {n_samples}  (spikes: {sample.size:,})")

    counts = np.bincount(t, minlength=100)
    step = int(np.argmax(counts))
    sel = t == step
    print(f"busiest step: t={step} with {int(sel.sum()):,} hidden2 spikes")

    msgs = build_messages(sample[sel], t[sel], neuron[sel], assign, matched)
    print(f"messages in that step: {len(msgs):,}")

    if not msgs:
        print("no messages; increase the sample count")
        return

    t0 = time.time()
    # One flit per message: a hidden-2 spike is 6-bit target core + 8-bit source
    # neuron + 1-bit value = 15 bit, which fits a 32-bit flit.  The header/payload
    # split was a BookSim-style pipeline-modelling choice, not a hardware limit.
    out = simulate_network_iq(msgs, n_nodes=SIDE * SIDE, topo=Mesh(SIDE),
                              n_ports=5, n_vc=16, vc_depth=8,
                              n_end=0, n_payload=1, header_in_payload=True,
                              record_occupancy=True)
    dt = time.time() - t0

    tr = np.array([m["delay"] for m in out["per_message"]
                   if m.get("delay") is not None], dtype=float)
    print(f"\nsimulated {out['cycles']:,} cycles in {dt:.1f}s")
    print(f"delivered {tr.size:,} / {len(msgs):,}, dropped {out['n_dropped']:,}")
    if tr.size == 0:
        return

    stats = {
        "placement": f"placement_k3_double{frac}pct_cap16_retrained",
        "n_absorbed": int(matched.sum()),
        "n_cross_core": n_cross,
        "n_messages": len(msgs),
        "n_delivered": int(tr.size),
        "n_dropped": int(out["n_dropped"]),
        "sim_cycles": int(out["cycles"]),
        "mean_cycles": float(tr.mean()),
        "p50": float(np.percentile(tr, 50)),
        "p95": float(np.percentile(tr, 95)),
        "p99": float(np.percentile(tr, 99)),
        "max_cycles": float(tr.max()),
        "peak_occupancy_flits": int(out.get("peak_occ", 0)),
    }
    for name, key in (("mean", "mean_cycles"), ("p50", "p50"), ("p95", "p95"),
                      ("p99", "p99"), ("max", "max_cycles")):
        cyc = stats[key]
        stats[f"{name}_ns"] = cyc / F_MHZ * 1000
        stats[f"{name}_over_step"] = stats[f"{name}_ns"] / STEP_NS
    stats["one_step_ns"] = STEP_NS

    print(f"\n{'quantile':<10}{'cycles':>12}{'ns':>12}{'fraction of one 14 ms step':>28}")
    for name, key in (("mean", "mean_cycles"), ("p50", "p50"), ("p95", "p95"),
                      ("p99", "p99"), ("max", "max_cycles")):
        c = stats[key]
        print(f"{name:<10}{c:>12,.0f}{c/F_MHZ*1000:>12.1f}"
              f"{c/F_MHZ*1000/STEP_NS:>28.2e}")
    print(f"\npeak buffer occupancy: {stats['peak_occupancy_flits']} flits "
          f"(capacity 64 cores x 5 ports x 128 = {64*5*128:,})")
    print(f"\nworst-case slip: {stats['max_ns']:.0f} ns = "
          f"{stats['max_over_step']:.2e} of a time step")

    dst = RES / f"sim_step5_double{frac}.json"
    dst.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(f"saved -> {dst.name}")


if __name__ == "__main__":
    main()
