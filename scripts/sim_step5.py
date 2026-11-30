"""Study 2, Step 5 — cycle-level simulation of the placed network.

What is simulated
-----------------
One time step of traffic at a time.  At T=100 a step is 14 ms = 28,000,000
cycles at 2 GHz, but almost all of it is idle: the 1,337 packets that a step
carries across the whole chip need only ~36,000 cycles to drain.  The simulator
is event-driven, so idle cycles cost nothing.

The hold slots are *not* simulated cycle by cycle.  A packet that takes the
hold path is held for k time steps, i.e. 84,000,000 cycles; instead of stepping
through them, the release step is recorded and the packet is injected then.  What
the cycle-level part measures is the *transit* time -- hops plus queueing -- which
is the only part that carries jitter.

What is reported
----------------
* transit time distribution (mean, p50, p95, p99, max), in cycles and in ns
* that distribution divided by one time step, which bounds how far a packet can
  slip relative to its designed slot
* peak buffer occupancy, which sizes the hold-slot storage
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
CKPT = HERE.parent / "checkpoints" / "delay_T100" / "final_delays.npz"
SPIKES = (HERE.parent.parent / "Study1_Deliverable_v2" /
          "checkpoints" / "spikes" / "spikes_delay_T100.npz")

SIDE = 8
F_MHZ = 2000.0                  # clock frequency for reporting
STEP_NS = 14e6                  # 14 ms in ns
F_KHZ = F_MHZ * 1000.0          # 2e9 cycles/s = 2e6 cycles/ms


def load_placement(k):
    z = np.load(RES / f"placement_k{k}_{SIDE}x{SIDE}_cap16.npz")
    return z["assign"], z["matched"], z["hstar"], z["delays"]


def load_spikes(max_samples=None):
    """Spike trains exported by Study 1: (sample, time_step, layer, neuron)."""
    z = np.load(SPIKES)
    sample = z["sample"]; t = z["time_step"]
    layer = z["layer"]; neuron = z["neuron"]
    keep = layer == 1                          # hidden2 only
    sample, t, neuron = sample[keep], t[keep], neuron[keep]
    if max_samples is not None:
        m = sample < max_samples
        sample, t, neuron = sample[m], t[m], neuron[m]
    return sample, t, neuron


def build_messages(sample, t, neuron, assign, matched):
    """One message per (spike, matched target)."""
    topo = Mesh(SIDE)
    msgs = []
    for s, tt, nid in zip(sample.tolist(), t.tolist(), neuron.tolist()):
        tgts = np.nonzero(matched[nid])[0]
        if tgts.size == 0:
            continue
        src_core = int(assign[nid])
        for j in tgts.tolist():
            dst_core = int(assign[j])
            if dst_core == src_core:
                continue
            msgs.append({"header": [dst_core], "path": topo.path_rd(src_core, dst_core),
                         "t": 0, "src": src_core, "dst": dst_core, "spike": nid})
    return msgs


def main():
    k = 3
    n_samples = int(sys.argv[1]) if len(sys.argv) > 1 else 20
    assign, matched, hs, d = load_placement(k)
    sample, t, neuron = load_spikes(max_samples=n_samples)

    print(f"placement k={k}, matched {int(matched.sum()):,} connections")
    print(f"samples simulated: {n_samples}  (spikes: {sample.size:,})")

    # one time step worth of traffic: use the busiest step across these samples
    counts = np.bincount(t, minlength=100)
    step = int(np.argmax(counts))
    sel = t == step
    print(f"busiest step: t={step} with {int(sel.sum()):,} hidden2 spikes")

    msgs = build_messages(sample[sel], t[sel], neuron[sel], assign, matched)
    print(f"messages in that step (matched targets only): {len(msgs):,}")

    if not msgs:
        print("no messages; increase --samples")
        return

    t0 = time.time()
    out = simulate_network_iq(msgs, n_nodes=SIDE * SIDE,
                              topo=Mesh(SIDE),
                              n_ports=5, n_vc=16, vc_depth=8,
                              n_end=0, n_payload=1,      # 21 bit fits one flit
                              record_occupancy=True)
    dt = time.time() - t0

    tr = np.array([m["delay"] for m in out["per_message"]
                   if m.get("delay") is not None], dtype=float)
    print(f"\nsimulated {out['cycles']:,} cycles in {dt:.1f}s")
    print(f"delivered {tr.size:,} / {len(msgs):,}, dropped {out['n_dropped']:,}")

    if tr.size == 0:
        print("nothing delivered")
        return

    stats = {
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
    stats["mean_ns"] = stats["mean_cycles"] / F_MHZ * 1000
    stats["p99_ns"] = stats["p99"] / F_MHZ * 1000
    stats["max_ns"] = stats["max_cycles"] / F_MHZ * 1000
    stats["max_over_step"] = stats["max_ns"] / STEP_NS
    stats["p99_over_step"] = stats["p99_ns"] / STEP_NS

    print(f"\n{'quantile':<10}{'cycles':>12}{'ns':>12}{'fraction of 14 ms step':>26}")
    for name in ("mean_cycles", "p50", "p95", "p99", "max_cycles"):
        c = stats[name]
        print(f"{name:<10}{c:>12,.0f}{c/F_MHZ*1000:>12.1f}"
              f"{c/F_MHZ*1000/STEP_NS:>26.2e}")
    print(f"\npeak buffer occupancy: {stats['peak_occupancy_flits']} flits "
          f"(capacity 64 cores x 5 ports x 128 = {64*5*128:,})")

    dst = RES / f"sim_step5_k{k}.json"
    dst.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(f"saved -> {dst.name}")


if __name__ == "__main__":
    main()
