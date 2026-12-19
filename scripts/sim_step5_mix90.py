"""Cycle-level transit simulation for the single-layer 90 % placement.

Same machinery as sim_step5_double.py (which was for the two-layer 100 %
placement), but reads results/placement_k3_mix90pct_cap16_retrained.npz and the
healthy spikes_delay_T100.npz.  Writes results/sim_step5_mix90pct.json.

Usage (from Study2_Deliverable/scripts):
    python sim_step5_mix90.py            # 20 samples
    python sim_step5_mix90.py 40
"""
from __future__ import annotations

import json
import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "net_iq"))

import sim_step5_double as s5
from net_iq.iq_sim import simulate_network_iq
from net.topology import Mesh

RES = HERE.parent / "results"
STEM = "placement_k3_mix90pct_cap16_retrained"
OUT = RES / "sim_step5_mix90pct.json"


def main():
    n_samples = int(sys.argv[1]) if len(sys.argv) > 1 else 20
    z = np.load(RES / f"{STEM}.npz")
    assign, absorbed = z["assign"], z["absorbed"]
    sample, t, neuron = s5.load_spikes(max_samples=n_samples)

    n_cross = 0
    for nid in range(256):
        tg = np.nonzero(absorbed[nid])[0]
        n_cross += int((assign[tg] != assign[nid]).sum())

    print(f"placement  : {STEM}")
    print(f"absorbed   : {int(absorbed.sum()):,} connections")
    print(f"cross-core : {n_cross:,}")
    print(f"samples    : {n_samples}  (spikes: {sample.size:,})")

    counts = np.bincount(t, minlength=100)
    step = int(np.argmax(counts))
    sel = t == step
    print(f"busiest step: t={step} with {int(sel.sum()):,} hidden2 spikes")

    msgs = s5.build_messages(sample[sel], t[sel], neuron[sel], assign, absorbed)
    print(f"messages in that step: {len(msgs):,}")
    if not msgs:
        print("no messages")
        return

    out = simulate_network_iq(msgs, n_nodes=64, topo=Mesh(8),
                              n_ports=5, n_vc=16, vc_depth=8,
                              n_end=0, n_payload=1, header_in_payload=True,
                              record_occupancy=True)
    tr = np.array([m["delay"] for m in out["per_message"]
                   if m.get("delay") is not None], dtype=float)
    print(f"simulated {out['cycles']:,} cycles; delivered {tr.size:,}/{len(msgs):,}; "
          f"dropped {out['n_dropped']:,}")
    if tr.size == 0:
        return

    stats = {
        "placement": STEM,
        "n_absorbed": int(absorbed.sum()),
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
        stats[f"{name}_ns"] = cyc / 2000.0 * 1000
        stats[f"{name}_over_step"] = cyc / 2000.0 * 1000 / 14e6
    stats["one_step_ns"] = 14e6

    print(f"\n{'quantile':<10}{'cycles':>12}{'ns':>12}")
    for name, key in (("mean", "mean_cycles"), ("p50", "p50"), ("p95", "p95"),
                      ("p99", "p99"), ("max", "max_cycles")):
        print(f"{name:<10}{stats[key]:>12,.0f}{stats[f'{name}_ns']:>12.1f}")
    print(f"\npeak buffer occupancy: {stats['peak_occupancy_flits']} flits "
          f"(per router: /640 = {100*stats['peak_occupancy_flits']/640:.1f} %)")
    print(f"worst-case slip: {stats['max_ns']:.0f} ns = "
          f"{stats['max_over_step']:.2e} of a time step")

    OUT.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(f"saved -> {OUT}")


if __name__ == "__main__":
    main()
