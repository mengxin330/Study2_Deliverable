"""Per-router, per-input-port hold occupancy.

`iq_sim.py` L169 allocates

    self.vc = [[_VC() for _ in range(n_vc)] for _ in range(n_ports)]

so buffer space is private per input port: 16 VCs x 8 flit = 128 flits for each
of the 5 ports, 640 per router in total.  A packet cannot use another port's
space.

A packet travelling src -> dst along an Rd path enters each intermediate router
through a specific port, determined by the direction of the previous hop.  This
script attributes every held packet to that input port and reports the peak per
(router, port), against 128 flits.
"""
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from net.topology import Mesh

K = 3
SIDE = 8
N_PORT = 5
N_VC = 16
VC_DEPTH = 8
PORT_CAP = N_VC * VC_DEPTH          # 128 flits per input port
ROUTER_CAP = N_PORT * PORT_CAP      # 640 flits per router
FLIT_BITS = 32
T = 100

PORT_N, PORT_S, PORT_E, PORT_W, PORT_LOCAL = 0, 1, 2, 3, 4

R = pathlib.Path(r"C:\Users\yangz\Desktop\deepseek工位\Study2_Deliverable\results")
S = pathlib.Path(r"C:\Users\yangz\Desktop\deepseek工位\Study1_Deliverable_v2"
                 r"\checkpoints\spikes\spikes_delay_T100.npz")

z = np.load(R / "placement_k3_double100pct_cap16_retrained.npz")
ab = z["absorbed"]
d_post = z["d_target"].astype(np.int32)
hs = z["hstar"]
assign = z["assign"]
assert np.array_equal(d_post[ab], (K * hs)[ab])

topo = Mesh(SIDE)


def coords(n):
    return n // SIDE, n % SIDE


def in_port_of(prev_node, cur_node):
    """Which input port of `cur_node` the hop from `prev_node` arrives on."""
    pr, pc = coords(prev_node)
    cr, cc = coords(cur_node)
    dr, dc = cr - pr, cc - pc
    if dr == -1:
        return PORT_N        # came from the south neighbour
    if dr == 1:
        return PORT_S
    if dc == -1:
        return PORT_E
    if dc == 1:
        return PORT_W
    raise ValueError("non-adjacent hop")


maxH = 0
# (source neuron, hop index, router, input port)
triples = []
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
        assert len(path) - 1 == int(hs[i][j])
        maxH = max(maxH, len(path) - 1)
        for h in range(1, len(path)):
            triples.append((i, h - 1, path[h], in_port_of(path[h - 1], path[h])))

print(f"hop entries {len(triples):,}   max H {maxH}")

# A[h][i, router, port]
A = np.zeros((maxH, assign.size, SIDE * SIDE, N_PORT), dtype=np.float32)
for i, h, r, p in triples:
    A[h, i, r, p] += 1.0

sp = np.load(S)
keep = sp["layer"] == 1
neu, tt, samp = sp["neuron"][keep], sp["time_step"][keep], sp["sample"][keep]
n_samp = int(samp.max()) + 1
C = np.zeros((n_samp, T, assign.size), dtype=np.float32)
np.add.at(C, (samp, tt, neu), 1.0)

occ = np.zeros((n_samp, T, SIDE * SIDE, N_PORT), dtype=np.float32)
for h in range(maxH):
    shift = K * h
    if shift >= T:
        break
    delayed = np.zeros_like(C)
    delayed[:, shift:, :] = C[:, : T - shift, :]
    occ += K * np.einsum("sti,irp->strp", delayed, A[h])

# per (router, port) peak
per_rp = occ.max(axis=(0, 1))                       # (64, 5)
per_router = per_rp.sum(axis=1)                     # worst-step sum across ports
per_router_any_port = per_rp.max(axis=1)            # worst single port of a router

print()
print("=== per-input-port peak (capacity 128 flits) ===")
print(f"  worst (router, port) : {int(per_rp.max()):,} flits  "
      f"({100*per_rp.max()/PORT_CAP:.1f} % of one port)")
print(f"  entries over 128     : {int((per_rp >= PORT_CAP).sum())} of {per_rp.size} (router, port) pairs")
print(f"  port peak: mean {per_rp.mean():.0f}  median {np.median(per_rp):.0f}  "
      f"max {int(per_rp.max())}")
print()
print("  distribution over (router, port):")
for p in (50, 75, 90, 95, 99, 100):
    v = np.percentile(per_rp, p)
    print(f"    p{p:<3} {v:>7,.0f} flits  {100*v/PORT_CAP:>6.1f} % of a port")
print()
print("=== per-router totals (all ports summed, capacity 640) ===")
print(f"  worst router sum : {int(per_router.max()):,} flits "
      f"({100*per_router.max()/ROUTER_CAP:.1f} %)")
print(f"  routers over 640 : {int((per_router >= ROUTER_CAP).sum())} of 64")
print()
print("=== what each needs ===")
print(f"  to hold every (router, port):  {int(per_rp.max())} flits/port  "
      f"-> {int(per_rp.max())*N_PORT} flits/router -> {int(per_rp.max())*N_PORT*64:,} total")
print(f"  now: {PORT_CAP}/port, {ROUTER_CAP}/router, {ROUTER_CAP*64:,} total")
print()
out = {
    "placement": "placement_k3_double100pct_cap16_retrained",
    "buffer_structure": "per input port: n_vc=16, vc_depth=8",
    "port_capacity_flits": PORT_CAP,
    "router_capacity_flits": ROUTER_CAP,
    "flit_bits": FLIT_BITS,
    "hop_entries": len(triples),
    "port_peak": {
        "max_flits": int(per_rp.max()),
        "max_pct": 100 * float(per_rp.max()) / PORT_CAP,
        "mean_flits": float(per_rp.mean()),
        "median_flits": float(np.median(per_rp)),
        "pairs_over_capacity": int((per_rp >= PORT_CAP).sum()),
        "pairs_total": int(per_rp.size),
        "percentiles": {f"p{p}": float(np.percentile(per_rp, p))
                        for p in (50, 75, 90, 95, 99, 100)},
    },
    "router_peak": {
        "max_sum_flits": int(per_router.max()),
        "max_sum_pct": 100 * float(per_router.max()) / ROUTER_CAP,
        "routers_over_capacity": int((per_router >= ROUTER_CAP).sum()),
    },
}
(R / "hold_storage_per_port.json").write_text(
    __import__("json").dumps(out, indent=2), encoding="utf-8")
print(f"written -> {R / 'hold_storage_per_port.json'}")
