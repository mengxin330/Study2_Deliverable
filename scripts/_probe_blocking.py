"""How often would an immediate packet actually be blocked?

Conservative test: hold occupancy is taken as the step's sustained load (no
intra-step release credit), and an immediate packet is called blocked if ANY core
on its remaining path has occ >= cap at that step.

This is an upper bound on blocking.  If the fraction comes out small, packets can
be tracked individually; if it is near 100 %, flows must be aggregated.

Run from Study2_Deliverable/scripts:
    python _probe_blocking.py [n_samples] [placement_stem]
"""
import collections
import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

import sim_hold_steps as shs
from net.topology import Mesh

CAP = shs.CAP
K = shs.K
T = 100


def main():
    n_samp = int(sys.argv[1]) if len(sys.argv) > 1 else 10
    stem = (sys.argv[2] if len(sys.argv) > 2
            else "placement_k3_double100pct_cap16_retrained")

    groups, n_hold, n_imm = shs.build_groups(stem)
    hold_g = [g for g in groups if g[4] > 0]
    imm_g = [g for g in groups if g[4] == 0]
    print(f"placement {stem}")
    print(f"  hold groups {n_hold:,}   imm groups {n_imm:,}   cap {CAP}")

    sp = np.load(shs.S)
    keep = sp["layer"] == 1
    neu, tt, samp = sp["neuron"][keep], sp["time_step"][keep], sp["sample"][keep]
    n_total = int(samp.max()) + 1

    # ---- hold occupancy per (core, step), sustained for k steps ----
    # index hold groups by source neuron
    hold_by_src = collections.defaultdict(list)
    for gi, g in enumerate(hold_g):
        hold_by_src[g[0]].append(g)
    imm_by_src = collections.defaultdict(list)
    for gi, g in enumerate(imm_g):
        imm_by_src[g[0]].append(g)

    n_imm_pkts = 0
    n_blocked_any = 0
    n_blocked_first = 0
    blocked_hist = collections.Counter()
    occ_at_block = []

    for si in range(min(n_samp, n_total)):
        m = samp == si
        spikes = collections.defaultdict(list)
        for n, t in zip(neu[m].tolist(), tt[m].tolist()):
            spikes[n].append(t)

        # occ[core][step]: hold packets occupying that core at that step
        occ = np.zeros((shs.SIDE * shs.SIDE, T + 2 * K + 4), dtype=np.int32)
        for src, gs in hold_by_src.items():
            for t in spikes.get(src, ()):
                for g in gs:
                    path, H, hold = g[1], g[2], g[4]
                    for h in range(H):
                        lo = t + K * h
                        occ[path[h + 1], lo:lo + K] += 1

        # immediate packets: which cores does each pass, and when
        for src, gs in imm_by_src.items():
            for t in spikes.get(src, ()):
                for g in gs:
                    path, H = g[1], g[2]
                    n_imm_pkts += 1
                    # all hops happen inside step t (transit is 3e-4 of a step)
                    hit = [c for c in path[1:] if occ[c, t] >= CAP]
                    if hit:
                        n_blocked_any += 1
                        n_blocked_first += 1
                        blocked_hist[len(hit)] += 1
                        occ_at_block.append(int(occ[hit[0], t]))
                    else:
                        blocked_hist[0] += 1

    print(f"\nsamples {min(n_samp, n_total)}   immediate packet instances {n_imm_pkts:,}")
    print()
    print("=== blocked fraction (conservative: occ taken at step granularity) ===")
    print(f"  blocked (any core on path full) : {n_blocked_any:,}  "
          f"({100*n_blocked_any/max(n_imm_pkts,1):.2f} %)")
    print(f"  passed                          : {n_imm_pkts - n_blocked_any:,}  "
          f"({100*(n_imm_pkts - n_blocked_any)/max(n_imm_pkts,1):.2f} %)")
    print()
    print("  how many full cores on the path, when blocked:")
    for k in sorted(blocked_hist):
        if k == 0:
            continue
        print(f"    {k:>2} core(s) full : {blocked_hist[k]:>10,}")
    if occ_at_block:
        a = np.array(occ_at_block)
        print()
        print(f"  occupancy at the first full core: "
              f"min {a.min()}  median {np.median(a):.0f}  max {a.max()}")
        print(f"  (capacity is {CAP})")


if __name__ == "__main__":
    main()
