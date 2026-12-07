"""Hold-slot simulation, v2: immediate packets are blocking, not multi-step.

Difference from the v1 simulate() (kept as simulate_legacy for comparison):

  v1 (wrong)  an immediate packet is released after max(hold,1)=1 step at EVERY
              hop, so an H-hop path costs H steps and delta_imm >= H always.
  v2 (this)   an immediate packet crosses its whole path inside one step because
              transit is 3.7 us against a 14 ms step.  It only costs buffer if a
              core on the path is full: then it parks on the core just before the
              first full one and retries next step.

Buffer bookkeeping: `occ[r]` counts hold packets occupying r plus immediate packets
parked at r.  A packet that crosses in one step contributes nothing.

Both packet kinds compete first-come-first-served, ordered by (launch step, id).
"""
import collections

import numpy as np

K = 3
CAP = 640
SIDE = 8
T = 100


def simulate(spikes_by_neuron, groups, k=K, cap=CAP, n_cores=SIDE * SIDE,
             slack=600):
    """One inference with the corrected immediate-packet model.

    groups: [(src_neuron, path, H, d, hold)]   hold = k for hold packets, 0 for
    immediate ones.  Returns arrival / designed arrays plus diagnostics.
    """
    n_g = len(groups)
    g_src = [g[0] for g in groups]
    g_path = [g[1] for g in groups]
    g_H = [g[2] for g in groups]
    g_d = [g[3] for g in groups]
    g_hold = [g[4] for g in groups]

    # ---- expand into packet instances ----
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

    hop = np.zeros(n_i, dtype=np.int32)         # hold: routers entered so far
    parked = np.full(n_i, -1, dtype=np.int32)   # imm: core it is parked on (-1 = none)
    arrival = np.full(n_i, -1, dtype=np.int32)
    done = np.zeros(n_i, dtype=bool)

    t_end = int(launch.max() + d.max()) + slack
    occ = np.zeros(n_cores, dtype=np.int32)
    peak = np.zeros(n_cores, dtype=np.int32)
    chip_sum = np.zeros(t_end, dtype=np.int32)

    release_at = collections.defaultdict(list)   # step -> [(inst, core)] for hold
    retry_at = collections.defaultdict(list)     # step -> [inst] for both kinds
    for inst in range(n_i):
        retry_at[int(launch[inst])].append(inst)

    n_imm_inst = int((~is_hold).sum())
    n_imm_blocked_once = 0
    n_imm_blocked_events = 0
    n_hold_blocked_events = 0
    imm_wait_sum = 0

    for step in range(t_end):
        # ---- 1. hold packets whose k steps are up ----
        for inst, r in release_at.pop(step, ()):
            occ[r] -= 1
            hop[inst] += 1
            if hop[inst] == H[inst]:
                arrival[inst] = step
                done[inst] = True
            else:
                retry_at[step].append(inst)

        # ---- 2. everything else that wants to move this step ----
        # Scheduling order.  Immediate packets go first, always: they are the
        # baseline traffic, and delay-as-route is the new mechanism, so it should
        # absorb its own cost rather than displace the existing traffic.
        # Within a class, first come first served by (launch step, instance id).
        ready = sorted(retry_at.pop(step, ()),
                       key=lambda i: (1 if is_hold[i] else 0,
                                      int(launch[i]), int(i)))
        if not ready:
            chip_sum[step] = int(occ.sum())
            continue

        for inst in ready:
            if done[inst]:
                continue

            if is_hold[inst]:
                nxt = path[inst][hop[inst] + 1]
                if occ[nxt] < cap:
                    occ[nxt] += 1
                    if occ[nxt] > peak[nxt]:
                        peak[nxt] = occ[nxt]
                    release_at[step + int(hold[inst])].append((inst, nxt))
                else:
                    n_hold_blocked_events += 1
                    retry_at[step + 1].append(inst)
                continue

            # ---- immediate packet: one-shot check of the whole path ----
            rem = path[inst][1:]                 # cores it still has to cross
            first_full = -1
            for j, c in enumerate(rem):
                if occ[c] >= cap:
                    first_full = j
                    break
            if first_full < 0:
                arrival[inst] = step             # crossed, costs no buffer
                done[inst] = True
                if parked[inst] >= 0:
                    occ[parked[inst]] -= 1       # no longer waiting anywhere
                    parked[inst] = -1
            else:
                # Park on the nearest core *behind* the first full one that still
                # has room.  Walking backwards is what keeps occ <= cap: parking
                # on "the core before the full one" without checking its own
                # occupancy lets the count grow without bound.
                # If every core from the source onward is full, the packet waits
                # with no buffer at all (it never enters the network).
                target = -1
                for j in range(first_full, -1, -1):
                    c = path[inst][0] if j == 0 else rem[j - 1]
                    if occ[c] < cap:
                        target = c
                        break
                if parked[inst] < 0:
                    n_imm_blocked_once += 1      # first time this packet is blocked
                if target >= 0:
                    if parked[inst] >= 0 and parked[inst] != target:
                        occ[parked[inst]] -= 1
                    if parked[inst] != target:
                        occ[target] += 1
                        if occ[target] > peak[target]:
                            peak[target] = occ[target]
                        parked[inst] = target
                else:
                    # no room anywhere on the prefix: release any held slot
                    if parked[inst] >= 0:
                        occ[parked[inst]] -= 1
                        parked[inst] = -1
                n_imm_blocked_events += 1
                retry_at[step + 1].append(inst)

        chip_sum[step] = int(occ.sum())

    # packets parked at the end never made it
    never = int((~done).sum())

    return {
        "arrival": arrival,
        "launch": launch,
        "designed": launch + d,
        "is_hold": is_hold,
        "inst_group": inst_group,
        "inst_path": path,
        "peak_occ": peak,
        "chip_sum": chip_sum,
        "never_delivered": never,
        "n_instances": n_i,
        "n_imm_instances": n_imm_inst,
        "imm_blocked_events": n_imm_blocked_events,
        "imm_blocked_once": n_imm_blocked_once,
        "hold_blocked_events": n_hold_blocked_events,
        # legacy field names the parallel driver reads
        "overflow_events": n_imm_blocked_events + n_hold_blocked_events,
        "overflow_packets": n_imm_blocked_events,
    }
