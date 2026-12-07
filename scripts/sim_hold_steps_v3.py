"""Hold-slot simulation, v3: immediate packets queue like everything else.

Model
-----
Buffer per core: `cap` flits, shared by both packet kinds.

  hold packet     occupies a slot for k steps
  immediate       needs a free slot only at the instant it moves.  Transit is
                  2.7e-4 of a step, so it never holds a slot across steps, but it
                  still has to wait for a free one exactly like a hold packet.

`hop` counts COMPLETED hops (cores already left), for both kinds:

  hold      enters the next core (occ += 1), waits k steps, then hop += 1
  immediate walks hop by hop, hop += 1 per core, occ unchanged

Scheduling
----------
Everything that wants to move this step is one competitor, sorted by

    (launch step, neutral hash of the instance id)

with no class term, so the two kinds are treated alike.
"""
import collections

import numpy as np

K = 3
CAP = 640
SIDE = 8


def _rank(i):
    return (int(i) * 2654435761) & 0xFFFFFFFF


def simulate(spikes_by_neuron, groups, k=K, cap=CAP, n_cores=SIDE * SIDE,
             slack=600):
    n_g = len(groups)
    g_src = [g[0] for g in groups]
    g_path = [g[1] for g in groups]
    g_H = [g[2] for g in groups]
    g_d = [g[3] for g in groups]
    g_hold = [g[4] for g in groups]

    inst_group, inst_launch = [], []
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

    hop = np.zeros(n_i, dtype=np.int32)
    arrival = np.full(n_i, -1, dtype=np.int32)
    done = np.zeros(n_i, dtype=bool)

    t_end = int(launch.max() + d.max()) + slack
    occ = np.zeros(n_cores, dtype=np.int32)
    peak = np.zeros(n_cores, dtype=np.int32)
    chip_sum = np.zeros(t_end, dtype=np.int32)

    release_at = collections.defaultdict(list)   # step -> [(inst, core)]
    retry_at = collections.defaultdict(list)     # step -> [inst]
    for inst in range(n_i):
        retry_at[int(launch[inst])].append(inst)

    n_imm = int((~is_hold).sum())
    imm_waits = hold_waits = 0
    first_imm = np.zeros(n_i, dtype=bool)
    first_hold = np.zeros(n_i, dtype=bool)

    for step in range(t_end):
        # ---- 1. k steps up: the packet leaves its current core ----
        for inst, r in release_at.pop(step, ()):
            occ[r] -= 1
            hop[inst] += 1
            if hop[inst] == H[inst]:
                arrival[inst] = step
                done[inst] = True
            else:
                retry_at[step].append(inst)

        # ---- 2. everyone who wants to move, first come first served ----
        pending = retry_at.pop(step, None)
        if pending:
            pending.sort(key=lambda i: (int(launch[i]), _rank(i)))
            for inst in pending:
                if done[inst]:
                    continue
                p = path[inst]
                if is_hold[inst]:
                    nxt = p[hop[inst] + 1]
                    if occ[nxt] < cap:
                        occ[nxt] += 1
                        if occ[nxt] > peak[nxt]:
                            peak[nxt] = occ[nxt]
                        release_at[step + int(hold[inst])].append((inst, nxt))
                    else:
                        hold_waits += 1
                        first_hold[inst] = True
                        retry_at[step + 1].append(inst)
                else:
                    h = hop[inst]
                    while h < H[inst] and occ[p[h + 1]] < cap:
                        h += 1
                    if h == H[inst]:
                        hop[inst] = h
                        arrival[inst] = step
                        done[inst] = True
                    else:
                        if h > hop[inst]:
                            hop[inst] = h
                        imm_waits += 1
                        first_imm[inst] = True
                        retry_at[step + 1].append(inst)

        # end of step: releases were already applied at the top, so occ here is
        # what the next step starts from
        chip_sum[step] = int(occ.sum())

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
        "n_imm_instances": n_imm,
        "imm_waits": imm_waits,
        "imm_blocked_once": int(first_imm.sum()),
        "hold_waits": hold_waits,
        "hold_blocked_once": int(first_hold.sum()),
        "overflow_events": imm_waits + hold_waits,
        "overflow_packets": imm_waits,
    }
