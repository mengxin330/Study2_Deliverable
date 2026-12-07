"""Does a congested packet block later packets from the same neuron?

Two questions:
  1. Is delta correlated with launch step?  (does congestion persist in time)
  2. Within one source neuron, does an early congested packet delay the later
     packets it sends?

Approach: run the step simulation, then for each source neuron group the
instances by launch step and look at (a) the per-step mean delta, (b) whether
the delta of a later instance correlates with the delta already accumulated by
earlier instances whose paths overlap.
"""
import collections
import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

import sim_hold_steps as shs

R = shs.R
S = shs.S


def run(n_samp=20):
    groups = shs.build_groups("placement_k3_double100pct_cap16_retrained")
    print(f"groups {len(groups):,}")

    sp = np.load(S)
    keep = sp["layer"] == 1
    neu, tt, samp = sp["neuron"][keep], sp["time_step"][keep], sp["sample"][keep]
    n_total = int(samp.max()) + 1

    per_step_delta = collections.defaultdict(list)
    per_neuron = collections.defaultdict(list)      # neuron -> [(launch, delta)]
    occ_trace = []

    for si in range(min(n_samp, n_total)):
        m = samp == si
        by_neuron = collections.defaultdict(list)
        for n, t in zip(neu[m].tolist(), tt[m].tolist()):
            by_neuron[n].append(t)
        res = shs.simulate(by_neuron, groups)
        if res is None:
            continue
        arr, des, launch = res["arrival"], res["designed"], res["launch"]
        ok = arr >= 0
        delta = np.where(ok, arr - des, -1)
        gi = res["inst_group"]

        for k in range(delta.size):
            if delta[k] < 0:
                continue
            per_step_delta[int(launch[k])].append(int(delta[k]))
            per_neuron[int(groups[gi[k]][0])].append((int(launch[k]), int(delta[k])))
        occ_trace.append(res["peak_occ"])

    print()
    print("=== 1. delta vs launch step ===")
    print(f"{'step':>5}{'n':>9}{'mean':>9}{'p95':>7}{'max':>6}")
    for s in range(100):
        v = per_step_delta.get(s)
        if not v:
            continue
        a = np.array(v)
        if s % 10 == 0 or a.mean() > 0.3:
            print(f"{s:>5}{a.size:>9,}{a.mean():>9.3f}"
                  f"{np.percentile(a,95):>7.0f}{a.max():>6}")

    # correlation across steps
    steps = sorted(per_step_delta)
    means = np.array([np.mean(per_step_delta[s]) for s in steps])
    counts = np.array([len(per_step_delta[s]) for s in steps])
    if len(steps) > 2:
        corr = np.corrcoef(steps, means)[0, 1]
        print(f"\n  per-step mean delta: min {means.min():.3f} max {means.max():.3f}")
        print(f"  correlation(step, mean delta) = {corr:+.3f}")

    print()
    print("=== 2. within one source neuron: does an early late packet push later ones? ===")
    rows = []
    for nb, lst in per_neuron.items():
        if len(lst) < 2:
            continue
        lst.sort()
        for a in range(len(lst) - 1):
            (s1, d1), (s2, d2) = lst[a], lst[a + 1]
            if s2 == s1:
                continue
            rows.append((s2 - s1, d1, d2))
    if rows:
        gaps = np.array([r[0] for r in rows])
        d1s = np.array([r[1] for r in rows])
        d2s = np.array([r[2] for r in rows])
        print(f"  consecutive pairs: {len(rows):,}")
        print(f"  gap mean {gaps.mean():.1f} steps  (k=3, so same-path packets "
              f"cannot collide inside k)")
        near = gaps <= 3
        print(f"  pairs with gap <= k ({int(near.sum()):,}):")
        if near.any():
            print(f"     delta of first  mean {d1s[near].mean():.3f}  "
                  f"frac>0 {(d1s[near] > 0).mean():.3f}")
            print(f"     delta of second mean {d2s[near].mean():.3f}  "
                  f"frac>0 {(d2s[near] > 0).mean():.3f}")
            if d1s[near].std() > 0 and d2s[near].std() > 0:
                c = np.corrcoef(d1s[near], d2s[near])[0, 1]
                print(f"     corr(delta_first, delta_second) = {c:+.3f}")
            m1 = d1s[near] > 0
            m0 = d1s[near] == 0
            if m1.any() and m0.any():
                print(f"     after a LATE first  ({int(m1.sum()):,}): "
                      f"second late {100*(d2s[near][m1] > 0).mean():.1f} %")
                print(f"     after an ON-TIME first ({int(m0.sum()):,}): "
                      f"second late {100*(d2s[near][m0] > 0).mean():.1f} %")
        far = gaps > 3
        if far.any():
            print(f"  pairs with gap > k ({int(far.sum()):,}): "
                  f"first late {100*(d1s[far] > 0).mean():.1f} %  "
                  f"second late {100*(d2s[far] > 0).mean():.1f} %")


if __name__ == "__main__":
    run(int(sys.argv[1]) if len(sys.argv) > 1 else 20)
