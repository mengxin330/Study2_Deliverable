"""Total hop account: baseline vs delay-as-route, both counted over real spikes.

For each source neuron i and each of its target cores c:

  baseline        one packet per (i, c), routed along the shortest path
                  hops = manhattan(core(i), c)
  delay-as-route  one hold packet per (i, c, d) with hops = d//3
                  plus one immediate packet per (i, c) that still has a
                  non-absorbed edge, hops = manhattan(core(i), c)

Every group is multiplied by how many times source neuron i actually fires in the
test set, so the comparison is on real packet instances, not on group counts.

Run from Study2_Deliverable/scripts:
    python total_hop_account.py [placement_stem]
"""
import collections
import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

import sim_hold_steps as shs


def manh(a, b, side=8):
    return abs(a // side - b // side) + abs(a % side - b % side)


def main():
    stem = (sys.argv[1] if len(sys.argv) > 1
            else "placement_k3_double100pct_cap16_retrained")
    z = np.load(shs.R / f"{stem}.npz")
    ab, hs, asg, dtgt = z["absorbed"], z["hstar"], z["assign"], z["d_target"]
    N = 256

    # how often each source neuron fires across the whole test set
    sp = np.load(shs.S)
    keep = sp["layer"] == 1
    neu = sp["neuron"][keep]
    fires = collections.Counter(neu.tolist())
    n_samples = int(sp["sample"][keep].max()) + 1

    base_hops = base_pkts = 0
    hold_hops = hold_pkts = 0
    imm_hops = imm_pkts = 0
    n_hold_grp = n_imm_grp = n_base_grp = 0

    for i in range(N):
        f = fires.get(i, 0)
        if f == 0:
            continue
        src = int(asg[i])
        ca, ci = set(), set()
        hold = {}
        for j in range(N):
            c = int(asg[j])
            if ab[i][j]:
                ca.add(c)
                hold[(c, int(dtgt[i][j]))] = int(dtgt[i][j]) // 3
            else:
                ci.add(c)

        # baseline: one packet per (core with any edge)
        for c in (ca | ci):
            base_hops += manh(src, c) * f
            base_pkts += f
            n_base_grp += 1

        # hold packets
        for (c, dd), h in hold.items():
            hold_hops += h * f
            hold_pkts += f
            n_hold_grp += 1

        # immediate packets: every core that still has a surviving edge
        for c in ci:
            imm_hops += manh(src, c) * f
            imm_pkts += f
            n_imm_grp += 1

    print(f"placement {stem}")
    print(f"  samples {n_samples:,}")
    print()
    print(f"{'':>22}{'groups':>10}{'packets':>14}{'hops':>16}{'mean hop':>11}")
    print(f"{'baseline':>22}{n_base_grp:>10,}{base_pkts:>14,}{base_hops:>16,}"
          f"{base_hops/max(base_pkts,1):>11.3f}")
    print(f"{'hold packets':>22}{n_hold_grp:>10,}{hold_pkts:>14,}{hold_hops:>16,}"
          f"{hold_hops/max(hold_pkts,1):>11.3f}")
    print(f"{'immediate packets':>22}{n_imm_grp:>10,}{imm_pkts:>14,}{imm_hops:>16,}"
          f"{imm_hops/max(imm_pkts,1):>11.3f}")
    tot_p = hold_pkts + imm_pkts
    tot_h = hold_hops + imm_hops
    print(f"{'delay-as-route total':>22}{n_hold_grp+n_imm_grp:>10,}{tot_p:>14,}"
          f"{tot_h:>16,}{tot_h/max(tot_p,1):>11.3f}")
    print()
    print("=== difference (whole test set) ===")
    print(f"  packets  {tot_p:>14,}  -  {base_pkts:>14,}  =  {tot_p-base_pkts:+,} "
          f"({100*(tot_p-base_pkts)/max(base_pkts,1):+.1f} %)")
    print(f"  hops     {tot_h:>14,}  -  {base_hops:>14,}  =  {tot_h-base_hops:+,} "
          f"({100*(tot_h-base_hops)/max(base_hops,1):+.1f} %)")
    print()
    per_inf_extra = (tot_h - base_hops) / max(n_samples, 1)
    print(f"=== per inference ===")
    print(f"  extra hops            {per_inf_extra:>12,.0f}")
    print(f"  x 23.5 pJ/hop         {per_inf_extra*23.5/1e6:>12.4f} uJ")
    print(f"  x 3.5 pJ/hop (link)   {per_inf_extra*3.5/1e6:>12.4f} uJ")
    print(f"  x 20 pJ/hop (buffer)  {per_inf_extra*20/1e6:>12.4f} uJ")

    # persist so the figure and the summary table use the same real numbers
    import json
    dst = shs.R / "total_hop_account.json"
    prev = {}
    if dst.is_file():
        try:
            prev = json.loads(dst.read_text(encoding="utf-8"))
        except Exception:
            prev = {}
    tag = stem.replace("placement_", "").replace("_retrained", "")
    prev[tag] = {
        "placement": stem,
        "baseline_groups": n_base_grp,
        "baseline_packets": base_pkts,
        "baseline_hops": base_hops,
        "hold_packets": hold_pkts,
        "hold_hops": hold_hops,
        "imm_packets": imm_pkts,
        "imm_hops": imm_hops,
        "total_packets": tot_p,
        "total_hops": tot_h,
        "extra_hops_total": tot_h - base_hops,
        "extra_hops_per_inference": per_inf_extra,
        "extra_link_uJ": per_inf_extra * 3.5 / 1e6,
        "samples": n_samples,
    }
    dst.write_text(json.dumps(prev, indent=2), encoding="utf-8")
    print(f"\nwritten -> {dst}  (key {tag})")


if __name__ == "__main__":
    main()
