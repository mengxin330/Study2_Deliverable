"""Upper bound on how many connections can be matched exactly.

Two distributions decide it:

  * `p_hop(h)` — the fraction of core pairs at Manhattan distance h on an 8x8 mesh.
    Any placement's realised hop counts are drawn from this; no placement can
    change how many core pairs sit at each distance.
  * `p_star(h)` — the fraction of eligible connections whose ideal hop is h.

The best possible match rate is bounded by how well these two can be aligned: a
connection needing `H* = h` can only be matched if its two endpoints land on a
core pair at distance `h`.  With 4 neurons per core and 65,368 connections, the
availability of distance-h core pairs is what caps the count.
"""
import pathlib

import numpy as np

CKPT = pathlib.Path(r"C:\Users\yangz\Desktop\deepseek工位\Study2_Deliverable\checkpoints\delay_T100\final_delays.npz")
d = np.round(np.load(CKPT)["layer0"]).astype(int).ravel()

SIDE = 8
N_CORE = SIDE * SIDE
PER_CORE = 256 // N_CORE

# --- core-pair distance distribution ---
coords = np.array([(i % SIDE, i // SIDE) for i in range(N_CORE)])
hop = np.abs(coords[:, None, 0] - coords[None, :, 0]) + np.abs(coords[:, None, 1] - coords[None, :, 1])
pair_counts = np.bincount(hop.ravel(), minlength=15)
pair_frac = pair_counts / pair_counts.sum()

print(f"8x8 mesh, {N_CORE} cores, {PER_CORE} hidden2 neurons per core")
print(f"core pairs by Manhattan distance ({pair_counts.sum()} ordered pairs):")
print(f"  {'h':>3} {'pairs':>7} {'fraction':>9}")
for h in range(15):
    if pair_counts[h]:
        print(f"  {h:>3} {pair_counts[h]:>7} {100*pair_frac[h]:>8.2f}%")
mean_hop = (np.arange(15) * pair_frac).sum()
print(f"  mean hop over all core pairs: {mean_hop:.3f}")
print()

for k in (1, 2, 3, 4, 6):
    hs = d // k
    elig = hs >= 1
    n_elig = elig.sum()
    p_star = np.bincount(hs[elig], minlength=15) / n_elig
    print(f"=== k = {k} ===   eligible {n_elig:,}")
    print(f"  {'h':>3} {'H* share':>9} {'core-pair share':>16} {'overlap':>9}")
    overlap_total = 0.0
    for h in range(1, 15):
        if p_star[h] == 0:
            continue
        ov = min(p_star[h], pair_frac[h])
        overlap_total += ov
        print(f"  {h:>3} {100*p_star[h]:>8.2f}% {100*pair_frac[h]:>15.2f}% {100*ov:>8.2f}%")
    print(f"  ---")
    print(f"  histogram-overlap upper bound on the match rate: {100*overlap_total:.1f}%")
    print(f"  i.e. at most {int(overlap_total*n_elig):,} of {n_elig:,} connections")
    print()
