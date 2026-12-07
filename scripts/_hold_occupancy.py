"""Chip-level view of hold-slot storage.

Thin wrapper over `hold_model.compute()` — the arithmetic lives there and only
there, so this script and `_hold_per_router.py` cannot drift apart again.

The earlier version of this file computed occupancy inline from the pre-mix
`delays` with one slot per packet, giving 21,828 packets mean and 458.4 kbit.
Both were wrong: the holding time is the post-mix `d_target` (= k*hstar), a
packet occupies one slot at each of its H hops, and those hops are staggered in
time.  See `hold_model.py`.
"""
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import hold_model

out = hold_model.compute(save=True, verbose=False)

print("=== chip-level hold occupancy (source: hold_model.compute) ===")
print(f"  placement   {out['placement']}")
print(f"  absorbed    {out['absorbed']:,}")
print(f"  groups      {out['n_groups']:,}   mean H {out['mean_H']:.3f}   max H {out['max_H']}")
print(f"  samples     {out['n_samples']:,}")
print()
c = out["chip"]
print(f"  worst step  {c['worst_flits']:>8,} flits  ({c['worst_pct']:.1f} % of "
      f"{out['capacity']['flits_total']:,})   {c['kbit_worst']:.1f} kbit")
print(f"  time mean   {c['mean_flits']:>8,.0f} flits  ({c['mean_pct']:.1f} %)                "
      f"{c['kbit_mean']:.1f} kbit")
print()
r = out["router"]
print(f"  routers over capacity : {r['routers_over_capacity']}/{r['routers_total']}")
print(f"  per-router peak       : mean {r['peak_mean_flits']:.0f}  "
      f"median {r['peak_median_flits']:.0f}  max {r['peak_max_flits']:,}")
print()
n = out["net_storage_kbit"]
print("=== net storage (kbit) ===")
for key in ("table_total", "table_saved", "hold_worst", "hold_mean", "flag",
            "net_worst", "net_mean"):
    print(f"  {key:<14}{n[key]:>+10.3f}")
print()
print(f"written -> {out['_written']}")
