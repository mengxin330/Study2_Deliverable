"""Router-level view of hold-slot storage.

Thin wrapper over `hold_model.compute()`.  Prints the per-router peak
distribution — the number Mehdi asks for ("Report the peak hold occupancy for
each router") — plus the chip-level totals for context.

Kept separate from `_hold_occupancy.py` only because the two emphasise different
outputs; the arithmetic is shared so they cannot disagree.
"""
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import hold_model

CAP = hold_model.DEFAULTS["cap"]

out = hold_model.compute(save=True, verbose=False)

print("=== per-router hold occupancy (source: hold_model.compute) ===")
print(f"  placement   {out['placement']}")
print(f"  groups      {out['n_groups']:,}   mean H {out['mean_H']:.3f}   max H {out['max_H']}")
print(f"  delay basis {out['delay_basis']}")
print(f"  state       {out['state']}")
print()
print(f"  capacity    {CAP} flits/router = "
      f"{out['capacity']['kbit_per_router']:.1f} kbit/router @ {out['capacity']['flit_bits']} bit")
print()
r = out["router"]
print(f"  time-mean max   {r['time_mean_max_flits']:>7,.0f} flits  {r['time_mean_max_pct']:>5.1f} %")
for p in ("p50", "p90", "p95", "p99", "p100"):
    v = r["percentiles"][p]
    print(f"  {p:<14}{v:>7,.0f} flits  {100*v/CAP:>5.1f} %")
print()
print(f"  peak mean    {r['peak_mean_flits']:>7,.0f} flits")
print(f"  peak median  {r['peak_median_flits']:>7,.0f} flits")
print(f"  peak max     {r['peak_max_flits']:>7,.0f} flits  "
      f"({r['peak_max_pct']:.1f} % of one router, {r['peak_max_kbit']:.1f} kbit)")
print(f"  over capacity {r['routers_over_capacity']}/{r['routers_total']} routers")
print()
c = out["chip"]
print("=== whole chip (for context) ===")
print(f"  worst step  {c['worst_flits']:>8,} flits  {c['worst_pct']:>5.1f} %   {c['kbit_worst']:.1f} kbit")
print(f"  time mean   {c['mean_flits']:>8,.0f} flits  {c['mean_pct']:>5.1f} %   {c['kbit_mean']:.1f} kbit")
print()
print(f"written -> {out['_written']}")
