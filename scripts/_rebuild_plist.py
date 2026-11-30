"""Rewrite the PLACEMENTS list in eval_all_mixes.py to cover every measured placement."""
import pathlib

P = pathlib.Path(__file__).resolve().parent / "eval_all_mixes.py"
t = P.read_text(encoding="utf-8")
i0 = t.index("PLACEMENTS = [")
i1 = t.index("]", i0) + 1

L = ["PLACEMENTS = ["]
L.append("    # pure r=0 baselines, six k/cap combinations")
for k in (2, 3):
    for cap in (4, 16, 64):
        L.append(f'    ("placement_k{k}_cap{cap}_retrained",  {k}, "pure"),')
L.append("    # 1 % exists only as the nested k=3/cap=16 run")
L.append('    ("placement_k3_absorb_mix1pct_cap16_retrained", 3, "mix"),')
L.append("    # single-layer mix 2..10 %, six k/cap each")
for frac in (2, 3, 4, 5, 6, 7, 8, 9, 10):
    for k in (2, 3):
        for cap in (4, 16, 64):
            L.append(f'    ("placement_k{k}_mix{frac}pct_cap{cap}_retrained", {k}, "mix"),')
L.append("    # single-layer mix 20/30/40/50/60/70/80/90/100 % at k=3 cap=16")
for frac in (20, 30, 40, 50, 60, 70, 80, 90, 100):
    L.append(f'    ("placement_k3_mix{frac}pct_cap16_retrained", 3, "mix"),')
L.append("    # double-layer mix 10..100 % at k=3 cap=16")
for frac in (10, 20, 30, 40, 50, 60, 70, 80, 90, 100):
    L.append(f'    ("placement_k3_double{frac}pct_cap16_retrained", 3, "double"),')
L.append("]")

t = t[:i0] + "\n".join(L) + t[i1:]
P.write_text(t, encoding="utf-8")
print(f"{sum(1 for l in L if l.strip().startswith('(\"placement'))} placements")
