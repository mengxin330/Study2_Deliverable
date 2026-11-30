"""Two absorption tables from the placement json files.

Table 1: six (k, cap) groups against mix 0..10 %.
Table 2: k=3 cap=16, single-layer 0..100 % then two-layer 10..100 %.
"""
import json
import pathlib

R = pathlib.Path(r"C:\Users\yangz\Desktop\deepseek工位\Study2_Deliverable\results")
DASH = "-"


def get(stem):
    p = R / f"{stem}.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else None


def cell(v, w=7):
    return f"{v:>{w},}" if v is not None else f"{DASH:>{w}}"


# ---------------- table 1 ----------------
G = [(2, 4), (2, 16), (2, 64), (3, 4), (3, 16), (3, 64)]
F1 = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10]

print("TABLE 1   absorbed connections        rows = (k, cap)      cols = mix fraction (%)")
h = "group".ljust(13) + "".join(f"{f:>7}" for f in F1)
print(h)
print("=" * len(h))

tab = {}
for k, cap in G:
    row = []
    for f in F1:
        if f == 0:
            stem = f"placement_k{k}_cap{cap}_retrained"
        elif f == 1:
            stem = (f"placement_k3_absorb_mix1pct_cap16_retrained"
                    if (k, cap) == (3, 16) else f"placement_k{k}_mix1pct_cap{cap}_retrained")
        else:
            stem = f"placement_k{k}_mix{f}pct_cap{cap}_retrained"
        d = get(stem)
        row.append(d["absorbed"] if d else None)
    tab[(k, cap)] = row
    print(f"k={k}, cap={cap}".ljust(13) + "".join(cell(v) for v in row))

print()
print("delta 0 -> 10 %:")
for k, cap in G:
    r = tab[(k, cap)]
    print(f"  k={k} cap={cap:<3}   {r[0]:,} -> {r[10]:,}   +{r[10]-r[0]:,}")

# ---------------- table 2 ----------------
print()
print()
cols = ([("1", f) for f in [0, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100]]
        + [("2", f) for f in (10, 20, 30, 40, 50, 60, 70, 80, 90, 100)])
vals = []
for lay, f in cols:
    stem = ((f"placement_k3_cap16_retrained" if f == 0
             else f"placement_k3_mix{f}pct_cap16_retrained") if lay == "1"
            else f"placement_k3_double{f}pct_cap16_retrained")
    d = get(stem)
    vals.append(d["absorbed"] if d else None)

print("TABLE 2   k = 3, cap = 16        single layer 0..100 %  then  two layers 10..100 %")
print("frac".ljust(13) + "".join(f"{c[1]:>7}" for c in cols))
print("layer".ljust(13) + "".join(f"{c[0]:>7}" for c in cols))
print("=" * (13 + 7 * len(cols)))
print("absorbed".ljust(13) + "".join(cell(v) for v in vals))
print("bits".ljust(13) + "".join(cell(v * 6 if v else None) for v in vals))
print("% of table".ljust(13) + "".join(f"{100*v/65536:>7.2f}" if v else f"{DASH:>7}" for v in vals))
