import pathlib

import numpy as np

R = pathlib.Path(r"C:\Users\yangz\Desktop\deepseek工位\Study2_Deliverable\results")
z = np.load(R / "placement_k3_double100pct_cap16_retrained.npz")
ab, d0, dt, hs = z["absorbed"], z["delays"], z["d_target"], z["hstar"]
K = 3
r0 = np.round(d0).astype(int) % K
rt = np.round(dt).astype(int) % K

print("=== r = d % k, all 65,536 connections ===")
print(f"{'r':>3}{'pre-mix':>12}{'post-mix':>12}")
for r in range(K):
    print(f"{r:>3}{(r0 == r).sum():>12,}{(rt == r).sum():>12,}")
print()
print(f"all d_target divisible by k ? {bool((rt == 0).all())}")
print()
print("=== absorbed vs not, post-mix ===")
print(f"  absorbed      {int(ab.sum()):>7,}")
print(f"  not absorbed  {int((~ab).sum()):>7,}")
print()
print("=== why the non-absorbed ones stay in the table ===")
H = z["hop"]
assign = z["assign"]
hact = H[assign[:, None], assign[None, :]]
eligible = (hs > 0) & (hs <= 14)
for tag, m in (("absorbed", ab),
               ("eligible, not absorbed", (~ab) & eligible),
               ("not eligible", (~ab) & ~eligible)):
    if m.sum() == 0:
        continue
    dh = hact[m].astype(int) - hs[m].astype(int)
    print(f"  {tag} ({int(m.sum()):,}):")
    print(f"     hop - hstar  mean {dh.mean():+.3f}  min {dh.min()}  max {dh.max()}")
    print(f"     ==0 {int((dh == 0).sum()):>6,}   >0 {int((dh > 0).sum()):>6,}   <0 {int((dh < 0).sum()):>6,}")
print()
print("=== pre-mix r of the absorbed set ===")
for r in range(K):
    print(f"  pre-mix r={r}: {int(((r0 == r) & ab).sum()):,}")
