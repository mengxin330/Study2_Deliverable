"""Histogram of the ideal hop count H* = floor(d/k) for the real delays.

Pure counting: no placement, no energy.  Answers two questions:
  * how many connections have H* >= 1, i.e. are eligible at all
  * what the H* distribution looks like, which bounds what any placement can match
"""
import pathlib

import numpy as np

CKPT = pathlib.Path(r"C:\Users\yangz\Desktop\deepseek工位\Study2_Deliverable\checkpoints\delay_T100\final_delays.npz")
d = np.round(np.load(CKPT)["layer0"]).astype(int).ravel()
N = d.size
print(f"connections: {N:,}")
print(f"delay range: {d.min()}..{d.max()},  mean {d.mean():.2f}")
print()

print(f"{'k':>3} {'H*=0 (excluded)':>16} {'eligible':>10} {'H* max':>7} {'>14 (unreachable)':>18}")
print("-" * 62)
for k in (1, 2, 3, 4, 6, 8):
    hs = d // k
    zero = int((hs == 0).sum())
    elig = N - zero
    over = int((hs > 14).sum())
    print(f"{k:>3} {zero:>16,} {elig:>10,} {hs.max():>7} {over:>18,}")

print()
print("H* histogram for k = 1, 3, 6 (eligible connections only)")
print(f"{'H*':>4} {'k=1':>10} {'k=3':>10} {'k=6':>10}")
print("-" * 38)
for h in range(0, 15):
    row = []
    for k in (1, 3, 6):
        hs = d // k
        row.append(int((hs == h).sum()))
    print(f"{h:>4} {row[0]:>10,} {row[1]:>10,} {row[2]:>10,}")

print()
print("delay histogram (43 values)")
print(f"{'d':>3} {'count':>9}")
print("-" * 14)
for v in range(0, int(d.max()) + 1):
    c = int((d == v).sum())
    if c:
        print(f"{v:>3} {c:>9,}")
