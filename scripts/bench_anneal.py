"""Benchmark: original vs vectorised annealer on the same start and seed."""
import pathlib
import sys
import time

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import placement_sa as sa
from placement_fast import anneal_fast, realised_matrix

d = sa.load_delays()
hs = sa.hstar(d, 3)
hop = sa.hop_table(8)
eligible = hs >= 1
start = sa.construct(hs, eligible, 8, 4, seed=0)

n0 = int(realised_matrix(start, hop, hs, eligible).sum())
print(f"start: {n0:,} matched")

for iters in (2000, 5000):
    t0 = time.time()
    _, s_old = sa.anneal(start.copy(), hop, hs, eligible, iters, 6.0, 0.99985, seed=1)
    t_old = time.time() - t0

    t0 = time.time()
    _, s_new = anneal_fast(start.copy(), hop, hs, eligible, iters, 6.0, 0.99985, seed=1)
    t_new = time.time() - t0

    print(f"iters={iters:>6}  old {t_old:6.2f}s -> {s_old:,}   "
          f"new {t_new:6.2f}s -> {s_new:,}   speedup {t_old/t_new:5.1f}x   "
          f"({iters/t_new:.0f} it/s)")
