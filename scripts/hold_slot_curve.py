"""First pass at the hold-slot curve on the real delays (Study 2, Step 3).

Uses Study 1's sequential placement as the default, so H_ij comes from Manhattan
distance on the mesh.  Step 4 will replace the placement; the accounting does not
change.
"""
import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import hold_slot as hs

CKPT = HERE.parent / "checkpoints" / "delay_T100" / "final_delays.npz"


def sequential_hops(n_neurons, n_cores_side, hidden_width, delays):
    """Manhattan hop count between the cores a connection's endpoints land on.

    Study 1's rule: core(i) = floor(i * n_cores / n_total), i.e. contiguous blocks.
    A recurrent connection runs hidden2 -> hidden2, so both endpoints live among the
    256 hidden2 neurons.
    """
    n_cores = n_cores_side ** 2
    idx = np.arange(hidden_width)
    core = np.floor(idx * n_cores / n_neurons).astype(int)
    cx = core % n_cores_side
    cy = core // n_cores_side
    # delays has shape (hidden_width, hidden_width): [source, target]
    H = np.abs(cx[:, None] - cx[None, :]) + np.abs(cy[:, None] - cy[None, :])
    return H


def main():
    z = np.load(CKPT)
    key = "recurrent_delays" if "recurrent_delays" in z else z.files[0]
    d = np.round(z[key]).astype(int)   # 43 integer values 0..42, per the advisor
    print(f"delays: {key}, shape {d.shape}, range [{d.min()}, {d.max()}]")
    print(f"total connections: {d.size}")
    print(f"delay-step sum: {d.sum()}  (this is the buffer slots at k=0)")
    print()

    for side, label in ((2, "2x2"), (4, "4x4"), (8, "8x8")):
        H = sequential_hops(256, side, d.shape[0], d)
        n_routers = side * side
        print(f"=== {label} mesh, {n_routers} routers, sequential placement ===")
        print(f"    hop count: min {H.min()}, max {H.max()}, mean {H.mean():.2f}")
        print(f"    same-core connections (H=0): {int((H == 0).sum())}")
        print()
        print(f"    {'k':>3} {'hold':>8} {'buffer':>10} {'total':>10} "
              f"{'bits@9':>10} {'bits@32':>10} {'vs table':>10}")
        print("    " + "-" * 68)
        table_bits = d.size * 6
        for k in (0, 1, 2, 3, 4, 6, 8, 12, 21, 42):
            c = hs.capacity(d, H, k, n_routers)
            b9 = c["total_slots"] * 9
            b32 = c["total_slots"] * 32
            print(f"    {k:>3} {c['hold_slots']:>8} {c['buffer_slots']:>10} "
                  f"{c['total_slots']:>10} {b9:>10} {b32:>10} "
                  f"{table_bits/b32:>9.2f}x")
        print(f"    delay table: {table_bits} bit ({d.size} x 6)")
        print()


if __name__ == "__main__":
    main()
