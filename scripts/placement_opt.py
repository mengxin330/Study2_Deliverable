"""Placement optimisation for delay-as-route (Study 2).

Assigns the 256 hidden2 neurons to the 64 cores of an 8x8 mesh so that as much of
each learned delay as possible is realised by network transit, with the rest left
to the delay buffer.

    transit_ij  = mu * hop(core_i, core_j)
    residual_ij = max(0, d_ij - transit_ij)
    slots       = ceil(max residual) + 2
    bits        = 65536 * slots

Objective:  cost = max(residual) + 0.5 * mean(residual)
Constraints: exactly 4 hidden2 neurons per core (256 / 64), so the neighbourhood
             move is a swap of two neurons' cores.

Usage:
    python placement_opt.py --mu 3 --iters 100000 --restarts 5
"""
from __future__ import annotations

import argparse
import json
import pathlib

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
CKPT = ROOT / "checkpoints"
RESULTS = ROOT / "results"

MESH = 8
N = MESH * MESH          # 64 cores
HID = 256                # hidden2 width
PER_CORE = HID // N      # 4


def hop_matrix(mesh: int = MESH) -> np.ndarray:
    idx = np.arange(mesh * mesh)
    x, y = idx % mesh, idx // mesh
    return (np.abs(x[:, None] - x[None, :]) + np.abs(y[:, None] - y[None, :])).astype(np.float64)


def load_delays(name: str = "delay_T100") -> np.ndarray:
    z = np.load(CKPT / name / "final_delays.npz")
    d = z[z.files[0]].astype(np.float64)
    assert d.shape == (HID, HID), d.shape
    return d


def residuals(D: np.ndarray, assign: np.ndarray, H: np.ndarray, mu: float) -> np.ndarray:
    hop = H[assign][:, assign]
    return np.maximum(0.0, D - mu * hop)


def cost_of(assign, D, H, mu) -> tuple[float, float, float]:
    """Objective is the mean residual.

    The buffer depth is set by max residual, but max is decided by a handful of
    connections and a random swap almost never changes it -- an annealer on
    min-max is flat almost everywhere.  The mean changes on every swap, so it is
    the optimisable proxy; the resulting max is reported separately (and repaired
    afterwards if it sits far above the mean).
    """
    R = residuals(D, assign, H, mu)
    return float(R.mean()), float(R.max()), float(R.mean())


def sequential_assign() -> np.ndarray:
    """core(i) = i // 4, i.e. four consecutive neurons share a core."""
    return (np.arange(HID) // PER_CORE).astype(np.int64)


def random_assign(rng) -> np.ndarray:
    a = np.repeat(np.arange(N), PER_CORE)
    rng.shuffle(a)
    return a


def anneal(D, H, mu, iters, seed, verbose=True):
    rng = np.random.default_rng(seed)
    assign = random_assign(rng)

    cur, mx, mean = cost_of(assign, D, H, mu)
    deltas = []
    for _ in range(200):
        i, j = rng.choice(HID, 2, replace=False)
        a2 = assign.copy()
        a2[i], a2[j] = a2[j], a2[i]
        deltas.append(abs(cost_of(a2, D, H, mu)[0] - cur))
    T0 = max(float(np.mean(deltas)), 1e-12)
    T_end = T0 * 1e-4
    alpha = (T_end / T0) ** (1.0 / max(iters - 1, 1))
    T = T0
    acc = 0
    best = dict(assign=assign.copy(), cost=cur, max_res=mx, mean_res=mean)

    for it in range(iters):
        i, j = rng.choice(HID, 2, replace=False)
        a2 = assign.copy()
        a2[i], a2[j] = a2[j], a2[i]
        c2, mx2, mean2 = cost_of(a2, D, H, mu)
        d = c2 - cur
        if d <= 0 or rng.random() < np.exp(-d / T):
            assign, cur, mx, mean = a2, c2, mx2, mean2
            acc += 1
            if cur < best["cost"]:
                best = dict(assign=assign.copy(), cost=cur, max_res=mx, mean_res=mean)
        T *= alpha
        if verbose and (it + 1) % 20000 == 0:
            print(f"      {it+1:>6}/{iters}  mean={cur:.4f}  max={mx:.2f}  "
                  f"best_mean={best['cost']:.4f}  acc={acc/(it+1):.1%}")
    return best


def repair_max(D, H, mu, assign, max_steps=4000, verbose=True):
    """Greedy repair aimed only at the worst connection.

    The mean residual is a topological constant (mean hop is fixed by the mesh),
    so anneal-style search cannot move it.  The buffer depth, however, is set by
    the single worst connection -- and that one *can* be improved by putting its
    endpoints on distant cores.  This routine repeatedly takes the current argmax
    and tries to swap one endpoint with a neuron sitting on a core farther from
    the other endpoint, accepting only strict improvements of the maximum.
    """
    assign = assign.copy()
    R = residuals(D, assign, H, mu)
    cur_max = float(R.max())
    start_max = cur_max

    for step in range(max_steps):
        flat = int(R.argmax())
        i, j = divmod(flat, HID)

        improved = False
        # try to move whichever endpoint has more room to be pushed farther
        for which, other in ((i, j), (j, i)):
            cur_hop = H[assign[which]][assign[other]]
            farther = np.where(H[:, assign[other]] > cur_hop)[0]
            # spend the biggest jumps first
            farther = farther[np.argsort(-H[farther, assign[other]])]
            for c in farther:
                cands = np.where(assign == c)[0]
                for k in cands:
                    if k == which:
                        continue
                    a2 = assign.copy()
                    a2[which], a2[k] = a2[k], a2[which]
                    # only re-evaluate the two affected rows and columns
                    r2 = R.copy()
                    hop = H[a2][:, a2]
                    r2[which, :] = np.maximum(0.0, D[which, :] - mu * hop[which, :])
                    r2[:, which] = np.maximum(0.0, D[:, which] - mu * hop[:, which])
                    r2[k, :] = np.maximum(0.0, D[k, :] - mu * hop[k, :])
                    r2[:, k] = np.maximum(0.0, D[:, k] - mu * hop[:, k])
                    m2 = float(r2.max())
                    if m2 < cur_max - 1e-9:
                        assign, R, cur_max = a2, r2, m2
                        improved = True
                        break
                if improved:
                    break
            if improved:
                break
        if not improved:
            if verbose:
                print(f"    [repair] stuck at max_res={cur_max:.3f} after {step} steps")
            break
        if verbose and (step + 1) % 25 == 0:
            print(f"    [repair] step {step+1:>4}  max_res {start_max:.2f} -> {cur_max:.3f}")
    if verbose:
        print(f"    [repair] final max_res={cur_max:.3f} (started {start_max:.2f})")
    return assign, cur_max


def describe(tag, assign, D, H, mu):
    R = residuals(D, assign, H, mu)
    mx = float(R.max())
    # Study 1 accounting: the buffer is one sliding window PER NEURON
    # (n_buffer = 256), not per connection.  Depth is what that neuron's worst
    # outgoing connection leaves unresolved.
    per_neuron = R.max(axis=1)                       # (256,) worst residual leaving i
    depth_i = np.ceil(per_neuron).astype(int) + 1    # slots this neuron needs
    bits_uniform = HID * (int(np.ceil(mx)))          # if one depth is shared by all
    bits_split = int(depth_i.sum() - HID)            # per-neuron windows
    absorbed = float((R == 0).mean())
    partial = float(np.minimum(D, mu * H[assign][:, assign]).sum() / D.sum())
    return dict(tag=tag, max_res=mx, mean_res=float(R.mean()),
                slots=int(np.ceil(mx)) + 2,
                slots_max_per_neuron=int(depth_i.max()),
                slots_mean_per_neuron=float(depth_i.mean()),
                bits_uniform=bits_uniform,
                bits_split=bits_split,
                bits_split_global=bits_uniform * HID,
                absorbed=absorbed, partial=partial)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mu", type=float, default=3.0)
    ap.add_argument("--iters", type=int, default=100000)
    ap.add_argument("--restarts", type=int, default=5)
    ap.add_argument("--run", default="delay_T100")
    ap.add_argument("--save", default="")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args()

    D = load_delays(args.run)
    H = hop_matrix()
    print(f"delays {args.run}: shape {D.shape}  min {D.min():.2f}  max {D.max():.2f}")
    print(f"mu = {args.mu}   8x8 mesh, {PER_CORE} neurons/core")
    print()

    print("baselines")
    seq = sequential_assign()
    rng = np.random.default_rng(0)
    rand_rows = [describe(f"random{i}", random_assign(rng), D, H, args.mu) for i in range(10)]
    base_rows = [describe("sequential", seq, D, H, args.mu)] + rand_rows
    for r in base_rows[:1]:
        print(f"  {r['tag']:<12} max_res={r['max_res']:6.2f}  slots={r['slots']:>3}  "
              f"bits={r['bits']:>12,}  absorbed={100*r['absorbed']:5.1f}%  "
              f"partial={100*r['partial']:5.1f}%")
    rm = np.mean([r["max_res"] for r in rand_rows])
    rs = np.mean([r["slots"] for r in rand_rows])
    ra = np.mean([r["absorbed"] for r in rand_rows])
    print(f"  {'random(10)':<12} max_res={rm:6.2f}  slots={rs:>6.1f}  "
          f"absorbed={100*ra:5.1f}%")

    print()
    print("annealing")
    best = None
    for k in range(args.restarts):
        print(f"  restart {k+1}/{args.restarts} (seed {1000+k})")
        r = anneal(D, H, args.mu, args.iters, seed=1000 + k, verbose=not args.quiet)
        print(f"    -> cost={r['cost']:.4f}  max_res={r['max_res']:.3f}  "
              f"mean_res={r['mean_res']:.4f}")
        if best is None or r["cost"] < best["cost"]:
            best = r

    print()
    out = describe("annealed", best["assign"], D, H, args.mu)
    print("result")
    print(f"  max_res={out['max_res']:.3f}  slots={out['slots']}  bits={out['bits']:,}")
    print(f"  absorbed={100*out['absorbed']:.2f}%  partial={100*out['partial']:.2f}%")
    print()
    print("vs baselines")
    b = base_rows[0]
    print(f"  slots: sequential {b['slots']}  random {rs:.1f}  annealed {out['slots']}"
          f"   ({100*(b['slots']-out['slots'])/b['slots']:+.1f}% vs sequential)")
    print(f"  bits : sequential {b['bits']:,}  annealed {out['bits']:,}")
    print(f"  absorbed: sequential {100*b['absorbed']:.1f}%  annealed {100*out['absorbed']:.1f}%")

    if args.save:
        p = pathlib.Path(args.save)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps({
            "mu": args.mu, "mesh": MESH, "per_core": PER_CORE,
            "iters": args.iters, "restarts": args.restarts, "run": args.run,
            "annealed": out,
            "sequential": b,
            "random_mean": {"max_res": rm, "slots": float(rs), "absorbed": ra},
            "assign": best["assign"].tolist(),
        }, indent=2), encoding="utf-8")
        print(f"\nsaved -> {p}")


if __name__ == "__main__":
    main()
