"""Parallel driver for the step-level hold simulation.

Each inference is independent —it owns its own router state and reads the
group table read-only —so it is a clean parallel unit.

On 18 cores the full 2264-sample run takes a couple of minutes instead of ~45.

    python sim_hold_steps_parallel.py                 # all samples, all cores
    python sim_hold_steps_parallel.py 200             # first 200
    python sim_hold_steps_parallel.py 2264 8          # 8 workers
"""
from __future__ import annotations

import collections
import json
import os
import pathlib
import sys
import time

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

import sim_hold_steps as shs
# v2 = corrected immediate-packet model (blocking, not multi-step).  shs is
# still needed for build_groups / S / CAP / K / FLIT_BITS.
import sim_hold_steps_v3 as sim


# Worker processes must not each spawn a BLAS thread pool.
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

GROUPS = None
SPIKE_TABLE = None


def _init(groups, neu, tt, samp):
    global GROUPS, SPIKE_TABLE
    GROUPS = groups
    SPIKE_TABLE = (neu, tt, samp)


def _reduce(dv):
    dmax = int(dv.max()) if dv.size else -1
    hist = (np.bincount(dv, minlength=max(dmax + 1, 1))
            if dv.size else np.zeros(1, np.int64))
    return {
        "n": int(dv.size),
        "sum": float(dv.sum()) if dv.size else 0.0,
        "sumsq": float((dv.astype(np.float64) ** 2).sum()) if dv.size else 0.0,
        "nonzero": int((dv != 0).sum()),
        "max": dmax,
        "hist": hist.astype(np.int64),
    }


def _work(si):
    neu, tt, samp = SPIKE_TABLE
    m = samp == si
    by_neuron = collections.defaultdict(list)
    for n, t in zip(neu[m].tolist(), tt[m].tolist()):
        by_neuron[n].append(t)
    res = sim.simulate(by_neuron, GROUPS)
    if res is None:
        return None
    arr, des = res["arrival"], res["designed"]
    ok = arr >= 0
    dv = (arr - des).astype(np.int32)
    is_hold = res["is_hold"]

    hold_mask = ok & is_hold
    imm_mask = ok & ~is_hold
    h_hold = _reduce(dv[hold_mask])
    h_imm = _reduce(dv[imm_mask])

    # Per-group delta, worst over the instances of that group inside this sample.
    # Two arrays because the two packet kinds land on different connections:
    #   hold groups  -> absorbed connections, keyed by (source, core, d)
    #   imm  groups  -> the non-absorbed connections on that target core,
    #                   keyed by (source, core)
    n_g = len(GROUPS)
    per_group = np.zeros(n_g, dtype=np.int8)
    per_group_imm = np.zeros(n_g, dtype=np.int8)
    gi_h = res["inst_group"][hold_mask]
    if gi_h.size:
        np.maximum.at(per_group, gi_h, dv[hold_mask].astype(np.int8))
    gi_i = res["inst_group"][imm_mask]
    if gi_i.size:
        np.maximum.at(per_group_imm, gi_i, dv[imm_mask].astype(np.int8))

    return {
        "si": si,
        "hold": h_hold,
        "imm": h_imm,
        "never": int((~ok).sum()),
        "peak": res["peak_occ"].astype(np.int32),
        "chip_peak": int(res["chip_sum"].max()),
        "chip_mean": float(res["chip_sum"][res["chip_sum"] > 0].mean())
        if (res["chip_sum"] > 0).any() else 0.0,
        "ov_ev": res["overflow_events"],
        "ov_pk": res["overflow_packets"],
        "n_inst": res["n_instances"],
        "per_group": per_group,
        "per_group_imm": per_group_imm,
    }


def main():
    """usage: sim_hold_steps_parallel.py [n_samples|0|-] [n_workers] [placement_stem]

    PowerShell drops an empty "" argument, which shifts everything; detect a
    stem arriving in any position and treat 0 / "-" / "" as "all samples".
    """
    args = sys.argv[1:]
    stem = (next((a for a in args if a.startswith("placement_")),
                 "placement_k3_double100pct_cap16_retrained"))
    rest = [a for a in args if a != stem]
    n_lim = 0
    if rest and rest[0] not in ("", "-", "0"):
        n_lim = int(rest[0])
    # Leave two logical cores for the OS and the DSH host process; this box has
    # 18 logical / 14 physical, and saturating all 18 makes everything else lag.
    default_workers = max(1, (os.cpu_count() or 4) - 2)
    n_workers = int(rest[1]) if len(rest) > 1 else default_workers
    n_lim = n_lim or None
    tag = stem.replace("placement_", "").replace("_retrained", "")
    out_sim = shs.R / f"hold_steps_sim_{tag}.json"
    out_grp = shs.R / f"hold_delta_groups_{tag}.json"

    t0 = time.time()
    groups, n_hold_g, n_imm_g = shs.build_groups(stem)
    sp = np.load(shs.S)
    keep = sp["layer"] == 1
    neu, tt, samp = sp["neuron"][keep], sp["time_step"][keep], sp["sample"][keep]
    n_total = int(samp.max()) + 1
    idx = list(range(n_total if n_lim is None else min(n_lim, n_total)))

    print(f"placement {stem}")
    print(f"groups    {len(groups):,}  (hold {n_hold_g:,} + immediate {n_imm_g:,})")
    print(f"samples   {len(idx):,} of {n_total}")
    print(f"workers   {n_workers}")

    import multiprocessing as mp
    t_build = time.time() - t0

    # Restricted Windows sandboxes forbid opening a named pipe, which is what
    # multiprocessing.Pool needs for its queues ("[WinError 5]" inside
    # multiprocessing/connection.py:CreateFile).  Fall back to a plain serial
    # loop when the pool cannot be created, so the run still completes
    # unattended -- about 45 min for 2264 samples instead of 10.
    global GROUPS, SPIKE_TABLE
    GROUPS, SPIKE_TABLE = groups, (neu, tt, samp)
    results = None
    if n_workers > 1:
        try:
            chunksize = max(1, len(idx) // (n_workers * 8))
            with mp.Pool(n_workers, initializer=_init,
                         initargs=(groups, neu, tt, samp)) as pool:
                results = pool.map(_work, idx, chunksize=chunksize)
        except (PermissionError, OSError) as e:
            print(f"  ! multiprocessing unavailable ({type(e).__name__}: {e})")
            print("  ! falling back to a serial loop")
            results = None
    if results is None:
        if n_workers <= 1:
            print("  serial mode (requested)")
        results = [_work(si) for si in idx]

    dt = time.time() - t0
    results = [r for r in results if r is not None]

    def _merge(key):
        n_ps = max((len(r[key]["hist"]) for r in results), default=0)
        h = np.zeros(max(n_ps, 1), dtype=np.int64)
        for r in results:
            hh = r[key]["hist"]
            if hh.size > h.size:
                h = np.pad(h, (0, hh.size - h.size))
            h[:hh.size] += hh
        n = int(h.sum())
        mean = (sum(r[key]["sum"] for r in results) / n) if n else 0.0
        var = ((sum(r[key]["sumsq"] for r in results) / n) - mean ** 2) if n else 0.0
        dmax = int(max((r[key]["max"] for r in results), default=-1))

        def pct(q, _h=h, _n=n):
            if not _n:
                return 0.0
            c = np.cumsum(_h) / _n * 100.0
            return float(np.searchsorted(c, q))

        return {
            "n": n, "mean": mean, "std": float(np.sqrt(max(var, 0.0))),
            "dmax": dmax, "hist": h, "pct": pct,
            "p": {q: pct(q) for q in (0, 50, 90, 95, 99, 99.9, 100)},
            "zero": int(h[0]) if h.size else 0,
        }

    hold_stat = _merge("hold")
    imm_stat = _merge("imm")

    peak_all = np.zeros(shs.SIDE * shs.SIDE, dtype=np.int32)
    for r in results:
        peak_all = np.maximum(peak_all, r["peak"])
    never = sum(r["never"] for r in results)
    ov_ev = sum(r["ov_ev"] for r in results)
    ov_pk = sum(r["ov_pk"] for r in results)
    tot_inst = sum(r["n_inst"] for r in results)

    print(f"\nfinished in {dt:.1f}s  (setup {t_build:.1f}s, {len(results)} samples)")
    print(f"  instances          {tot_inst:,}"
          f"  (hold {hold_stat['n']:,} + immediate {imm_stat['n']:,} delivered)")
    print(f"  never delivered    {never:,}")
    print(f"  overflow events    {ov_ev:,}")
    print(f"  rejected instances {ov_pk:,}  "
          f"({100*ov_pk/max(tot_inst,1):.2f} % of instances, retries counted)")

    for tag, st in (("hold packets", hold_stat), ("immediate packets", imm_stat)):
        print()
        print(f"=== {tag}: delta = actual - designed (steps) ===")
        if not st["n"]:
            print("  (none)")
            continue
        for q in (0, 50, 90, 95, 99, 99.9, 100):
            print(f"  p{q:<5}{st['p'][q]:>9.1f}")
        print(f"  mean {st['mean']:>8.3f}   std {st['std']:.3f}")
        print(f"  delta == 0  {st['zero']:>10,}  "
              f"({100*st['zero']/st['n']:.2f} %)")
        for v in range(0, st["dmax"] + 1):
            c = int(st["hist"][v]) if v < st["hist"].size else 0
            if c:
                print(f"    delta {v}: {c:>10,} ({100*c/st['n']:>5.2f} %)")
    print()
    print(f"=== per-router peak (capacity {shs.CAP}) ===")
    print(f"  max {int(peak_all.max()):,}  mean {peak_all.mean():.0f}  "
          f"routers at capacity {int((peak_all >= shs.CAP).sum())}/64")
    for q in (50, 90, 99, 100):
        v = np.percentile(peak_all, q)
        print(f"  p{q:<4}{v:>9,.0f} flits  ({100*v/shs.CAP:>5.1f} %)")

    chip_peaks = np.array([r["chip_peak"] for r in results], dtype=np.int64)
    chip_means = np.array([r["chip_mean"] for r in results], dtype=np.float64)
    chip_peak = int(chip_peaks.max())
    chip_cap = shs.CAP * shs.SIDE * shs.SIDE
    print()
    print("=== chip-level total hold occupancy (all routers, one step) ===")
    print(f"  per-sample peak : mean {chip_peaks.mean():,.0f}  "
          f"median {np.median(chip_peaks):,.0f}  max {chip_peak:,} flits")
    print(f"  per-sample mean : mean {chip_means.mean():,.0f} flits")
    print(f"  worst step / {chip_cap:,} flits     = {100*chip_peak/chip_cap:.1f} %")
    print(f"  worst step @{shs.FLIT_BITS} bit          = "
          f"{chip_peak*shs.FLIT_BITS/1000:,.1f} kbit "
          f"(capacity {chip_cap*shs.FLIT_BITS/1000:,.0f} kbit)")
    print(f"  mean  @{shs.FLIT_BITS} bit          = "
          f"{chip_means.mean()*shs.FLIT_BITS/1000:,.1f} kbit")

    def _stat_json(st):
        if not st["n"]:
            return None
        return {
            "n": int(st["n"]),
            "mean": st["mean"],
            "std": st["std"],
            "zero_fraction": float(st["zero"] / st["n"]),
            "percentiles": {f"p{q}": st["p"][q]
                            for q in (0, 50, 90, 95, 99, 99.9, 100)},
            "histogram": {int(v): int(st["hist"][v])
                          for v in range(0, min(st["dmax"] + 1, st["hist"].size))},
        }

    out = {
        "placement": stem,
        "k": shs.K,
        "cap": shs.CAP,
        "flit_bits": shs.FLIT_BITS,
        "n_groups": len(groups),
        "n_hold_groups": n_hold_g,
        "n_immediate_groups": n_imm_g,
        "samples": len(results),
        "instances": tot_inst,
        "never_delivered": never,
        "overflow_events": ov_ev,
        "rejected_instances": ov_pk,
        "wall_time_s": dt,
        "workers": n_workers,
        "delta_hold": _stat_json(hold_stat),
        "delta_immediate": _stat_json(imm_stat),
        "per_router_peak": [int(x) for x in peak_all],
        "chip": {
            "capacity_flits": chip_cap,
            "per_sample_peak_mean": float(chip_peaks.mean()),
            "per_sample_peak_median": float(np.median(chip_peaks)),
            "worst_flits": chip_peak,
            "worst_pct": 100.0 * chip_peak / chip_cap,
            "worst_kbit": chip_peak * shs.FLIT_BITS / 1000,
            "mean_flits": float(chip_means.mean()),
            "mean_kbit": float(chip_means.mean()) * shs.FLIT_BITS / 1000,
        },
    }
    dst = out_sim
    dst.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nwritten -> {dst}")

    # ---- per-group delta: worst over samples, and the worst single samples ----
    n_g = len(groups)
    group_worst = np.zeros(n_g, dtype=np.int8)
    group_worst_imm = np.zeros(n_g, dtype=np.int8)
    for r in results:
        np.maximum(group_worst, r["per_group"], out=group_worst)
        np.maximum(group_worst_imm, r["per_group_imm"], out=group_worst_imm)

    # hold groups land on absorbed connections, imm groups on the surviving ones
    hold_idx = np.array([gi for gi, g in enumerate(groups) if g[4] > 0], dtype=np.int32)
    imm_idx = np.array([gi for gi, g in enumerate(groups) if g[4] == 0], dtype=np.int32)
    gw = group_worst[hold_idx]
    gw_imm = group_worst_imm[imm_idx]

    # three ways to pick "the worst sample"
    by_hold = max(results, key=lambda r: r["hold"]["sum"])
    by_total = max(results, key=lambda r: r["hold"]["sum"] + r["imm"]["sum"])
    by_max = max(results, key=lambda r: max(r["hold"]["max"], r["imm"]["max"]))

    keys = np.array([[groups[gi][0], groups[gi][1][-1], groups[gi][3]]
                     for gi in hold_idx], dtype=np.int32)
    keys_imm = np.array([[groups[gi][0], groups[gi][1][-1]]
                         for gi in imm_idx], dtype=np.int32)
    mean_H = float(np.mean([groups[gi][2] for gi in hold_idx]))

    def pack(v):
        return {
            "nonzero_groups": int((v > 0).sum()),
            "mean_over_all_groups": float(v.mean()),
            "max": int(v.max()),
            "histogram": {int(x): int((v == x).sum())
                          for x in range(0, int(v.max()) + 1)} if v.max() > 0 else {"0": n_g},
        }

    outp = {
        "placement": stem,
        "k": shs.K,
        "n_hold_groups": int(hold_idx.size),
        "n_imm_groups": int(imm_idx.size),
        "n_total_groups": n_g,
        "mean_H": mean_H,
        "group_keys": "hold: [source_neuron, target_core, d_designed]",
        "imm_group_keys": "imm: [source_neuron, target_core]",
        "variants": {
            "worst": {
                "definition": "per-group max delta over all samples",
                "sample": None,
                **pack(gw),
            },
            "sample_max_hold_sum": {
                "definition": "the sample with the largest sum of hold deltas",
                "sample": int(by_hold["si"]),
                "total_delta": float(by_hold["hold"]["sum"]),
                **pack(by_hold["per_group"][hold_idx]),
            },
            "sample_max_total_delta": {
                "definition": "the sample with the largest sum of hold + immediate deltas",
                "sample": int(by_total["si"]),
                "total_delta": float(by_total["hold"]["sum"] + by_total["imm"]["sum"]),
                **pack(by_total["per_group"][hold_idx]),
            },
            "sample_max_single_delta": {
                "definition": "the sample with the largest single-packet delta",
                "sample": int(by_max["si"]),
                "max_delta": int(max(by_max["hold"]["max"], by_max["imm"]["max"])),
                **pack(by_max["per_group"][hold_idx]),
            },
        },
        "keys": keys.tolist(),
        "worst": gw.tolist(),
        "by_hold_sum": by_hold["per_group"][hold_idx].tolist(),
        "by_total": by_total["per_group"][hold_idx].tolist(),
        "by_single": by_max["per_group"][hold_idx].tolist(),
        "imm": {
            "keys": keys_imm.tolist(),
            "worst": gw_imm.tolist(),
            "by_hold_sum": by_hold["per_group_imm"][imm_idx].tolist(),
            "by_total": by_total["per_group_imm"][imm_idx].tolist(),
            "by_single": by_max["per_group_imm"][imm_idx].tolist(),
        },
    }
    dst2 = out_grp
    dst2.write_text(json.dumps(outp, indent=2), encoding="utf-8")

    print()
    print(f"=== per-group delta (hold groups {hold_idx.size:,} / imm groups {imm_idx.size:,}) ===")
    for name, v, extra in (
        ("worst (per-group max)", gw, ""),
        ("sample max hold sum", by_hold["per_group"][hold_idx],
         f"  sample {by_hold['si']}, sum {by_hold['hold']['sum']:.0f}"),
        ("sample max TOTAL delta", by_total["per_group"][hold_idx],
         f"  sample {by_total['si']}, sum {by_total['hold']['sum'] + by_total['imm']['sum']:.0f}"),
        ("sample max single delta", by_max["per_group"][hold_idx],
         f"  sample {by_max['si']}, max {max(by_max['hold']['max'], by_max['imm']['max'])}"),
    ):
        print(f"  HOLD {name:<26} nonzero {int((v > 0).sum()):>5} / {hold_idx.size}"
              f"   max {int(v.max()):>3}   sum {int(v.sum()):>8,}{extra}")
    for name, v, extra in (
        ("worst (per-group max)", gw_imm, ""),
        ("sample max hold sum", by_hold["per_group_imm"][imm_idx],
         f"  sample {by_hold['si']}"),
        ("sample max TOTAL delta", by_total["per_group_imm"][imm_idx],
         f"  sample {by_total['si']}"),
        ("sample max single delta", by_max["per_group_imm"][imm_idx],
         f"  sample {by_max['si']}"),
    ):
        print(f"  IMM  {name:<26} nonzero {int((v > 0).sum()):>5} / {imm_idx.size}"
              f"   max {int(v.max()):>3}   sum {int(v.sum()):>8,}{extra}")
    print(f"\nwritten -> {dst2}")


if __name__ == "__main__":
    main()
