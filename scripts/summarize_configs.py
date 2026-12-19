"""One table for all placement configurations: timing, accuracy, net result.

Reads whatever is available and marks missing pieces instead of failing, so it can
be re-run while the simulations are still finishing.

Run from Study2_Deliverable/scripts:
    python summarize_configs.py
"""
import json
import pathlib

R = pathlib.Path(__file__).resolve().parent.parent / "results"

CONFIGS = [
    ("单层 20 %", "k3_mix20pct_cap16", 4647),
    ("单层 50 %", "k3_mix50pct_cap16", 5548),
    ("单层 60 %", "k3_mix60pct_cap16", 5798),
    ("单层 70 %", "k3_mix70pct_cap16", 6095),
    ("单层 80 %", "k3_mix80pct_cap16", 6377),
    ("单层 90 %", "k3_mix90pct_cap16", 6687),
    ("单层 100 %", "k3_mix100pct_cap16", 6937),
    ("双层 50 %", "k3_double50pct_cap16", 8177),
    ("双层 100 %", "k3_double100pct_cap16", 9414),
]

E_ACC = 10.0          # pJ, one SRAM access
E_HOP = 3.5           # pJ, one link hop
FLIT_BITS = 32
DELAY_BITS = 6
N_ENTRY = 65536
V_SAVE_uJ = 12.0223   # window read saved
T_SAVE_uJ = 12.0223   # delay-table read saved
BASE_uJ = 32.3612
MEAN_H_SHORT = 5.3    # mean Manhattan distance on an 8x8 mesh


def load(p):
    if not p.is_file():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return None


rows = []
for label, stem, n_abs in CONFIGS:
    sim = load(R / f"hold_steps_sim_{stem}.json")
    acc = load(R / f"hold_accuracy_{stem}.json")
    row = {"label": label, "stem": stem, "absorbed": n_abs}

    if sim:
        row["hold_mean"] = sim["delta_hold"]["mean"]
        row["hold_p99"] = sim["delta_hold"]["percentiles"]["p99"]
        row["hold_max"] = sim["delta_hold"]["percentiles"]["p100"]
        row["hold_zero"] = sim["delta_hold"]["zero_fraction"]
        row["imm_mean"] = sim["delta_immediate"]["mean"]
        row["imm_zero"] = sim["delta_immediate"]["zero_fraction"]
        row["peak"] = sim["per_router_peak"]
        row["cap"] = sim["cap"]
        row["flit_bits"] = sim["flit_bits"]
        row["n_hold"] = sim.get("n_hold_groups", 0)
        row["n_imm"] = sim.get("n_imm_groups", 0)
        row["chip_worst"] = sim["chip"]["worst_flits"]
        row["chip_mean"] = sim["chip"]["mean_flits"]

    if acc:
        by = {v["label"]: v for v in acc["variants"]}
        row["acc_base"] = acc["baseline_acc"]
        for k in ("worst", "sample_hold", "sample_total", "sample_single"):
            if k in by:
                row[f"acc_{k}"] = by[k]["acc"]
                row[f"d_{k}"] = by[k]["delta_vs_baseline_pt"]

    rows.append(row)

# ---- timing ----
print("=" * 118)
print("时序：hold 包与即时包的到达偏移（步）")
print("=" * 118)
print(f"{'配置':<12}{'hold组':>8}{'imm组':>8}{'hold准时':>10}{'hold p99':>10}"
      f"{'hold max':>10}{'hold均值':>10}{'imm准时':>10}{'imm均值':>10}")
for r in rows:
    if "hold_mean" not in r:
        print(f"{r['label']:<12}{'—':>8}{'—':>8}{'(仿真未完成)':>10}")
        continue
    print(f"{r['label']:<12}{r['n_hold']:>8,}{r['n_imm']:>8,}"
          f"{100*r['hold_zero']:>9.2f}%{r['hold_p99']:>10.0f}{r['hold_max']:>10.0f}"
          f"{r['hold_mean']:>10.3f}{100*r['imm_zero']:>9.2f}%{r['imm_mean']:>10.3f}")

# ---- accuracy ----
print()
print("=" * 118)
print("精度（%）  baseline 固定")
print("=" * 118)
base = next((r.get("acc_base") for r in rows if r.get("acc_base")), None)
print(f"baseline   {base if base is not None else '—'}")
print()
print(f"{'配置':<12}{'worst':>10}{'sample_hold':>13}{'sample_total':>14}"
      f"{'sample_single':>15}{'  最好一份':>12}")
for r in rows:
    if "acc_worst" not in r:
        print(f"{r['label']:<12}{'(精度未跑)':>10}")
        continue
    vals = [r.get(f"d_{k}") for k in ("worst", "sample_hold", "sample_total", "sample_single")]
    best = max(v for v in vals if v is not None)
    print(f"{r['label']:<12}{r['d_worst']:>+10.4f}{r['d_sample_hold']:>+13.4f}"
          f"{r['d_sample_total']:>+14.4f}{r['d_sample_single']:>+15.4f}{best:>+12.4f}")

# ---- storage ----
print()
print("=" * 118)
print("净存储（kbit）   hold 用 Σ每核峰值（每核私有，不能跨核共享）")
print("=" * 118)
print(f"{'配置':<12}{'吸收':>8}{'表节省':>10}{'hold(Σ峰)':>12}{'flag':>9}{'净存储':>13}")
for r in rows:
    if "peak" not in r:
        print(f"{r['label']:<12}{r['absorbed']:>8,}{'(仿真未完成)':>10}")
        continue
    hold_sum = sum(r["peak"])
    hold_kbit = hold_sum * r["flit_bits"] / 1000
    save_kbit = r["absorbed"] * DELAY_BITS / 1000
    flag_kbit = 1.0
    net = save_kbit - hold_kbit - flag_kbit
    r["hold_kbit"] = hold_kbit
    r["net_storage"] = net
    print(f"{r['label']:<12}{r['absorbed']:>8,}{save_kbit:>10.1f}{hold_kbit:>12.1f}"
          f"{flag_kbit:>9.1f}{net:>13.1f}")

# ---- energy ----
print()
print("=" * 118)
print("净能量（uJ）  额外包只付『比基线多出来的跳』")
print("=" * 118)
print(f"{'配置':<12}{'省':>9}{'额外跳':>10}{'额外(hop)':>11}{'额外(buf)':>11}"
      f"{'额外总':>10}{'净能量':>11}")
for r in rows:
    if "n_hold" not in r:
        continue
    # hold packet instances: the delivered count covers the WHOLE test set, while
    # the saved energy is per inference.  Divide by the sample count so both sides
    # of the subtraction are per inference.
    sim = load(R / f"hold_steps_sim_{r['stem']}.json")
    n_pkts_total = sim["delta_hold"]["n"] if sim and sim.get("delta_hold") else 0
    n_samp = sim.get("samples", 1) if sim else 1
    n_pkts = n_pkts_total / max(n_samp, 1)
    # mean hops actually taken: read the real per-configuration value instead of
    # assuming a constant, because mix ratio changes the delay distribution
    gj = load(R / f"hold_delta_groups_{r['stem']}.json")
    mean_h = None
    if gj and gj.get("mean_H"):
        mean_h = float(gj["mean_H"])
    if mean_h is None:
        mean_h = MEAN_H_SHORT          # no extra hops then
    extra_hops = n_pkts * max(mean_h - MEAN_H_SHORT, 0)
    hop_uJ = extra_hops * E_HOP / 1e6
    buf_uJ = extra_hops * 2 * E_ACC / 1e6
    save_uJ = (V_SAVE_uJ + T_SAVE_uJ) * r["absorbed"] / N_ENTRY
    net = save_uJ - hop_uJ - buf_uJ
    r["mean_h"] = mean_h
    r["n_hold_pkts_per_inference"] = n_pkts
    r["extra_hops"] = extra_hops
    r["saved_uJ"] = save_uJ
    r["extra_uJ"] = hop_uJ + buf_uJ
    r["net_energy"] = net
    print(f"{r['label']:<12}{save_uJ:>9.4f}{extra_hops:>10,.0f}{-hop_uJ:>11.4f}"
          f"{-buf_uJ:>11.4f}{-(hop_uJ+buf_uJ):>10.4f}{net:>11.4f}")

out = R / "config_summary.json"
out.write_text(json.dumps({"baseline_acc": base, "rows": rows}, indent=2, default=str),
               encoding="utf-8")
print(f"\nwritten -> {out}")
