"""New summary figure for the December 2025 revision.

Four panels over the five configurations that matter:
  (a) timing: hold and immediate packets on time
  (b) net storage under basis B
  (c) net energy
  (d) accuracy, one bar per reporting variant

The older figures from the 79-placement sweep are kept as they are; this one
reports the corrected account and is what §9.6 points at.
"""
import json
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

R = pathlib.Path(__file__).resolve().parent.parent / "results"
FIGS = pathlib.Path(__file__).resolve().parent.parent / "figs"
FIGS.mkdir(exist_ok=True)

CONFIGS = [
    ("single 20 %", "k3_mix20pct_cap16", 4647),
    ("single 50 %", "k3_mix50pct_cap16", 5548),
    ("single 60 %", "k3_mix60pct_cap16", 5798),
    ("single 70 %", "k3_mix70pct_cap16", 6095),
    ("single 80 %", "k3_mix80pct_cap16", 6377),
    ("single 90 %", "k3_mix90pct_cap16", 6687),
    ("single 100 %", "k3_mix100pct_cap16", 6937),
    ("double 50 %", "k3_double50pct_cap16", 8177),
    ("double 100 %", "k3_double100pct_cap16", 9414),
]

FLIT_BITS = 32
DELAY_BITS = 6
N_ENTRY = 65536
FLAG_KBIT = N_ENTRY / 1000.0
E_HOP = 3.5          # pJ
WINDOW_SAVE_uJ = 12.0223
BASE_uJ = 32.3612
VARIANT_KEYS = ("worst", "sample_hold", "sample_total", "sample_single")
VARIANT_LABELS = ("worst", "sample_hold", "sample_total", "sample_single")


def load(p):
    return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else None


rows = []
for label, stem, n_abs in CONFIGS:
    sim = load(R / f"hold_steps_sim_{stem}.json")
    acc = load(R / f"hold_accuracy_{stem}.json")
    grp = load(R / f"hold_delta_groups_{stem}.json")
    if not sim:
        print(f"skip {label}: no simulation")
        continue
    d = dict(label=label, stem=stem, absorbed=n_abs)

    d["hold_on_time"] = 100 * sim["delta_hold"]["zero_fraction"]
    d["hold_p99"] = sim["delta_hold"]["percentiles"]["p99"]
    d["imm_on_time"] = 100 * sim["delta_immediate"]["zero_fraction"]

    hold_kbit = sim["chip"]["worst_flits"] * sim["flit_bits"] / 1000
    d["hold_kbit"] = hold_kbit
    d["net_storage"] = 0 - hold_kbit - FLAG_KBIT

    n_pkts = sim["delta_hold"]["n"] / max(sim.get("samples", 1), 1)
    mean_h = grp["mean_H"] if grp else 0.0
    extra = n_pkts * max(mean_h - 5.405, 0)
    d["extra_hops"] = extra
    d["saved_uJ"] = WINDOW_SAVE_uJ * n_abs / N_ENTRY
    d["extra_uJ"] = extra * E_HOP / 1e6
    d["net_energy"] = d["saved_uJ"] - d["extra_uJ"]

    d["acc"] = {}
    if acc:
        for v in acc["variants"]:
            if v["label"] in VARIANT_KEYS:
                d["acc"][v["label"]] = v["delta_vs_baseline_pt"]
    rows.append(d)

# for the energy row, use the real total-hop account when available
hop_json = R / "total_hop_account.json"
if hop_json.is_file():
    hj = json.loads(hop_json.read_text(encoding="utf-8"))
    for d in rows:
        k = d["stem"]
        if k in hj:
            d["extra_hops"] = hj[k]["extra_hops_per_inference"]
            d["extra_uJ"] = d["extra_hops"] * E_HOP / 1e6
            d["net_energy"] = d["saved_uJ"] - d["extra_uJ"]
        else:
            print(f"  no hop account for {k}")

labels = [d["label"] for d in rows]
x = np.arange(len(rows))

fig, axes = plt.subplots(2, 2, figsize=(13, 9))
fig.suptitle("Study 2, corrected account (December 2025 revision)", fontsize=13)

# (a) timing
ax = axes[0, 0]
w = 0.38
ax.bar(x - w / 2, [d["hold_on_time"] for d in rows], w, label="hold packets",
       color="#2E5E8E")
ax.bar(x + w / 2, [d["imm_on_time"] for d in rows], w, label="immediate packets",
       color="#C08438")
ax.set_xticks(x, labels, rotation=20, ha="right")
ax.set_ylabel("on-time (%)")
ax.set_ylim(90, 100.6)
ax.set_title("(a) packets arriving on their designed step")
ax.legend(fontsize=8)
ax.grid(axis="y", alpha=0.3)
for i, d in enumerate(rows):
    ax.text(i - w / 2, d["hold_on_time"] + 0.08, f"{d['hold_on_time']:.1f}",
            ha="center", fontsize=7)
    ax.text(i + w / 2, d["imm_on_time"] + 0.08, f"{d['imm_on_time']:.1f}",
            ha="center", fontsize=7)

# (b) net storage
ax = axes[0, 1]
ax.bar(x, [d["net_storage"] for d in rows], color="#8E3B3B")
ax.set_xticks(x, labels, rotation=20, ha="right")
ax.set_ylabel("kbit")
ax.set_title("(b) net storage  =  0  -  hold (basis B)  -  flag")
ax.axhline(0, color="black", lw=0.8)
ax.grid(axis="y", alpha=0.3)
for i, d in enumerate(rows):
    ax.text(i, d["net_storage"] / 2, f"{d['net_storage']:.0f}", ha="center",
            va="center", fontsize=9, color="white", weight="bold")

# (c) net energy
ax = axes[1, 0]
colors = ["#3B7A57" if d["net_energy"] >= 0 else "#8E3B3B" for d in rows]
ax.bar(x, [d["net_energy"] for d in rows], color=colors)
ax.set_xticks(x, labels, rotation=20, ha="right")
ax.set_ylabel("µJ per inference")
ax.set_title("(c) net energy  =  window read saved  -  extra hops × 3.5 pJ")
ax.axhline(0, color="black", lw=0.8)
ax.grid(axis="y", alpha=0.3)
for i, d in enumerate(rows):
    off = 0.018 if d["net_energy"] >= 0 else -0.032
    ax.text(i, d["net_energy"] + off, f"{d['net_energy']:+.3f}", ha="center", fontsize=8)

# (d) accuracy
ax = axes[1, 1]
bw = 0.2
for k, (vk, vl) in enumerate(zip(VARIANT_KEYS, VARIANT_LABELS)):
    vals = [d["acc"].get(vk, np.nan) for d in rows]
    ax.bar(x + (k - 1.5) * bw, vals, bw, label=vl)
ax.set_xticks(x, labels, rotation=20, ha="right")
ax.set_ylabel("accuracy change (points)")
ax.set_title("(d) accuracy change vs 90.4240 % baseline")
ax.axhline(0, color="black", lw=0.8)
ax.axhline(1.0, color="red", lw=0.8, ls="--", label="1.0 pt threshold")
ax.axhline(-1.0, color="red", lw=0.8, ls="--")
ax.legend(fontsize=7, ncol=2)
ax.grid(axis="y", alpha=0.3)

ax = axes[1, 0]
ax.margins(y=0.18)

fig.tight_layout()
dst = FIGS / "study2_v2_summary.png"
fig.savefig(dst, dpi=150)
print(f"written -> {dst}")

print()
print(f"{'config':<14}{'hold on':>9}{'imm on':>8}{'p99':>5}{'net stor':>10}"
      f"{'net E':>9}{'worst':>8}{'total':>8}")
for d in rows:
    print(f"{d['label']:<14}{d['hold_on_time']:>9.2f}{d['imm_on_time']:>8.2f}"
          f"{d['hold_p99']:>5.0f}{d['net_storage']:>10.1f}{d['net_energy']:>+9.3f}"
          f"{d['acc'].get('worst', float('nan')):>+8.3f}"
          f"{d['acc'].get('sample_total', float('nan')):>+8.3f}")
