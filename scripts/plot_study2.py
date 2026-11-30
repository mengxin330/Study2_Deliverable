"""Study 2 figures: absorption and accuracy against the mix fraction.

Four panels, saved as PNG under Study2_Deliverable/figs/.

  fig1  six (k, cap) groups, single-layer mix 0..10 %, absorption
  fig2  six (k, cap) groups, single-layer mix 0..10 %, accuracy
  fig3  k=3/cap=16, single-layer 0..100 % then double-layer 10..100 %, absorption
  fig4  k=3/cap=16, same axis, accuracy

For fig3/fig4 the horizontal axis is a categorical index, not a continuous
fraction: positions 0..10 are single-layer mix at 0/10/.../100 %, positions
11..20 are double-layer mix at 10/.../100 %.  A dashed separator marks the
change of strategy.

Usage (from Study2_Deliverable/scripts):
    python plot_study2.py
"""
from __future__ import annotations

import json
import pathlib
import re

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = pathlib.Path(__file__).resolve().parent
RES = HERE.parent / "results"
FIGS = HERE.parent / "figs"

CAPS = (4, 16, 64)
KS = (2, 3)


def load_records():
    """Everything eval_all_mixes.py has accumulated, keyed by file stem."""
    d = json.loads((RES / "mix_accuracy.json").read_text(encoding="utf-8"))
    return d["baseline_acc"], d["placements"]


def parse(stem):
    """-> (kind, frac, k, cap) or None."""
    if not stem.endswith("_retrained"):
        return None
    core = stem[len("placement_"):-len("_retrained")]
    m = re.match(r"k(\d+)_cap(\d+)$", core)
    if m:
        return ("pure", 0, int(m.group(1)), int(m.group(2)))
    m = re.match(r"k(\d+)_mix(\d+)pct_cap(\d+)$", core)
    if m:
        return ("mix", int(m.group(2)), int(m.group(1)), int(m.group(3)))
    m = re.match(r"k(\d+)_absorb_mix(\d+)pct_cap(\d+)$", core)
    if m:
        return ("mix", int(m.group(2)), int(m.group(1)), int(m.group(3)))
    m = re.match(r"k(\d+)_double(\d+)pct_cap(\d+)$", core)
    if m:
        return ("double", int(m.group(2)), int(m.group(1)), int(m.group(3)))
    return None


def style():
    plt.rcParams.update({
        "figure.dpi": 140, "savefig.dpi": 300,
        "font.size": 10, "axes.grid": True, "grid.alpha": 0.3,
        "axes.spines.top": False, "axes.spines.right": False,
    })


def fig_six_groups(base, P):
    """fig1 / fig2: absorption and accuracy for the six (k, cap) groups."""
    series = {}
    for stem, rec in P.items():
        p = parse(stem)
        if p is None:
            continue
        kind, frac, k, cap = p
        if kind not in ("pure", "mix") or frac > 10:
            continue
        series.setdefault((k, cap), {})[frac] = rec

    style()
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2))
    cmap = plt.get_cmap("viridis")
    colors = {(2, 4): cmap(0.15), (2, 16): cmap(0.35), (2, 64): cmap(0.55),
              (3, 4): cmap(0.70), (3, 16): cmap(0.85), (3, 64): cmap(0.98)}

    for (k, cap), pts in sorted(series.items()):
        fr = sorted(pts)
        if len(fr) < 2:
            continue
        y1 = [pts[f]["absorbed"] for f in fr]
        y2 = [pts[f]["acc"] for f in fr]
        lab = f"k={k}, cap={cap}"
        axes[0].plot(fr, y1, "o-", color=colors[(k, cap)], lw=1.8, ms=5, label=lab)
        axes[1].plot(fr, y2, "o-", color=colors[(k, cap)], lw=1.8, ms=5, label=lab)

    axes[0].set(xlabel="mix fraction of the r=k-1 class  (%)",
                ylabel="absorbed connections",
                title="Delay-table entries absorbed")
    axes[1].axhline(base, color="0.4", ls="--", lw=1.2, label="baseline")
    axes[1].axhline(base - 1.0, color="tab:red", ls=":", lw=1.2,
                    label="−1 pt threshold")
    axes[1].set(xlabel="mix fraction of the r=k-1 class  (%)",
                ylabel="test accuracy  (%)",
                title="Accuracy under the mix")
    axes[0].legend(fontsize=8, frameon=False, ncols=2)
    axes[1].legend(fontsize=8, frameon=False, loc="lower right")

    fig.tight_layout()
    for name in ("study2_mix_sixgroups_absorb.png", "study2_mix_sixgroups_accuracy.png"):
        pass
    fig.savefig(FIGS / "study2_abs_accuracy_vs_mix_sixgroups.png", bbox_inches="tight")
    plt.close(fig)


def fig_k3cap16(base, P):
    """fig3 / fig4: single layer 0..100 then double layer 10..100."""
    single, double = {}, {}
    for stem, rec in P.items():
        p = parse(stem)
        if p is None:
            continue
        kind, frac, k, cap = p
        if k != 3 or cap != 16 or frac is None:
            continue
        # the figure uses a 10 % grid; 1..9 % live only in the results table
        if frac not in (0, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100):
            continue
        if kind in ("pure", "mix"):
            single[frac] = rec
        elif kind == "double":
            double[frac] = rec

    xs_s = sorted(single)
    xs_d = sorted(double)
    labels = [f"{f}%" for f in xs_s] + [f"D{f}%" for f in xs_d]
    pos_s = list(range(len(xs_s)))
    pos_d = list(range(len(xs_s), len(xs_s) + len(xs_d)))

    style()
    fig, axes = plt.subplots(2, 1, figsize=(12.5, 7.4), sharex=True)

    ay = [single[f]["absorbed"] for f in xs_s] + [double[f]["absorbed"] for f in xs_d]
    total = 65536
    axes[0].plot(pos_s, [single[f]["absorbed"] for f in xs_s], "o-",
                 color="tab:blue", lw=2, ms=6, label="single-layer mix (r=k−1 only)")
    axes[0].plot(pos_d, [double[f]["absorbed"] for f in xs_d], "s-",
                 color="tab:orange", lw=2, ms=6,
                 label="two-layer (all r=2 + part of r=1)")
    axes[0].axvline(len(xs_s) - 0.5, color="0.5", ls="--", lw=1.2)
    axes[0].set(ylabel="absorbed connections",
                title="k=3, cap=16, 8×8 mesh: delay-table entries absorbed")
    ax2 = axes[0].twinx()
    ax2.set_ylim(100 * np.array(axes[0].get_ylim()) / total)
    ax2.set_ylabel("% of the 65,536-entry table", color="0.4")
    ax2.tick_params(axis="y", colors="0.4")
    for sp in ax2.spines.values():
        sp.set_visible(False)
    axes[0].legend(fontsize=9, frameon=False, loc="lower right")

    dy = [single[f]["acc"] - base for f in xs_s] + \
         [double[f]["acc"] - base for f in xs_d]
    axes[1].plot(pos_s, [single[f]["acc"] - base for f in xs_s], "o-",
                 color="tab:blue", lw=2, ms=6, label="single-layer")
    axes[1].plot(pos_d, [double[f]["acc"] - base for f in xs_d], "s-",
                 color="tab:orange", lw=2, ms=6, label="two-layer")
    axes[1].axvline(len(xs_s) - 0.5, color="0.5", ls="--", lw=1.2)
    axes[1].axhline(0, color="0.4", lw=1)
    axes[1].axhline(-1, color="tab:red", ls=":", lw=1.2, label="−1 pt threshold")
    axes[1].set(ylabel="accuracy change  (percentage points)",
                xlabel="mix configuration  (D = two-layer)",
                title=f"Accuracy change against the unshifted baseline ({base:.4f}%)")
    axes[1].set_xticks(pos_s + pos_d)
    axes[1].set_xticklabels(labels, rotation=55, ha="right", fontsize=8)
    axes[1].legend(fontsize=9, frameon=False, loc="upper left")

    fig.tight_layout()
    fig.savefig(FIGS / "study2_abs_accuracy_k3cap16.png", bbox_inches="tight")
    plt.close(fig)


def main():
    FIGS.mkdir(parents=True, exist_ok=True)
    base, P = load_records()
    print(f"baseline {base:.4f}%   records {len(P)}")
    fig_six_groups(base, P)
    fig_k3cap16(base, P)
    for f in sorted(FIGS.glob("study2_*.png")):
        print(f"  {f.name}  {f.stat().st_size:,} B")


if __name__ == "__main__":
    main()
