"""Net storage under three reference selections, so the口径 matches the accuracy side.

The accuracy evaluation reports four variants (worst / sample_hold / sample_total /
sample_single).  Storage should be quotable under the same selections, otherwise the
table mixes an impossible worst-case with a real single inference.

The simulator only kept per-sample chip peaks and the cross-sample per-router max,
so a per-sample per-router breakdown is not on disk.  What can be recomputed exactly
is the per-sample chip peak (already stored) plus the cross-sample per-router max.
This script therefore reports:

  cross-sample per-router max   the current, most conservative number
  worst single-sample chip peak per-sample peak, averaged and maximised
  mean over samples             the time-average口径

and states the relationship to the accuracy variants.
"""
import json
import pathlib

R = pathlib.Path(__file__).resolve().parent.parent / "results"
FLIT_BITS = 32
DELAY_BITS = 6
N_ENTRY = 65536
CAP = 640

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

rows = []
for label, stem, n_abs in CONFIGS:
    p = R / f"hold_steps_sim_{stem}.json"
    if not p.is_file():
        print(f"missing {p.name}")
        continue
    d = json.loads(p.read_text(encoding="utf-8"))
    peak = d["per_router_peak"]
    chip = d["chip"]

    sum_peaks = sum(peak)                       # cross-sample per-router max
    chip_worst = int(chip["worst_flits"])       # worst single moment on the chip
    chip_peak_mean = float(chip["per_sample_peak_mean"])   # mean of per-sample peaks
    chip_mean = float(chip["mean_flits"])       # time average across all steps

    table_save = n_abs * DELAY_BITS / 1000
    flag = N_ENTRY / 1000

    def net(flits):
        return table_save - flits * FLIT_BITS / 1000 - flag

    rows.append(dict(
        label=label, stem=stem, absorbed=n_abs,
        table_save=table_save, flag=flag,
        sum_peaks=sum_peaks, sum_peaks_kbit=sum_peaks * FLIT_BITS / 1000,
        chip_worst=chip_worst, chip_worst_kbit=chip_worst * FLIT_BITS / 1000,
        chip_peak_mean=chip_peak_mean,
        chip_peak_mean_kbit=chip_peak_mean * FLIT_BITS / 1000,
        chip_mean=chip_mean, chip_mean_kbit=chip_mean * FLIT_BITS / 1000,
        net_sum_peaks=net(sum_peaks),
        net_chip_worst=net(chip_worst),
        net_peak_mean=net(chip_peak_mean),
        net_chip_mean=net(chip_mean),
    ))

print("=" * 122)
print("净存储的四个口径（kbit）")
print("=" * 122)
print("  A  跨样本每核峰值求和   最保守；硬件若按此定尺寸，64 个核各自的最坏值同时成立")
print("  B  全片某时刻最坏       单个时刻 64 核之和的最大值")
print("  C  每样本峰值的时间均值  各样本 chip 峰值取平均")
print("  D  全片时间均值         最乐观，跨所有时刻与样本的平均")
print()
print(f"{'配置':<12}{'表节省':>9}"
      f"{'A 每核峰值和':>14}{'B 全片最坏':>13}{'C 峰值均值':>13}{'D 时间均值':>13}")
for r in rows:
    print(f"{r['label']:<12}{r['table_save']:>9.1f}"
          f"{r['sum_peaks_kbit']:>14,.1f}{r['chip_worst_kbit']:>13,.1f}"
          f"{r['chip_peak_mean_kbit']:>13,.1f}{r['chip_mean_kbit']:>13,.1f}")

print()
print("=" * 122)
print("对应的净存储（kbit），全部减去 flag 65.5")
print("=" * 122)
print(f"{'配置':<12}{'A':>14}{'B':>13}{'C':>13}{'D':>13}")
for r in rows:
    print(f"{r['label']:<12}{r['net_sum_peaks']:>14,.1f}{r['net_chip_worst']:>13,.1f}"
          f"{r['net_peak_mean']:>13,.1f}{r['net_chip_mean']:>13,.1f}")

print()
print("=" * 122)
print("结论")
print("=" * 122)
for key, name in (("net_sum_peaks", "A"), ("net_chip_worst", "B"),
                  ("net_peak_mean", "C"), ("net_chip_mean", "D")):
    neg = sum(1 for r in rows if r[key] < 0)
    print(f"  口径 {name}: {neg}/{len(rows)} 个配置为负"
          f"   范围 [{min(r[key] for r in rows):+,.1f}, "
          f"{max(r[key] for r in rows):+,.1f}] kbit")

out = R / "net_storage_by_basis.json"
out.write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")
print(f"\nwritten -> {out}")
