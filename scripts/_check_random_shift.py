"""Problem 7: random shift control.

Mehdi's request:
    Shift the same number of entries by +1 or +2 steps at random. Compare the
    accuracy change with your placement result. This test shows if the result
    comes from the placement or from the tolerance of the network.

Design
------
The placement absorbs 9,414 connections and shifts each by the amount its delay
needed to reach a multiple of k (mostly +1 or +2 steps).  If the network simply
tolerates small shifts, then shifting ANY 9,414 connections by the same amounts
would recover the same accuracy gain, and the placement contributes nothing.

So: draw random sets of 9,414 connections, apply the same multiset of shift values
that the real placement used, and measure.  Several random draws give the spread.

Run from D:\\DelRec:
    python -u _check_random_shift.py [n_draws]
"""
import importlib
import json
import pathlib
import sys

import numpy as np
import torch
import torch.utils.data as _tud

HERE = pathlib.Path(__file__).resolve().parent
RES = HERE.parent / "results"
REPO = pathlib.Path(r"D:\DelRec")
RUN = pathlib.Path(r"C:\Users\yangz\Desktop\deepseek工位\Study2_Deliverable\结果\per_syn_T100_good")
K, N = 3, 256

_Orig = _tud.DataLoader


class _DL(_Orig):
    def __init__(self, *a, **kw):
        kw["num_workers"] = 0
        kw.pop("persistent_workers", None)
        kw.pop("prefetch_factor", None)
        super().__init__(*a, **kw)


_tud.DataLoader = _DL
torch.utils.data.DataLoader = _DL

sys.path[:0] = [str(REPO), str(REPO / "src")]

from delrec.datasets import load_dataset
from delrec.delay_layers import axonal_recdel
from delrec.utils import seed_everything

cfg_mod = importlib.import_module("configs.perf_SHD")
trainer = importlib.import_module("delrec.training.shd")
zoo = importlib.import_module("delrec.networks_shd")

config = cfg_mod.Config()
config.seed = 1111
config.results_dir = str(RUN)
config.num_workers = 0
seed_everything(seed=config.seed, is_cuda=True)

device = torch.device("cpu")
_, _, test_loader = load_dataset(config)
model = zoo.SNN_synaptic_recurrent_delays(config).to(device)
ckpt = torch.load(RUN / "best.pth", map_location=device, weights_only=False)
model.load_state_dict(ckpt["model"], strict=False)

n_epochs = 10
tr = RUN / "train_res.csv"
if tr.is_file():
    n_epochs = max(1, len([c for c in tr.read_text(encoding="utf-8").splitlines()[0]
                           .split(",")[1:] if c.strip()]))
for e in range(n_epochs):
    for m in model.modules():
        if isinstance(m, axonal_recdel):
            m.update_sigma(e)

layer = None
for m in model.modules():
    if isinstance(m, axonal_recdel):
        layer = m
base = layer.recurrent_delays.detach().clone()
model.eval()

n_draws = int(sys.argv[1]) if len(sys.argv) > 1 else 5
STEM = "placement_k3_double100pct_cap16_retrained"

z = np.load(RES / f"{STEM}.npz")
ab, hs, dt = z["absorbed"], z["hstar"], z["d_target"]
i_idx, j_idx = np.nonzero(ab)
n_abs = i_idx.size

# the exact shift values the real placement used (rounded to integers)
orig = base[i_idx, j_idx].cpu().numpy().astype(np.float64)
real_shift = np.rint(dt[i_idx, j_idx] - orig).astype(np.int32)
vals, cnts = np.unique(real_shift, return_counts=True)
print(f"placement absorbs {n_abs:,} edges")
print(f"shift multiset: " + "  ".join(f"{v:+d}:{c:,}" for v, c in zip(vals, cnts)))
print()

# free (non-absorbed) positions are the only legal targets for a random control
free = np.argwhere(~ab)
print(f"free edges available: {free.shape[0]:,}   drawing {n_abs:,} of them")
print()


def measure(d_new, tag):
    with torch.no_grad():
        layer.recurrent_delays.copy_(d_new)
    try:
        acc, _ = trainer.test(test_loader, model, 0, device, config)
    finally:
        with torch.no_grad():
            layer.recurrent_delays.copy_(base)
    print(f"  {tag:<38} {float(acc):.4f} %")
    return float(acc)


acc_base = measure(base, "baseline (no change)")

# ---- the real placement, for reference ----
d_real = base.clone()
d_real[i_idx, j_idx] = torch.as_tensor(dt[i_idx, j_idx], dtype=base.dtype)
acc_place = measure(d_real, "real placement (absorbed edges -> d_target)")

# ---- random controls ----
rng = np.random.default_rng(20251217)
draws = []
for k in range(n_draws):
    pick = rng.choice(free.shape[0], size=n_abs, replace=False)
    ri, rj = free[pick, 0], free[pick, 1]
    sh = rng.permutation(real_shift)              # same multiset, random assignment
    d_new = base.clone()
    cur = base[ri, rj].cpu().numpy().astype(np.float64)
    d_new[ri, rj] = torch.as_tensor(cur + sh, dtype=base.dtype)
    acc = measure(d_new, f"random shift #{k + 1} ({n_abs:,} random edges)")
    draws.append(acc)

print()
print("=== summary ===")
print(f"  baseline                        {acc_base:8.4f}")
print(f"  real placement                  {acc_place:8.4f}   {acc_place-acc_base:+.4f} pt")
a = np.array(draws)
print(f"  random shifts (mean of {n_draws})        {a.mean():8.4f}   "
      f"{a.mean()-acc_base:+.4f} pt")
print(f"  random shifts (min / max)       {a.min():8.4f} / {a.max():8.4f}")
print(f"  random shifts (std)             {a.std():.4f}")
print()
print(f"  placement advantage over random {acc_place - a.mean():+.4f} pt")

out = {
    "placement": STEM,
    "n_absorbed": int(n_abs),
    "shift_multiset": {int(v): int(c) for v, c in zip(vals, cnts)},
    "baseline_acc": acc_base,
    "real_placement_acc": acc_place,
    "real_placement_delta_pt": acc_place - acc_base,
    "random_accs": draws,
    "random_mean_acc": float(a.mean()),
    "random_mean_delta_pt": float(a.mean() - acc_base),
    "random_std": float(a.std()),
    "placement_advantage_pt": float(acc_place - a.mean()),
    "n_draws": n_draws,
}
dst = RES / "problem7_random_shift.json"
dst.write_text(json.dumps(out, indent=2), encoding="utf-8")
print(f"\nwritten -> {dst}")
