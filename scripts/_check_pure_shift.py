"""Pure placement shift, no congestion delta -- for any number of stems.

For each placement, set the absorbed edges to their d_target (= k*hstar) and
leave everything else at the checkpoint value, then measure.  This isolates how
much the placement itself costs, so the congestion delta's contribution can be
obtained by subtraction.

Usage (from D:\\DelRec):
    python -u _check_pure_shift.py [stem ...]
"""
import importlib
import pathlib
import sys

import numpy as np
import torch
import torch.utils.data as _tud

HERE = pathlib.Path(__file__).resolve().parent
RES = HERE.parent / "results"
REPO = pathlib.Path(r"D:\DelRec")
RUN = pathlib.Path(r"C:\Users\yangz\Desktop\deepseek工位\Study2_Deliverable\结果\per_syn_T100_good")
K = 3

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

base_acc, _ = trainer.test(test_loader, model, 0, device, config)
base_acc = float(base_acc)
print(f"BASELINE  {base_acc:.4f} %\n")

stems = sys.argv[1:] or [
    "placement_k3_mix50pct_cap16_retrained",
    "placement_k3_mix100pct_cap16_retrained",
    "placement_k3_double50pct_cap16_retrained",
    "placement_k3_double100pct_cap16_retrained",
]

import json

rows = []
for stem in stems:
    p = RES / f"{stem}.npz"
    if not p.is_file():
        print(f"skip {stem}")
        continue
    z = np.load(p)
    if "d_target" not in z.files:
        print(f"skip {stem}: no d_target")
        continue
    ab = z["absorbed"]
    dt = z["d_target"].astype(np.float64)
    hs = z["hstar"]
    i_idx, j_idx = np.nonzero(ab)

    ok = bool(np.array_equal(dt[i_idx, j_idx], (K * hs)[i_idx, j_idx]))
    orig = base[i_idx, j_idx].cpu().numpy().astype(np.float64)
    shift = dt[i_idx, j_idx] - orig
    vals, cnts = np.unique(np.round(shift), return_counts=True)

    d_new = base.clone()
    d_new[i_idx, j_idx] = torch.as_tensor(dt[i_idx, j_idx], dtype=base.dtype)
    with torch.no_grad():
        layer.recurrent_delays.copy_(d_new)
    try:
        acc, _ = trainer.test(test_loader, model, 0, device, config)
    finally:
        with torch.no_grad():
            layer.recurrent_delays.copy_(base)
    acc = float(acc)

    print(f"{stem}")
    print(f"  absorbed {i_idx.size:,}   d_target==k*hstar {ok}")
    print(f"  shift on absorbed edges: mean {shift.mean():+.3f}  "
          f"range [{shift.min():+.1f}, {shift.max():+.1f}]")
    print(f"  shift values: " + "  ".join(f"{v:+.0f}:{c:,}" for v, c in zip(vals, cnts)))
    print(f"  PURE shift -> {acc:.4f} %   {acc - base_acc:+.4f} pt\n")
    rows.append((stem, acc, acc - base_acc))

out = {
    "baseline_acc": base_acc,
    "note": "absorbed edges set to d_target = k*hstar, everything else untouched",
    "results": [{"stem": s, "acc": a, "delta_pt": d} for s, a, d in rows],
}
dst = RES / "pure_placement_shift.json"
dst.write_text(json.dumps(out, indent=2), encoding="utf-8")
print("summary")
for s, a, d in rows:
    print(f"  {s:<44} {a:8.4f} %   {d:+.4f} pt")
print(f"\nwritten -> {dst}")
