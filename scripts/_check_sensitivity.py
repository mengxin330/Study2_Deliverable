"""How sensitive is the accuracy to a uniform delay shift?

The congested simulation says 83.6 % of absorbed connections slip by 11.7 steps
on average, yet accuracy moves by 0.4 pt.  Before believing that, check the
simplest possible version: add the same integer to every absorbed connection and
see where accuracy actually breaks.

If even +12 steps costs nothing, the network really is insensitive and the
congestion result is believable.  If +2 already breaks it, something in the
congestion evaluation is wrong.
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
from delrec.delay_layers import axonal_recdel, synaptic_recdel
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

z = np.load(RES / "placement_k3_double100pct_cap16_retrained.npz")
ab, hs, assign = z["absorbed"], z["hstar"], z["assign"]
i_idx, j_idx = np.nonzero(ab)
d_abs = (K * hs[i_idx, j_idx]).astype(np.float64)
print(f"absorbed {i_idx.size:,}   base delays on them: "
      f"min {d_abs.min():.0f} max {d_abs.max():.0f} mean {d_abs.mean():.2f}")

acc, loss = trainer.test(test_loader, model, 0, device, config)
print(f"\nbaseline                     {float(acc):8.4f} %")

results = [("baseline", 0, float(acc))]
for shift in (1, 2, 3, 5, 8, 12, 20, 30):
    d_new = base.clone()
    d_new[i_idx, j_idx] = torch.as_tensor(d_abs + shift, dtype=base.dtype)
    with torch.no_grad():
        layer.recurrent_delays.copy_(d_new)
    a, l = trainer.test(test_loader, model, 0, device, config)
    with torch.no_grad():
        layer.recurrent_delays.copy_(base)
    results.append((f"+{shift}", shift, float(a)))
    print(f"absorbed delay +{shift:<3}            {float(a):8.4f} %   "
          f"({float(a) - results[0][2]:+.4f} pt)")

print()
print("summary")
for name, s, a in results:
    print(f"  {name:<12} {a:8.4f} %   {a - results[0][2]:+.4f} pt")
