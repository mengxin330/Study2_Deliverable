"""Sanity check: does eval_hold_delta actually change the model's delays?

Rebuilds the same d_new the evaluator builds, copies it into the layer, and then
reads the delays back out of the model to confirm they moved.  Also replays the
forward pass on one batch and compares logits, which is the thing that would
have to change for accuracy to move at all.
"""
import importlib
import json
import os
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
model.eval()

base = layer.recurrent_delays.detach().clone()
print(f"layer type {type(layer).__name__}")
print(f"recurrent_delays shape {tuple(base.shape)}")
print(f"base min {base.min():.3f} max {base.max():.3f} mean {base.mean():.3f}")

# ---- rebuild the delta exactly as eval_hold_delta does ----
d = json.loads((RES / "hold_delta_groups.json").read_text(encoding="utf-8"))
keys = np.asarray(d["keys"], dtype=np.int32)
vec = np.asarray(d["worst"], dtype=np.int16)
print(f"\nhold groups {len(keys):,}   worst nonzero {(vec > 0).sum():,}  max {vec.max()}")

z = np.load(RES / "placement_k3_double100pct_cap16_retrained.npz")
ab, hs, assign = z["absorbed"], z["hstar"], z["assign"]
i_idx, j_idx = np.nonzero(ab)
print(f"absorbed {i_idx.size:,}")

pair_delta = np.zeros((N, N), dtype=np.int16)
for (src, core, _dv), dv in zip(keys, vec):
    if dv and dv > pair_delta[src, core]:
        pair_delta[src, core] = dv
print(f"pair_delta nonzero {(pair_delta > 0).sum():,} / {N*N:,}   max {pair_delta.max()}")

per_conn = pair_delta[i_idx, assign[j_idx]].astype(np.float64)
print(f"per_conn nonzero {(per_conn > 0).sum():,} / {per_conn.size:,}  "
      f"mean {per_conn.mean():.3f}  max {per_conn.max():.0f}")

d_base = (K * hs[i_idx, j_idx]).astype(np.float64)
d_real = d_base + per_conn

d_new = base.clone()
d_new[i_idx, j_idx] = torch.as_tensor(d_real, dtype=base.dtype, device=base.device)
print(f"\nafter assignment: d_new differs from base in "
      f"{int((d_new != base).sum()):,} of {N*N:,} entries")

with torch.no_grad():
    layer.recurrent_delays.copy_(d_new)
back = layer.recurrent_delays.detach()
print(f"model after copy_: differs from base in {int((back != base).sum()):,} entries")
print(f"model mean {back.mean():.3f}   (base {base.mean():.3f})")
diff = (back - base)[i_idx, j_idx]
print(f"on absorbed edges: diff mean {float(diff.mean()):.3f}  "
      f"nonzero {int((diff != 0).sum()):,}  max {float(diff.max()):.0f}")

# ---- forward pass comparison on one batch ----
batch = next(iter(test_loader))
if isinstance(batch, (list, tuple)):
    xb = batch[0]
else:
    xb = batch
print(f"\nbatch type {type(batch).__name__}  xb shape {tuple(xb.shape)}")
xb = xb.to(device)

with torch.no_grad():
    layer.recurrent_delays.copy_(d_new)
    out_new = model(xb)
with torch.no_grad():
    layer.recurrent_delays.copy_(base)
    out_base = model(xb)

d_logits = (out_base - out_new).abs()
print(f"output shape {tuple(out_base.shape)}")
print(f"logits: max |base - shifted| = {float(d_logits.max()):.6f}   "
      f"mean {float(d_logits.mean()):.6f}")

# SHD output is (time, batch, classes) or (batch, classes).  Compare argmax on
# the class axis, summed over time if present.
if out_base.dim() == 3:
    cls = 2
else:
    cls = 1
ab_ = out_base.argmax(cls)
an_ = out_new.argmax(cls)
print(f"argmax flips (axis {cls}): {int((ab_ != an_).sum())} / {ab_.numel()}")
print(f"logits mean abs diff per element: {float(d_logits.mean()):.4f}")
# how many samples change their final decision if outputs are time-major
if out_base.dim() == 3:
    sb = out_base.sum(0).argmax(1)
    sn = out_new.sum(0).argmax(1)
    print(f"flips after summing over time: {int((sb != sn).sum())} / {sb.numel()}")
