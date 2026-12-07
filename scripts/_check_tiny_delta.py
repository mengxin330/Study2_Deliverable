"""Is the accuracy gain real, or does eval_hold_delta.py change something else?

Three measurements on the same checkpoint:
  baseline            no change at all
  null-assignment     d_new[nonabsorbed] = base[nonabsorbed]  (should be a no-op)
  tiny-delta          only the few edges that the mix20 % placement actually
                      shifted, with their real congestion delta

If null-assignment deviates from baseline, the evaluator is mutating delays it
should not touch.  If tiny-delta reproduces the reported +0.63 pt, then a handful
of edges really do move accuracy that much and it is worth looking at which ones.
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


def measure(d_new, tag):
    with torch.no_grad():
        layer.recurrent_delays.copy_(d_new)
    try:
        acc, _ = trainer.test(test_loader, model, 0, device, config)
    finally:
        with torch.no_grad():
            layer.recurrent_delays.copy_(base)
    n_changed = int((d_new != base).sum())
    print(f"  {tag:<34} {float(acc):.4f} %   changed {n_changed:>6,} entries")
    return float(acc)


print("=== step 1: baseline and the null assignment ===")
a_base = measure(base, "baseline (no change)")

z = np.load(RES / "placement_k3_mix20pct_cap16_retrained.npz")
ab = z["absorbed"]
ni_idx, nj_idx = np.nonzero(~ab)
print(f"  (non-absorbed edges: {ni_idx.size:,})")

d_null = base.clone()
d_null[ni_idx, nj_idx] = base[ni_idx, nj_idx]
a_null = measure(d_null, "null assignment on non-absorbed")

# ---- step 2: reproduce the mix20 % delta exactly ----
gj = RES / "hold_delta_groups_k3_mix20pct_cap16.json"
d = json.loads(gj.read_text(encoding="utf-8"))
keys = np.asarray(d["keys"], dtype=np.int32)
hvec = np.asarray(d["worst"], dtype=np.int16)
print(f"\n=== step 2: mix20 worst variant, {int((hvec>0).sum())} nonzero groups ===")

pair_delta = np.zeros((N, N), dtype=np.int16)
for (src, core, _dv), delta in zip(keys, hvec):
    if delta and delta > pair_delta[src, core]:
        pair_delta[src, core] = delta

hs = z["hstar"]
i_idx, j_idx = np.nonzero(ab)
d_base_abs = (K * hs[i_idx, j_idx]).astype(np.float64)
per_conn_abs = pair_delta[i_idx, np.asarray(z["assign"])[j_idx]].astype(np.float64)

print(f"  pairs with nonzero delta  : {int((pair_delta>0).sum())}")
print(f"  absorbed edges shifted    : {int((per_conn_abs!=0).sum()):,} / {i_idx.size:,}")
if (per_conn_abs != 0).any():
    print(f"  delta on them             : {np.unique(per_conn_abs[per_conn_abs!=0])}")

d_new = base.clone()
d_new[i_idx, j_idx] = torch.as_tensor(d_base_abs + per_conn_abs, dtype=base.dtype)
a_full = measure(d_new, "absorption shift + delta")

# what did the absorption shift alone change?
d_shift = base.clone()
d_shift[i_idx, j_idx] = torch.as_tensor(d_base_abs, dtype=base.dtype)
a_shift = measure(d_shift, "absorption shift only (no delta)")

print()
print("=== summary ===")
print(f"  baseline            {a_base:8.4f}")
print(f"  null assignment     {a_null:8.4f}   ({a_null-a_base:+.4f})")
print(f"  shift only          {a_shift:8.4f}   ({a_shift-a_base:+.4f})")
print(f"  shift + delta       {a_full:8.4f}   ({a_full-a_base:+.4f})")
print(f"  delta contribution  {a_full-a_shift:+.4f} pt")
