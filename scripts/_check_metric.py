"""Is calc_metric_SHD measuring what we think it measures?

Compares three countings on the same batch:
  * calc_metric_SHD as DelRec calls it
  * argmax over the class axis after averaging over time
  * argmax over the class axis after summing over time
If they disagree, every accuracy number in the study is suspect.
"""
import importlib
import pathlib
import sys

import numpy as np
import torch
import torch.utils.data as _tud

HERE = pathlib.Path(__file__).resolve().parent
REPO = pathlib.Path(r"D:\DelRec")
RUN = pathlib.Path(r"C:\Users\yangz\Desktop\deepseek工位\Study2_Deliverable\结果\per_syn_T100_good")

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
from delrec.utils import calc_metric_SHD, reset_states, seed_everything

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
model.eval()

n_epochs = 10
tr = RUN / "train_res.csv"
if tr.is_file():
    n_epochs = max(1, len([c for c in tr.read_text(encoding="utf-8").splitlines()[0]
                           .split(",")[1:] if c.strip()]))
for e in range(n_epochs):
    for m in model.modules():
        if type(m).__name__ in ("axonal_recdel", "synaptic_recdel"):
            m.update_sigma(e)

n_correct_metric = 0
n_correct_time_avg = 0
n_correct_time_sum = 0
n_total = 0

for bi, (inputs, targets, _) in enumerate(test_loader):
    if bi >= 5:
        break
    tin = inputs.permute(1, 0, 2).float().to(device)
    reset_states(model=model)
    with torch.no_grad():
        out = model(tin)

    if bi == 0:
        print(f"output shape      {tuple(out.shape)}")
        print(f"input permuted    {tuple(tin.shape)}")
        print(f"targets shape     {tuple(targets.shape)}")

    # DelRec's own metric, called exactly as trainer.test does
    y_onehot = torch.nn.functional.one_hot(targets, config.output_size).float().to(device)
    m = calc_metric_SHD(out, y_onehot)

    # what it actually computes, spelled out
    avg = torch.mean(out, 0)                 # collapses dim 0
    pred_avg = torch.max(avg, 1)[1]          # then argmax over dim 1
    true = torch.max(y_onehot, 1)[1]

    # the intended counting: average over the TIME axis
    if out.dim() == 3:
        # find which axis is time by size
        axes = [i for i, s in enumerate(out.shape) if s == tin.shape[0]]
        taxis = axes[0] if axes else 1
        o = out.movedim(taxis, 0)            # (T, B, C)
        pred_timeavg = o.mean(0).argmax(1)
        pred_timesum = o.sum(0).argmax(1)
    else:
        pred_timeavg = out.argmax(1)
        pred_timesum = pred_timeavg

    n_correct_metric += int(round(m * targets.shape[0]))
    n_correct_time_avg += int((pred_timeavg == true).sum())
    n_correct_time_sum += int((pred_timesum == true).sum())
    n_total += targets.shape[0]

print(f"\nover {n_total} samples:")
print(f"  calc_metric_SHD as called       {100*n_correct_metric/n_total:7.3f} %")
print(f"  argmax after mean over time     {100*n_correct_time_avg/n_total:7.3f} %")
print(f"  argmax after sum over time      {100*n_correct_time_sum/n_total:7.3f} %")
print(f"\n  pred_avg shape {tuple(pred_avg.shape)}   true shape {tuple(true.shape)}")
