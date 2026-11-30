"""Measure test accuracy under every mix placement, plus each pure-r0 one for reference.

The model and the data load once; each placement only swaps the delay matrix, so
N placements cost one load and N forwards instead of N full runs.

What "realising" a placement means, and why only some entries change:

    absorbed & picked    the path carries d+1 instead of d (one step late), so the
                         stored delay becomes k*H* = d+1.  This is the mix's cost.
    absorbed & ~picked   the path carries exactly d, so k*H* == d already and the
                         stored delay does not move.  Deleting the table entry is
                         the whole saving; nothing to write back.
    not absorbed         the path cannot carry it; the delay stays as trained.

Output: results/mix_accuracy.json
"""
from __future__ import annotations

import importlib
import json
import pathlib
import sys

REPO = pathlib.Path(r"D:\DelRec")
RUN = pathlib.Path(r"C:\Users\yangz\Desktop\deepseek工位\Study2_Deliverable\结果\per_syn_T100_good")
RES = pathlib.Path(r"C:\Users\yangz\Desktop\deepseek工位\Study2_Deliverable\results")

# (file stem, k) -- k comes from the file name but is stated here so a typo fails loudly
PLACEMENTS = [
    # the six single-layer 1 % placements
    ("placement_k2_mix1pct_cap4_retrained",         2, "mix"),
    ("placement_k2_mix1pct_cap16_retrained",        2, "mix"),
    ("placement_k2_mix1pct_cap64_retrained",        2, "mix"),
    ("placement_k3_mix1pct_cap4_retrained",         3, "mix"),
    ("placement_k3_absorb_mix1pct_cap16_retrained", 3, "mix"),
    ("placement_k3_mix1pct_cap64_retrained",        3, "mix"),
]


def main() -> int:
    sys.path[:0] = [str(REPO), str(REPO / "src")]

    import numpy as np
    import torch

    # delrec's loaders.py hardcodes num_workers=4 in its SHD DataLoaders, and
    # torch's multi-process loader needs a named pipe for its worker queue --
    # which the DSH file sandbox refuses (WinError 5 on multiprocessing.Queue).
    # loaders.py lives outside the workspace so it cannot be edited here; patch
    # DataLoader instead, before delrec.datasets binds it at import time.
    import torch.utils.data as _tud
    _OrigDataLoader = _tud.DataLoader

    class _DataLoaderInProcess(_OrigDataLoader):
        def __init__(self, *args, **kwargs):
            kwargs["num_workers"] = 0
            kwargs.pop("persistent_workers", None)
            kwargs.pop("prefetch_factor", None)
            super().__init__(*args, **kwargs)

    _tud.DataLoader = _DataLoaderInProcess
    torch.utils.data.DataLoader = _DataLoaderInProcess

    from delrec.datasets import load_dataset
    from delrec.delay_layers import axonal_recdel
    from delrec.utils import seed_everything

    cfg_mod = importlib.import_module("configs.perf_SHD")
    trainer = importlib.import_module("delrec.training.shd")
    zoo = importlib.import_module("delrec.networks_shd")

    config = cfg_mod.Config()
    config.seed = 1111
    config.results_dir = str(RUN)
    # The DSH file sandbox forbids named-pipe creation, which torch's
    # multi-process DataLoader needs for its worker queues (WinError 5 on
    # multiprocessing.Queue).  Reading the 57 test batches in-process is
    # slower but works confined.
    config.num_workers = 0
    seed_everything(seed=config.seed, is_cuda=True)

    print("Config:")
    print(f"  time_step={config.time_step}  left_pad={config.left_padding}  "
          f"right_pad={config.right_padding}  batch={config.batch_size}")
    print(f"  fixed_T={getattr(config, 'fixed_T', 'MISSING')}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"  device={device}")

    _, _, test_loader = load_dataset(config)
    print(f"  test batches: {len(test_loader)}")

    model = zoo.SNN_synaptic_recurrent_delays(config).to(device)
    ckpt = torch.load(RUN / "best.pth", map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model"], strict=False)

    n_epochs = config.epochs
    tr = RUN / "train_res.csv"
    if tr.is_file():
        n_epochs = max(1, len([c for c in tr.read_text(encoding="utf-8").splitlines()[0]
                               .split(",")[1:] if c.strip()]))
    config.epochs = n_epochs
    for e in range(n_epochs):
        for m in model.modules():
            if isinstance(m, axonal_recdel):
                m.update_sigma(e)
    print(f"  sigma replayed over {n_epochs} epochs -> "
          f"{[round(float(m.sigma), 6) for m in model.modules() if isinstance(m, axonal_recdel)]}")

    layer = None
    for m in model.modules():
        if isinstance(m, axonal_recdel):
            layer = m
    base = layer.recurrent_delays.detach().clone()
    print(f"  base delays: min {float(base.min()):.4f} max {float(base.max()):.4f} "
          f"mean {float(base.mean()):.4f}")

    model.eval()
    acc0, loss0 = trainer.test(test_loader, model, int(ckpt.get("epoch", 0)), device, config)
    print()
    print("=" * 74)
    print(f"BASELINE (checkpoint delays)  acc={acc0:.4f}  loss={loss0:.4f}")
    print("=" * 74)

    out = {"run": str(RUN), "baseline_acc": float(acc0), "baseline_loss": float(loss0),
           "sigma": float([m.sigma for m in model.modules()
                           if isinstance(m, axonal_recdel)][0]),
           "placements": {}}
    rows = []

    for stem, k, kind in PLACEMENTS:
        p = RES / f"{stem}.npz"
        if not p.exists():
            print(f"\n  [skip] {stem} not found")
            continue
        z = np.load(p)
        absorbed = z["absorbed"]
        picked = z["picked"] if "picked" in z.files else np.zeros_like(absorbed)
        # "double" layers its own mask: layer1 (all r=2, +1) plus layer2 (r=1, +2)
        if kind == "double":
            picked = z["layer1"] | z["layer2"]
        # for a pure placement nothing is shifted; touch is empty by construction
        touch = absorbed & picked if kind in ("mix", "double") else np.zeros_like(absorbed)

        # sanity: the file's delay matrix must be the one the model holds.
        # Compare after integer rounding on both sides -- the placement file
        # stores int16 (placement_sa.load_delays applies np.round) while the
        # checkpoint holds float32, so a fractional 20.49995 legitimately maps
        # to 20 and comparing with np.round(x, 4) would manufacture a 0.5 gap.
        if "delays" in z.files:
            dd = np.abs(np.round(base.cpu().numpy()).astype(np.int32)
                        - z["delays"].astype(np.int32)).max()
            if dd > 0:
                print(f"\n  [skip] {stem}: delay matrix differs by {dd}")
                continue

        d_new = base.clone()
        idx = torch.as_tensor(touch, device=base.device)
        d_new[idx] = torch.as_tensor(k * z["hstar"], dtype=base.dtype,
                                     device=base.device)[idx]

        with torch.no_grad():
            layer.recurrent_delays.copy_(d_new)
        model.eval()
        acc, loss = trainer.test(test_loader, model, int(ckpt.get("epoch", 0)),
                                 device, config)
        with torch.no_grad():
            layer.recurrent_delays.copy_(base)

        n_abs = int(absorbed.sum())
        n_shift = int(touch.sum())
        rows.append((stem, k, kind, n_abs, n_shift, acc, acc - acc0, loss))
        out["placements"][stem] = {
            "k": k, "kind": kind, "absorbed": n_abs, "shifted": n_shift,
            "acc": float(acc), "loss": float(loss), "delta_vs_baseline": float(acc - acc0),
            "bits_saved": int(n_abs * 6),
        }
        # merge into the on-disk record so later runs never erase earlier results
        acc_path = RES / "mix_accuracy.json"
        try:
            prev = json.loads(acc_path.read_text(encoding="utf-8"))
            merged = prev.get("placements", {})
        except (OSError, json.JSONDecodeError):
            merged = {}
        merged.update(out["placements"])
        out["placements"] = merged
        acc_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
        print(f"\n  {stem}")
        print(f"    absorbed {n_abs:,}   shifted {n_shift:,}   "
              f"acc={acc:.4f}   delta={acc - acc0:+.4f}   loss={loss:.4f}", flush=True)

    print()
    print("=" * 96)
    print(f"{'placement':<44}{'k':>3}{'kind':>6}{'absorbed':>10}{'shifted':>9}"
          f"{'acc':>10}{'delta':>9}")
    print("-" * 96)
    for stem, k, kind, n_abs, n_shift, acc, d, _ in rows:
        print(f"{stem:<44}{k:>3}{kind:>6}{n_abs:>10,}{n_shift:>9,}"
              f"{acc:>9.4f}%{d:>+9.4f}")
    print("-" * 96)
    print(f"{'BASELINE':<44}{'':>3}{'':>6}{'':>10}{'':>9}{acc0:>9.4f}%")

    (RES / "mix_accuracy.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nwrote {RES / 'mix_accuracy.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
