"""Prove that a mix placement changes the forward pass, and why accuracy can stay flat.

trainer.test returns the arithmetic mean of the 57 batch accuracies, not the
whole-split correct count.  That mean has a resolution of 1/40/57 = 0.0439 points:
a mix that flips predictions inside a batch can still leave every batch's score
untouched if the right-to-wrong and wrong-to-right counts cancel there.

This script reports both accountings side by side, so "accuracy did not move" can
be told apart from "the placement never touched the model".

Usage (cwd must be D:\\DelRec because config.datasets_path is relative):
    python step6_changed.py --placement placement_k3_mix2pct_cap16_retrained --k 3
"""
from __future__ import annotations

import argparse
import importlib
import pathlib
import sys

REPO = pathlib.Path(r"D:\DelRec")
RUN = pathlib.Path(r"C:\Users\yangz\Desktop\deepseek工位\Study2_Deliverable\结果\per_syn_T100_good")
RES = pathlib.Path(r"C:\Users\yangz\Desktop\deepseek工位\Study2_Deliverable\results")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--placement", required=True)
    ap.add_argument("--k", type=int, required=True)
    a = ap.parse_args()

    sys.path[:0] = [str(REPO), str(REPO / "src")]

    import numpy as np
    import torch
    from delrec.datasets import load_dataset
    from delrec.delay_layers import axonal_recdel
    from delrec.utils import reset_states, seed_everything

    cfg_mod = importlib.import_module("configs.perf_SHD")
    zoo = importlib.import_module("delrec.networks_shd")

    config = cfg_mod.Config()
    config.seed = 1111
    seed_everything(seed=config.seed, is_cuda=True)

    _, _, test_loader = load_dataset(config)
    model = zoo.SNN_synaptic_recurrent_delays(config).to("cpu")
    ck = torch.load(RUN / "best.pth", map_location="cpu", weights_only=False)
    model.load_state_dict(ck["model"], strict=False)

    n_epochs = len([c for c in (RUN / "train_res.csv").read_text(encoding="utf-8")
                    .splitlines()[0].split(",")[1:] if c.strip()])
    config.epochs = n_epochs
    for e in range(n_epochs):
        for m in model.modules():
            if isinstance(m, axonal_recdel):
                m.update_sigma(e)
    model.eval()

    layer = [m for m in model.modules() if isinstance(m, axonal_recdel)][0]
    base = layer.recurrent_delays.detach().clone()

    z = np.load(RES / f"{a.placement}.npz")
    absorbed, picked, hs = z["absorbed"], z["picked"], z["hstar"]
    touch = absorbed & picked
    d_new = base.clone()
    idx = torch.as_tensor(touch, device=base.device)
    d_new[idx] = torch.as_tensor(a.k * hs, dtype=base.dtype, device=base.device)[idx]

    n_changed = int((d_new != base).sum())
    print(f"placement : {a.placement}")
    print(f"  k={a.k}  touched={int(touch.sum())}  entries whose value moved={n_changed}")
    if n_changed == 0:
        print("  !! the delay matrix did not change -- the placement is a no-op")
        return 1
    moved = (d_new - base)[d_new != base]
    print(f"  shift: min {float(moved.min()):+.3f}  max {float(moved.max()):+.3f}  "
          f"mean {float(moved.mean()):+.3f}")

    tot, flips, max_abs = 0, 0, 0.0
    ok0 = ok1 = 0
    broke = fixed = 0
    batch0, batch1 = [], []

    with torch.no_grad():
        for inputs, targets, _ in test_loader:
            x = inputs.permute(1, 0, 2).float()
            y = targets

            layer.recurrent_delays.copy_(base)
            reset_states(model=model)
            p0 = model(x).mean(0).argmax(1)

            layer.recurrent_delays.copy_(d_new)
            reset_states(model=model)
            o1 = model(x).mean(0)
            p1 = o1.argmax(1)

            layer.recurrent_delays.copy_(base)
            reset_states(model=model)
            o0 = model(x).mean(0)

            c0 = int((p0 == y).sum())
            c1 = int((p1 == y).sum())
            ok0 += c0
            ok1 += c1
            batch0.append(c0 / y.numel())
            batch1.append(c1 / y.numel())
            broke += int(((p0 == y) & (p1 != y)).sum())
            fixed += int(((p0 != y) & (p1 == y)).sum())

            tot += x.shape[1]
            flips += int((p0 != p1).sum())
            max_abs = max(max_abs, float((o0 - o1).abs().max()))

    nch_b = [i for i in range(len(batch0)) if batch0[i] != batch1[i]]
    avg0 = 100 * sum(batch0) / len(batch0)
    avg1 = 100 * sum(batch1) / len(batch1)

    print()
    print(f"  samples                  : {tot}")
    print(f"  logits max |base-shifted|: {max_abs:.6e}")
    print(f"  predictions flipped      : {flips}   (broke {broke}, fixed {fixed})")
    print()
    print(f"  whole-split accuracy     : {100*ok0/tot:.4f}%  ->  {100*ok1/tot:.4f}%  "
          f"delta {100*(ok1-ok0)/tot:+.4f}")
    print(f"  trainer.test average     : {avg0:.4f}%  ->  {avg1:.4f}%  delta {avg1-avg0:+.4f}")
    print(f"  batches whose score moved: {len(nch_b)} / {len(batch0)}")
    if nch_b:
        for i in nch_b:
            print(f"      batch {i:>2}: {100*batch0[i]:6.2f}% -> {100*batch1[i]:6.2f}%")
    print()
    if max_abs == 0.0:
        print("  VERDICT: forward pass is bit-identical -- the placement truly has no effect")
    elif flips == 0:
        print("  VERDICT: logits moved but no argmax changed -- accuracy legitimately identical")
    elif ok0 == ok1 and len(nch_b) == 0:
        print("  VERDICT: predictions moved only between two wrong classes, "
              "so neither accounting changes")
    else:
        print(f"  VERDICT: {flips} prediction(s) moved; see the two accountings above")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
