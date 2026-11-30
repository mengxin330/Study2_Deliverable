"""Study 2, Step 6 — official DelRec evaluation, original delays vs realised delays.

Nothing here re-implements the inference loop.  It calls exactly what the authors
call:

    SHD_dataloaders(cfg)              -> the binned frame loaders
    delrec.training.shd.test(...)     -> reset_states + calc_metric_SHD + round_pos

Two measurements, same harness:

    orig   the checkpoint's own delays                  -> must reproduce Study 1's 84.30 %
    new    the realised delays (36 entries shifted +1)  -> the accuracy cost of the shift

If `orig` does not land on 84.30 %, the harness or the config is wrong and the
second number means nothing.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

S1 = pathlib.Path(r"C:\Users\yangz\Desktop\deepseek工位\Study1_Deliverable_v2")
sys.path.insert(0, str(S1 / "scripts"))

DELREC = pathlib.Path(r"D:\DelRec")
for _extra in (str(DELREC), str(DELREC / "src")):
    if _extra not in sys.path:
        sys.path.insert(0, _extra)

RES = HERE.parent / "results"
K = 3
BASELINE_ACC = 84.30

CONFIG_KEYS = ("hidden_layers", "tau", "bias", "use_batch_norm", "sigma_init",
               "sigma_decay", "max_rec_delay", "use_augmentations", "lr_w",
               "n_bins", "time_step", "round_pos_each_epoch", "store_v_seq",
               "backend")


def make_config(run_dir: pathlib.Path):
    import importlib
    cfg_mod = importlib.import_module("configs.perf_SHD")
    cfg = cfg_mod.Config()

    meta_path = run_dir / "config.json"
    if meta_path.is_file():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        applied = []
        for k in CONFIG_KEYS:
            if k in meta:
                setattr(cfg, k, meta[k])
                applied.append(f"{k}={meta[k]}")
        print("  config overrides from the checkpoint:")
        for line in applied:
            print(f"    {line}")

    # `left_padding` / `right_padding` are computed in the Config class body from
    # `time_step`, so overriding time_step above does NOT update them.  The run's
    # own config.json records the correct values, which the formula reproduces:
    #     max_feedforward_delay = 250 // time_step
    #     left_padding          = max_feedforward_delay - 1
    #     right_padding         = (max_feedforward_delay - 1) // 2
    mfd = 250 // int(cfg.time_step)
    cfg.max_feedforward_delay = mfd
    cfg.left_padding = mfd - 1
    cfg.right_padding = (mfd - 1) // 2
    print(f"  recomputed from time_step={cfg.time_step}: "
          f"max_feedforward_delay={mfd}, left_padding={cfg.left_padding}, "
          f"right_padding={cfg.right_padding}")
    if meta_path.is_file():
        for k in ("max_feedforward_delay", "left_padding", "right_padding"):
            if k in meta and meta[k] != getattr(cfg, k):
                print(f"  WARNING: {k} is {getattr(cfg, k)} but config.json says {meta[k]}")

    cfg.datasets_path = str(DELREC / "Datasets" / "SHD")
    cfg.use_augmentations = False          # evaluation only
    return cfg


def get_layer(dm):
    layer = None
    for mod in dm.model.modules():
        if isinstance(mod, dm._axonal_recdel):
            layer = mod
    assert layer is not None, "no recurrent-delay layer"
    return layer


def evaluate(cfg, model, device, tag):
    from delrec.datasets.loaders import SHD_dataloaders
    from delrec.training.shd import test as shd_test

    print(f"\n  [{tag}] building loaders ...")
    _, _, test_loader = SHD_dataloaders(cfg)
    print(f"  [{tag}] running test split ({len(test_loader)} batches) ...")
    import time
    t0 = time.time()
    acc, loss = shd_test(test_loader, model, 0, device, cfg)
    print(f"  [{tag}] accuracy {acc:.2f}%   loss {loss:.4f}   ({time.time()-t0:.0f}s)")
    return float(acc), float(loss)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stem", default="placement_k3_absorb_mix_cap16")
    a = ap.parse_args()

    import torch
    from delay_model import DelayModel

    run_dir = S1 / "checkpoints" / "delay_T100"
    print(f"=== Step 6 (official harness)  checkpoint={run_dir.name} ===")
    cfg = make_config(run_dir)

    dm = DelayModel(run_dir=str(run_dir), verbose=False,
                    model_cls="SNN_synaptic_recurrent_delays")
    dm.model.eval()
    layer = get_layer(dm)
    base = np.round(layer.recurrent_delays.detach().cpu().numpy()).astype(np.int64)
    print(f"  delays: min {base.min()}, max {base.max()}, distinct {len(np.unique(base))}")

    # ---------- 1. original delays ----------
    acc_orig, loss_orig = evaluate(cfg, dm.model, dm.device, "orig")
    delta_orig = acc_orig - BASELINE_ACC
    print(f"  vs Study 1 baseline {BASELINE_ACC:.2f}%: {delta_orig:+.2f} points")
    if abs(delta_orig) > 1.0:
        print("  WARNING: the original-delay run did not reproduce the baseline. "
              "Fix this before trusting the realised-delay number.")

    # ---------- 2. realised delays ----------
    z = np.load(RES / f"{a.stem}.npz")
    d_export, hs = z["delays"], z["hstar"]
    absorbed = z["absorbed"]
    picked = z["picked"] if "picked" in z.files else np.zeros_like(absorbed)
    touch = absorbed & picked

    if not np.array_equal(base, d_export):
        print(f"  NOTE: exported matrix differs from the checkpoint in "
              f"{int((base != d_export).sum())} entries; editing the checkpoint's own copy")
    d_new = base.copy()
    d_new[touch] = K * hs[touch]
    assert np.allclose(d_new, np.round(d_new))
    if d_new.max() > base.max():
        raise SystemExit(f"max delay would grow {base.max()} -> {d_new.max()}; "
                         f"the spike window depth would change")

    print(f"\n  realised delays: {int(touch.sum())} entries shifted to d+1, "
          f"max still {d_new.max()}, distinct values {len(np.unique(d_new))}")
    with torch.no_grad():
        layer.recurrent_delays.copy_(
            torch.as_tensor(d_new, dtype=layer.recurrent_delays.dtype,
                            device=layer.recurrent_delays.device))

    acc_new, loss_new = evaluate(cfg, dm.model, dm.device, "realised")
    delta_new = acc_new - acc_orig
    print(f"  change vs original delays: {delta_new:+.2f} points")
    print(f"  change vs Study 1       : {acc_new - BASELINE_ACC:+.2f} points")
    print(f"  tolerance {1.0:.1f} point -> "
          f"{'PASS' if abs(delta_new) <= 1.0 else 'FAIL'}")

    out = {"stem": a.stem, "k": K,
           "n_changed": int(touch.sum()),
           "acc_orig": acc_orig, "loss_orig": loss_orig,
           "acc_realised": acc_new, "loss_realised": loss_new,
           "study1_baseline": BASELINE_ACC,
           "delta_vs_orig": delta_new, "delta_vs_study1": acc_new - BASELINE_ACC,
           "within_tolerance": bool(abs(delta_new) <= 1.0)}
    (RES / "step6_official.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("\n  saved -> step6_official.json")


if __name__ == "__main__":
    main()
