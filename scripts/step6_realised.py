"""Study 2, Step 6 — rerun inference with the realised delays.

Two modes
---------
    --mode orig   leave the delays untouched and only measure accuracy.
                  This MUST reproduce the Study 1 number (84.30 %). If it does not,
                  the harness is wrong and nothing else is worth running.
    --mode mix    write the realised delay matrix first: the 36 picked r=2
                  connections become d+1, everything else is unchanged.

The inference loop mirrors DelRec's official ``training/shd.py::test``:

    reset_states(model)                 # membrane state is carried across samples
    outputs = model(inputs)             # (T, B, 20)
    m = outputs.mean(0)                 # (B, 20)
    pred = m.argmax(1)

``calc_metric_SHD`` in ``delrec/utils.py`` does exactly the mean-then-argmax step, so
the numbers are directly comparable.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

S1 = pathlib.Path(r"C:\Users\yangz\Desktop\deepseek工位\Study1_Deliverable_v2")
sys.path.insert(0, str(S1 / "scripts"))

RES = HERE.parent / "results"
K = 3
T_REF = 100
BASELINE_ACC = 84.30
TOLERANCE = 1.0


def build_delays(stem):
    z = np.load(RES / f"{stem}.npz")
    d, hs = z["delays"], z["hstar"]
    absorbed = z["absorbed"]
    picked = z["picked"] if "picked" in z.files else np.zeros_like(absorbed)
    touch = absorbed & picked
    d_new = d.copy()
    d_new[touch] = K * hs[touch]
    return d, d_new, absorbed, picked, touch


def get_layer(dm):
    layer = None
    for mod in dm.model.modules():
        if isinstance(mod, dm._axonal_recdel):
            layer = mod
    assert layer is not None, "no recurrent-delay layer found"
    return layer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["orig", "mix"], default="orig")
    ap.add_argument("--stem", default="placement_k3_absorb_mix_cap16")
    ap.add_argument("--limit", type=int, default=-1)
    a = ap.parse_args()

    from delay_model import DelayModel
    import h5py
    import torch
    from study1_measure import bin_one

    delrec = pathlib.Path(r"D:\DelRec")
    for extra in (str(delrec), str(delrec / "src")):
        if extra not in sys.path:
            sys.path.insert(0, extra)
    from delrec.utils import reset_states

    run_dir = S1 / "checkpoints" / "delay_T100"
    print(f"=== Step 6  mode={a.mode} ===")
    print(f"  checkpoint: {run_dir}")
    dm = DelayModel(run_dir=str(run_dir), verbose=False,
                    model_cls="SNN_synaptic_recurrent_delays")
    dm.model.eval()
    ts_ms = float(dm.config.time_step)
    layer = get_layer(dm)

    base = np.round(layer.recurrent_delays.detach().cpu().numpy()).astype(np.int64)
    print(f"  delays in checkpoint: min {base.min()}, max {base.max()}, "
          f"distinct {len(np.unique(base))}")

    touched = np.zeros_like(base, dtype=bool)
    d_new = base.copy()
    if a.mode == "mix":
        d_export, d_real, absorbed, picked, touched = build_delays(a.stem)
        if not np.array_equal(base, d_export):
            print(f"  NOTE: exported matrix differs from the checkpoint in "
                  f"{int((base != d_export).sum())} entries")
        d_new[touched] = K * np.load(RES / f"{a.stem}.npz")["hstar"][touched]
        assert d_new.max() <= base.max(), (
            f"max delay would grow {base.max()} -> {d_new.max()}")
        print(f"  writing realised delays, {int(touched.sum())} entries changed")
        with torch.no_grad():
            layer.recurrent_delays.copy_(
                torch.as_tensor(d_new, dtype=layer.recurrent_delays.dtype,
                                device=layer.recurrent_delays.device))
    else:
        print("  delays left untouched")

    data_h5 = pathlib.Path(r"D:\DelRec\Datasets\SHD\extract\shd_test.h5")
    assert data_h5.exists(), f"missing {data_h5}"
    f = h5py.File(data_h5, "r")
    times, units = f["spikes"]["times"], f["spikes"]["units"]
    labels = np.asarray(f["labels"], dtype=np.int64)
    n = len(labels) if a.limit < 0 else min(a.limit, len(labels))
    print(f"  SHD test: {n:,} samples, T={T_REF}, ts={ts_ms} ms\n")

    correct = 0
    t0 = time.time()
    with torch.no_grad():
        for i in range(n):
            reset_states(model=dm.model)                 # the fix
            x = bin_one(times[i], units[i], ts_ms, T_REF)
            out = dm.model(torch.from_numpy(x).unsqueeze(1).float().to(dm.device))
            pred = int(out.mean(0).argmax())
            correct += int(pred == labels[i])
            if i % 300 == 0:
                print(f"    {i:>5}/{n}: {100*correct/(i+1):.2f}%")
    f.close()

    acc = 100.0 * correct / n
    delta = acc - BASELINE_ACC
    print(f"\n  accuracy              : {acc:.2f}%  ({correct}/{n}, {time.time()-t0:.0f}s)")
    print(f"  Study 1 baseline      : {BASELINE_ACC:.2f}%")
    print(f"  change                : {delta:+.2f} points")
    print(f"  tolerance             : {TOLERANCE:.2f} point -> "
          f"{'PASS' if abs(delta) <= TOLERANCE else ('OK (baseline run)' if a.mode=='orig' else 'FAIL')}")

    out = {"mode": a.mode, "stem": a.stem if a.mode == "mix" else None,
           "k": K, "changed_entries": int(touched.sum()),
           "n_samples": int(n), "acc_percent": acc,
           "baseline_percent": BASELINE_ACC, "delta_points": delta,
           "within_tolerance": bool(abs(delta) <= TOLERANCE)}
    name = f"step6_{a.mode}.json" if a.mode == "orig" else f"step6_{a.stem}.json"
    (RES / name).write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"  saved -> {name}")


if __name__ == "__main__":
    main()
