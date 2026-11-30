"""Step 6, minimal: reproduce the trained run's own final test, then swap in realised delays.

No config overrides.  D:\\DelRec now holds the exact four files from
training_bundle/delrec/ that the training script copied in, so `Config()` IS the
training configuration (time_step=14, left_padding=16, batch_size=40, fixed_T=100).

Everything else is what experiments/train.py does at the end of a run:

    config = Config()
    load_dataset(config)
    model = SNN_synaptic_recurrent_delays(config)
    model.load_state_dict(ckpt["model"], strict=False)
    replay sigma over the run's real epoch count
    trainer.test(test_loader, model, ...)
"""
from __future__ import annotations

import argparse
import importlib
import json
import sys
from pathlib import Path

REPO = Path(r"D:\DelRec")
RUN = Path(r"C:\Users\yangz\Desktop\deepseek工位\Study2_Deliverable\结果\per_syn_T100_good")
RES = Path(r"C:\Users\yangz\Desktop\deepseek工位\Study2_Deliverable\results")
EXPECTED = 90.8772
K = 3


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="best.pth")
    ap.add_argument("--mode", choices=["orig", "mix"], default="orig")
    ap.add_argument("--placement", default="placement_k3_absorb_mix_cap16")
    ap.add_argument("--round", action="store_true")
    ap.add_argument("--sigma", type=float, default=None)
    a = ap.parse_args()

    sys.path[:0] = [str(REPO), str(REPO / "src")]
    import numpy as np
    import torch
    from delrec.datasets import load_dataset
    from delrec.delay_layers import axonal_recdel
    from delrec.utils import seed_everything

    cfg_mod = importlib.import_module("configs.perf_SHD")
    trainer = importlib.import_module("delrec.training.shd")
    zoo = importlib.import_module("delrec.networks_shd")

    config = cfg_mod.Config()
    config.seed = 1111
    config.results_dir = str(RUN)
    seed_everything(seed=config.seed, is_cuda=True)

    print(f"Config (straight from the bundle-patched perf_SHD.py):")
    print(f"  time_step={config.time_step}  left_pad={config.left_padding}  "
          f"right_pad={config.right_padding}")
    print(f"  batch_size={config.batch_size}  epochs={config.epochs}  "
          f"hidden={config.hidden_layers}  tau={config.tau}")
    print(f"  fixed_T={getattr(config, 'fixed_T', 'MISSING')}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"  device={device}")

    _, _, test_loader = load_dataset(config)
    print(f"  test batches: {len(test_loader)}")

    model = zoo.SNN_synaptic_recurrent_delays(config).to(device)
    ckpt = torch.load(RUN / a.ckpt, map_location=device, weights_only=False)
    state = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    inc = model.load_state_dict(state, strict=False)
    if inc.missing_keys:
        print(f"  WARNING missing : {inc.missing_keys}")
    if inc.unexpected_keys:
        print(f"  WARNING unexpected: {inc.unexpected_keys}")
    print(f"  loaded {a.ckpt}: epoch={ckpt.get('epoch')}  acc={ckpt.get('acc'):.4f}")

    n_epochs = config.epochs
    tr = RUN / "train_res.csv"
    if tr.is_file():
        header = tr.read_text(encoding="utf-8").splitlines()[0]
        n_epochs = max(1, len([c for c in header.split(",")[1:] if c.strip()]))
    config.epochs = n_epochs
    for e in range(n_epochs):
        for m in model.modules():
            if isinstance(m, axonal_recdel):
                m.update_sigma(e)
    sig = [round(float(m.sigma), 6) for m in model.modules()
           if isinstance(m, axonal_recdel)]
    print(f"  epochs replayed={n_epochs}  sigma={sig}")

    if a.sigma is not None:
        for m in model.modules():
            if isinstance(m, axonal_recdel):
                m.sigma = float(a.sigma)
                m.use_sig_p = False
        print(f"  sigma OVERRIDDEN to {a.sigma}")

    if a.round:
        with torch.no_grad():
            for m in model.modules():
                if isinstance(m, axonal_recdel):
                    fr = (m.recurrent_delays - m.recurrent_delays.round()).abs()
                    m.recurrent_delays.copy_(m.recurrent_delays.round())
                    print(f"  rounded delays (max frac was {float(fr.max()):.4f})")

    model.eval()
    acc, loss = trainer.test(test_loader, model, int(ckpt.get("epoch", 0)),
                             device, config)
    print()
    print("=" * 62)
    print(f"ORIGINAL DELAYS   acc={acc:.4f}   loss={loss:.4f}")
    print(f"EXPECTED          acc={EXPECTED:.4f}")
    print(f"DELTA             {acc - EXPECTED:+.4f}")
    print("=" * 62)

    out = {"mode": a.mode, "acc_orig": float(acc), "loss_orig": float(loss),
           "expected": EXPECTED, "delta": float(acc - EXPECTED),
           "sigma": sig, "n_epochs": n_epochs, "rounded": a.round}

    if a.mode == "mix":
        z = np.load(RES / f"{a.placement}.npz")
        hs = z["hstar"]
        absorbed = z["absorbed"]
        picked = z["picked"] if "picked" in z.files else np.zeros_like(absorbed)
        touch = absorbed & picked

        layer = None
        for m in model.modules():
            if isinstance(m, axonal_recdel):
                layer = m
        base = layer.recurrent_delays.detach().clone()
        d_new = base.clone()
        idx = torch.as_tensor(touch, device=base.device)
        d_new[idx] = torch.as_tensor(K * hs, dtype=base.dtype,
                                     device=base.device)[idx]
        print(f"\n  realised delays: {int(touch.sum())} entries changed, "
              f"max {float(d_new.max()):.2f} (was {float(base.max()):.2f})")
        with torch.no_grad():
            layer.recurrent_delays.copy_(d_new)

        acc2, loss2 = trainer.test(test_loader, model, int(ckpt.get("epoch", 0)),
                                   device, config)
        print()
        print("=" * 62)
        print(f"REALISED DELAYS   acc={acc2:.4f}   loss={loss2:.4f}")
        print(f"CHANGE            {acc2 - acc:+.4f} points")
        print("=" * 62)
        out.update({"acc_realised": float(acc2), "loss_realised": float(loss2),
                    "delta_vs_orig": float(acc2 - acc), "n_shifted": int(touch.sum())})

    tag = a.mode + ("_round" if a.round else "")
    (RUN / f"verify_minimal_{tag}.json").write_text(
        json.dumps(out, indent=2), encoding="utf-8")
    print(f"wrote verify_minimal_{tag}.json")


if __name__ == "__main__":
    main()
