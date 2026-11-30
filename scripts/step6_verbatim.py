#!/usr/bin/env python
"""Verify a DelRec SHD checkpoint reproduces its recorded test accuracy,
then optionally re-measure with Study 2's realised delays.

Copied from ``新SNN/Study1/verify/verify_delay_test.py``.  Only four things were
changed; everything else -- ``load_dataset``, ``fixed_collate_100``, the sigma
replay, ``trainer.test`` -- is untouched:

    --repo default        /content/DelRec  ->  D:\\DelRec
    --run-dir default     discovered       ->  Study1_Deliverable_v2/checkpoints/delay_T100
    EXPECTED_DEFAULT      86.6959          ->  84.2982
    model class           SNN_recurrent_delays -> SNN_synaptic_recurrent_delays
                          (the checkpoint's recurrent_delays is (256, 256), i.e.
                           per-synapse; SNN_recurrent_delays would be (256,))

Why replay sigma: ``sigma`` is a plain attribute on ``axonal_recdel``, not a
buffer, so it is absent from the state_dict. For SHD the final test uses the
training-time spread, so the value in force at the best epoch has to be
reconstructed by replaying ``update_sigma(epoch)``.  ``update_sigma`` reads
``self.config.epochs``, so the config must carry the run's real epoch count
before the schedule is replayed -- otherwise decay_per_epoch is computed against
the upstream default (150) and sigma comes out wrong.

Modes
-----
    --mode orig   measure the checkpoint as it is; must reproduce --expected
    --mode mix    write Study 2's realised delays first (the picked r=2
                  connections get d+1), then measure

Usage
    python step6_verbatim.py --mode orig
    python step6_verbatim.py --mode mix --placement placement_k3_absorb_mix_cap16
"""
from __future__ import annotations

import argparse
import importlib
import json
import sys
from pathlib import Path

EXPECTED_DEFAULT = 84.2982      # final_test.json of checkpoints/delay_T100
REPO_DEFAULT = r"D:\DelRec"
RUN_DEFAULT = (r"C:\Users\yangz\Desktop\deepseek工位\Study1_Deliverable_v2"
               r"\checkpoints\delay_T100")
RES_DEFAULT = (r"C:\Users\yangz\Desktop\deepseek工位\Study2_Deliverable\results")
K_DEFAULT = 3


def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--repo", default=REPO_DEFAULT)
    p.add_argument("--run-dir", default=RUN_DEFAULT)
    p.add_argument("--ckpt", default="best.pth")
    p.add_argument("--seed", type=int, default=1111)
    p.add_argument("--expected", type=float, default=EXPECTED_DEFAULT)
    p.add_argument("--tol", type=float, default=1e-3)
    p.add_argument("--mode", choices=["orig", "mix"], default="orig")
    p.add_argument("--placement", default="placement_k3_absorb_mix_cap16")
    p.add_argument("--results", default=RES_DEFAULT)
    p.add_argument("--round", action="store_true",
                   help="round recurrent_delays to integers before testing "
                        "(DelRec paper section 2.2)")
    p.add_argument("--duration", type=int, default=None,
                   help="override the frame duration used to build the SHD cache; "
                        "default is the run's own time_step")
    return p


def main() -> int:
    args = build_argparser().parse_args()

    repo = Path(args.repo).resolve()
    if not repo.is_dir():
        sys.exit(f"--repo does not exist: {repo}")
    sys.path[:0] = [str(repo), str(repo / "src")]

    import numpy as np
    import torch
    from delrec.datasets import load_dataset
    from delrec.delay_layers import axonal_recdel
    from delrec.utils import seed_everything

    run_dir = Path(args.run_dir)
    ckpt_path = run_dir / args.ckpt
    print(f"repo     : {repo}")
    print(f"run_dir  : {run_dir}")
    print(f"ckpt     : {ckpt_path}")
    print(f"mode     : {args.mode}")
    if not ckpt_path.is_file():
        sys.exit(f"checkpoint missing: {ckpt_path}")

    cfg_mod = importlib.import_module("configs.perf_SHD")
    trainer = importlib.import_module("delrec.training.shd")
    zoo = importlib.import_module("delrec.networks_shd")

    config = cfg_mod.Config()
    config.seed = args.seed
    config.results_dir = str(run_dir)

    # The run's own config.json is the authority for input geometry.  The class
    # attributes in perf_SHD.py are computed once from the upstream default
    # time_step=10, so overriding time_step alone leaves left_padding/right_padding
    # stale by (24-16)=8 steps, which is enough to destroy accuracy.
    meta_path = run_dir / "config.json"
    if meta_path.is_file():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        print("run config.json overrides:")
        for key in ("time_step", "n_bins", "batch_size", "hidden_layers", "tau",
                    "bias", "use_batch_norm", "max_rec_delay", "sigma_init",
                    "sigma_decay"):
            if key in meta:
                setattr(config, key, meta[key])
                print(f"  {key} = {meta[key]}")
        if args.duration is not None:
            print(f"  duration override: {config.time_step} -> {args.duration}")
            config.time_step = args.duration
        mfd = 250 // int(config.time_step)
        config.max_feedforward_delay = mfd
        config.left_padding = mfd - 1
        config.right_padding = (mfd - 1) // 2
        print(f"  recomputed: max_feedforward_delay={mfd}  "
              f"left_padding={config.left_padding}  right_padding={config.right_padding}")
        for key in ("max_feedforward_delay", "left_padding", "right_padding"):
            if key in meta and meta[key] != getattr(config, key):
                print(f"  WARNING: {key}={getattr(config, key)} but config.json says {meta[key]}")

    seed_everything(seed=args.seed, is_cuda=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device   : {device}")
    print(f"epochs   : {config.epochs}  hidden={config.hidden_layers}  "
          f"tau={config.tau}  bn={config.use_batch_norm}  bias={config.bias}")
    print(f"time_step={config.time_step}  left_pad={config.left_padding}  "
          f"right_pad={config.right_padding}  mbatch={config.batch_size}")

    train_loader, valid_loader, test_loader = load_dataset(config)
    print(f"loaders  : train={len(train_loader)} valid={len(valid_loader)} "
          f"test={len(test_loader)} (batches)")

    model = zoo.SNN_synaptic_recurrent_delays(config).to(device)
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    state = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    incompatible = model.load_state_dict(state, strict=False)
    if incompatible.missing_keys:
        print(f"WARNING missing_keys   : {incompatible.missing_keys}")
    if incompatible.unexpected_keys:
        print(f"WARNING unexpected_keys: {incompatible.unexpected_keys}")

    best_epoch = int(ckpt.get("epoch", 0)) if isinstance(ckpt, dict) else 0
    best_val = float(ckpt.get("acc", float("nan"))) if isinstance(ckpt, dict) else float("nan")
    print(f"ckpt     : epoch={best_epoch}  recorded_val_acc={best_val:.4f}")

    # ---- sigma replay (unchanged from the original) ---------------------
    n_epochs = config.epochs
    tr_csv = run_dir / "train_res.csv"
    if tr_csv.is_file():
        header = tr_csv.read_text(encoding="utf-8").splitlines()[0]
        n_epochs = max(1, len([c for c in header.split(",")[1:] if c.strip()]))
    print(f"epochs trained   : {n_epochs} (config default was {config.epochs})")
    config.epochs = n_epochs
    for e in range(n_epochs):
        for m in model.modules():
            if isinstance(m, axonal_recdel):
                m.update_sigma(e)
    sigmas = [round(float(m.sigma), 6)
              for m in model.modules() if isinstance(m, axonal_recdel)]
    print(f"replayed sigma   : {sigmas}")

    if args.round:
        with torch.no_grad():
            for m in model.modules():
                if isinstance(m, axonal_recdel):
                    before = m.recurrent_delays.detach().clone()
                    m.recurrent_delays.copy_(m.recurrent_delays.round())
                    frac = (before - before.round()).abs()
                    print(f"ROUNDED: max fractional part was {float(frac.max()):.4f}, "
                          f"max delay now {float(m.recurrent_delays.max()):.1f}")

    model.eval()
    acc, loss = trainer.test(test_loader, model, best_epoch, device, config)

    delta = acc - args.expected
    ok = abs(delta) <= args.tol

    print()
    print("=" * 60)
    print(f"VERIFY    acc={acc:.4f}  loss={loss:.4f}")
    print(f"EXPECTED  acc={args.expected:.6f}")
    print(f"DELTA     {delta:+.6f}   tol={args.tol}")
    print(f"RESULT    {'PASS' if ok else 'FAIL'}")
    print("=" * 60)

    out = {
        "mode": args.mode, "acc": float(acc), "loss": float(loss),
        "expected": args.expected, "delta": float(delta), "passed": bool(ok),
        "best_epoch": best_epoch, "recorded_val_acc": best_val,
        "replayed_sigma": sigmas, "n_epochs": n_epochs,
        "checkpoint": str(ckpt_path),
    }

    if not ok:
        print("\nDiagnostics if this failed:")
        print("  - Was the repo patched? fixed_collate_100 (T=100) in loaders.py")
        print("    and the mean readout in shd.py's calc_loss_SHD/calc_metric_SHD")
        print("    both change the number.")
        print("  - Was the SHD data cached with the same binning?")
        print("  - Try --ckpt last.pth to see whether the epoch differs.")

    # ---- optional: realised delays --------------------------------------
    if args.mode == "mix":
        import numpy as np
        res = Path(args.results)
        z = np.load(res / f"{args.placement}.npz")
        d_export, hs = z["delays"], z["hstar"]
        absorbed = z["absorbed"]
        picked = z["picked"] if "picked" in z.files else np.zeros_like(absorbed)
        touch = absorbed & picked

        layer = None
        for m in model.modules():
            if isinstance(m, axonal_recdel):
                layer = m
        assert layer is not None
        base = np.round(layer.recurrent_delays.detach().cpu().numpy()).astype(np.int64)
        print(f"\ncheckpoint delays: min {base.min()}, max {base.max()}, "
              f"distinct {len(np.unique(base))}")
        print(f"placement {args.placement}: {int(touch.sum())} entries to shift by +1")

        d_new = base.copy()
        d_new[touch] = K_DEFAULT * hs[touch]
        if d_new.max() > base.max():
            sys.exit(f"max delay would grow {base.max()} -> {d_new.max()}")
        with torch.no_grad():
            layer.recurrent_delays.copy_(
                torch.as_tensor(d_new, dtype=layer.recurrent_delays.dtype,
                                device=layer.recurrent_delays.device))
        print(f"wrote realised delays, max still {d_new.max()}")

        acc2, loss2 = trainer.test(test_loader, model, best_epoch, device, config)
        print()
        print("=" * 60)
        print(f"REALISED  acc={acc2:.4f}  loss={loss2:.4f}")
        print(f"CHANGE    {acc2 - acc:+.4f} points vs the checkpoint's own delays")
        print("=" * 60)
        out.update({"acc_realised": float(acc2), "loss_realised": float(loss2),
                    "delta_vs_orig": float(acc2 - acc),
                    "n_shifted": int(touch.sum()), "placement": args.placement})

    (run_dir / f"verify_step6_{args.mode}.json").write_text(
        json.dumps(out, indent=2), encoding="utf-8")
    print(f"wrote {run_dir / f'verify_step6_{args.mode}.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
