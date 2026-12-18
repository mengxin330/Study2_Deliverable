"""Train the Study 2B core-pair model.

The placement is fixed (the best one from Study 2) and the delay of a connection
becomes D[core(i), core(j)] for a 64x64 table.  Everything else — the layer stack,
the optimiser, the sigma annealing, the checkpoint selection — is DelRec's own, so
this script registers one extra model class and then runs experiments/train.py.

Usage (from /content/DelRec):
    python .../study2b/train_s2b.py --assign <npz> --seeds 1111 --epochs 10
"""
import argparse
import pathlib
import runpy
import sys

import numpy as np
import torch

# study2b/ must be importable as a package for the relative import in corepair_model
HERE = pathlib.Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE.parent.parent)]


def load_assign(npz_path):
    z = np.load(npz_path)
    if "assign" not in z.files:
        raise KeyError(f"{npz_path} has no 'assign'; keys: {z.files}")
    return torch.tensor(z["assign"], dtype=torch.long)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--assign", required=True,
                    help="placement npz holding the 256 neuron-to-core numbers")
    ap.add_argument("--seeds", default="1111")
    ap.add_argument("--epochs", default="10")
    ap.add_argument("--out", default="/content/work/exp/corepair_T100")
    ap.add_argument("--dataset", default="shd")
    ap.add_argument("--kernel", default="v2")
    ap.add_argument("--synaptic-kernel", default="v2")
    ap.add_argument("--delrec", default="/content/DelRec")
    ap.add_argument("--dry", action="store_true",
                    help="register and build the model, do not start training")
    args = ap.parse_args()

    delrec_root = pathlib.Path(args.delrec)
    sys.path[:0] = [str(delrec_root), str(delrec_root / "src")]

    assign = load_assign(args.assign)
    print(f"assign: {assign.numel()} neurons, {assign.max().item() + 1} cores")

    from delrec import networks_shd
    from study2b.corepair_model import make_model_class

    cls = make_model_class(assign)
    networks_shd.SNN_corepair = cls

    if args.dry:
        import importlib
        cfg = importlib.import_module("configs.perf_SHD").Config()
        m = cls(cfg).cuda()
        from study2b.corepair_layer import CorePairRecdel
        layer = next(x for x in m.modules() if isinstance(x, CorePairRecdel))
        n_delay = layer.recurrent_delays.numel()
        print(f"registered; {n_delay} delay parameters (was 65536)")
        x = torch.randn(cfg.time_step, 2, cfg.input_size).cuda()
        y = m(x)
        print("forward ok", tuple(y.shape))
        y.sum().backward()
        g = layer.recurrent_delays.grad
        print("D grad norm", float(g.norm()) if g is not None else None)
        return

    sys.argv = [
        "train.py", "--dataset", args.dataset, "--model", "SNN_corepair",
        "--seeds", args.seeds, "--epochs", args.epochs,
        "--kernel", args.kernel, "--synaptic-kernel", args.synaptic_kernel,
        "--out", args.out,
    ]
    train_py = delrec_root / "experiments" / "train.py"
    runpy.run_path(str(train_py), run_name="__main__")


if __name__ == "__main__":
    main()
