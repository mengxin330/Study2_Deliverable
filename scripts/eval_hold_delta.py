"""Accuracy under congestion-induced delay offsets.

The hold-slot simulation produces, per (source neuron, target core, d_designed)
group, an integer arrival offset delta.  Every connection in a group shares the
packet, so they share delta.

The real delay of an absorbed connection is then

    d_real = k * hstar + delta

which is no longer a multiple of k.  That is exactly what congestion does: the
path was designed to deliver at t + k*H and actually delivers at t + k*H + delta.

Loading follows eval_all_mixes.py exactly (same config, same sigma replay, same
trainer.test call) so the numbers are comparable with results/mix_accuracy.json.

Must run from D:\\DelRec (config.datasets_path is relative).

    python -u <this file>
"""
from __future__ import annotations

import argparse
import importlib
import json
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
RES = HERE.parent / "results"
REPO = pathlib.Path(r"D:\DelRec")
RUN = pathlib.Path(r"C:\Users\yangz\Desktop\deepseek工位\Study2_Deliverable\结果\per_syn_T100_good")

K = 3
N = 256


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", default="worst,sample")
    ap.add_argument("--stem", default="placement_k3_double100pct_cap16_retrained",
                    help="placement stem; the delta json is derived from it")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    tag = args.stem.replace("placement_", "").replace("_retrained", "")
    delta_json = RES / f"hold_delta_groups_{tag}.json"
    if not delta_json.is_file():
        delta_json = RES / "hold_delta_groups.json"
    out_path = pathlib.Path(args.out) if args.out else RES / f"hold_accuracy_{tag}.json"
    print(f"stem       {args.stem}")
    print(f"delta json {delta_json.name}")
    print(f"output     {out_path.name}")

    sys.path[:0] = [str(REPO), str(REPO / "src")]

    import numpy as np
    import torch

    # delrec's loaders.py hardcodes num_workers=4; torch's multi-process loader
    # needs a named pipe for its worker queue, which the DSH file sandbox refuses.
    # Patch DataLoader before delrec.datasets binds it, exactly as
    # eval_all_mixes.py does.
    import torch.utils.data as _tud
    _OrigDataLoader = _tud.DataLoader

    class _DataLoaderInProcess(_OrigDataLoader):
        def __init__(self, *a, **kw):
            kw["num_workers"] = 0
            kw.pop("persistent_workers", None)
            kw.pop("prefetch_factor", None)
            super().__init__(*a, **kw)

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
    config.num_workers = 0
    seed_everything(seed=config.seed, is_cuda=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _, _, test_loader = load_dataset(config)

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

    layer = None
    for m in model.modules():
        if isinstance(m, axonal_recdel):
            layer = m
    base = layer.recurrent_delays.detach().clone()
    model.eval()

    print(f"device {device}   test batches {len(test_loader)}")
    print(f"sigma replayed over {n_epochs} epochs -> {float(layer.sigma):.6f}")
    print(f"base delays min {float(base.min()):.4f} max {float(base.max()):.4f} "
          f"mean {float(base.mean()):.4f}")

    base_acc, base_loss = trainer.test(test_loader, model, int(ckpt.get("epoch", 0)),
                                       device, config)
    # trainer.test already returns a percentage (90.42), not a fraction.
    base_acc = float(base_acc)
    print(f"\nBASELINE  acc {base_acc:.4f}   loss {float(base_loss):.6f}")

    gj = delta_json
    d = json.loads(gj.read_text(encoding="utf-8"))
    keys = np.asarray(d["keys"], dtype=np.int32)              # (n_hold, 3)
    imm = d.get("imm", {})
    keys_imm = np.asarray(imm.get("keys", []), dtype=np.int32)  # (n_imm, 2)
    n_grp = d.get("n_hold_groups", len(keys))
    print(f"\nhold groups {n_grp:,}   imm groups {len(keys_imm):,}   "
          f"mean H {d['mean_H']:.3f}")

    # variant -> (hold vector key, imm vector key)
    variant_src = {
        "worst": ("worst", "worst"),
        "sample_hold": ("by_hold_sum", "by_hold_sum"),
        "sample_total": ("by_total", "by_total"),
        "sample_single": ("by_single", "by_single"),
    }

    npz = RES / "placement_k3_double100pct_cap16_retrained.npz"
    z = np.load(npz)
    ab, hs, assign = z["absorbed"], z["hstar"], z["assign"]
    i_idx, j_idx = np.nonzero(ab)
    n_abs = int(ab.sum())
    d_base = (K * hs[i_idx, j_idx]).astype(np.float64)

    # the connections that are NOT absorbed: their delay comes from the table and
    # is shifted by whatever the immediate packet suffered
    ni_idx, nj_idx = np.nonzero(~ab)
    print(f"placement {n_abs:,} absorbed + {ni_idx.size:,} non-absorbed")

    results = [{"label": "baseline", "acc": base_acc, "loss": float(base_loss),
                "absorbed": n_abs, "connections_with_offset": 0,
                "delta_vs_baseline_pt": 0.0}]

    for v in [x.strip() for x in args.variants.split(",") if x.strip()]:
        if v not in variant_src:
            print(f"  skip unknown variant {v}")
            continue
        hkey, ikey = variant_src[v]

        # ---- hold packets: (source, target_core, d) -> absorbed connections ----
        hvec = np.asarray(d[hkey], dtype=np.int16)
        pair_delta = np.zeros((N, N), dtype=np.int16)
        for (src, core, _dv), delta in zip(keys, hvec):
            if delta and delta > pair_delta[src, core]:
                pair_delta[src, core] = delta
        per_conn_abs = pair_delta[i_idx, assign[j_idx]].astype(np.float64)

        # ---- immediate packets: (source, target_core) -> surviving connections --
        ivec = np.asarray(imm[ikey], dtype=np.int16)
        imm_delta = np.zeros((N, N), dtype=np.int16)
        for (src, core), delta in zip(keys_imm, ivec):
            if delta:
                imm_delta[src, core] = delta
        per_conn_imm = imm_delta[ni_idx, assign[nj_idx]].astype(np.float64)

        d_new = base.clone()
        d_new[i_idx, j_idx] = torch.as_tensor(
            d_base + per_conn_abs, dtype=base.dtype, device=base.device)
        d_new[ni_idx, nj_idx] = torch.as_tensor(
            base[ni_idx, nj_idx].cpu().numpy() + per_conn_imm,
            dtype=base.dtype, device=base.device)

        changed_abs = int((per_conn_abs != 0).sum())
        changed_imm = int((per_conn_imm != 0).sum())

        with torch.no_grad():
            layer.recurrent_delays.copy_(d_new)
        try:
            acc, loss = trainer.test(test_loader, model, int(ckpt.get("epoch", 0)),
                                     device, config)
        finally:
            with torch.no_grad():
                layer.recurrent_delays.copy_(base)

        acc = float(acc)
        row = {
            "label": v,
            "acc": acc,
            "loss": float(loss),
            "absorbed": n_abs,
            "absorbed_with_offset": changed_abs,
            "nonabsorbed_with_offset": changed_imm,
            "connections_with_offset": changed_abs + changed_imm,
            "offset_fraction": (changed_abs + changed_imm) / (i_idx.size + ni_idx.size),
            "delta_vs_baseline_pt": acc - base_acc,
            "max_offset_steps": int(max(per_conn_abs.max() if changed_abs else 0,
                                        per_conn_imm.max() if changed_imm else 0)),
            "mean_offset_absorbed": float(per_conn_abs.mean()),
            "mean_offset_nonabsorbed": float(per_conn_imm.mean()),
        }
        results.append(row)
        print(f"  {v:<13} acc {acc:.4f}  delta {row['delta_vs_baseline_pt']:+.4f} pt  "
              f"abs {changed_abs:>4,} (mean {row['mean_offset_absorbed']:.2f})  "
              f"non-abs {changed_imm:>5,} (mean {row['mean_offset_nonabsorbed']:.2f})  "
              f"max {row['max_offset_steps']}")

    out = {
        "placement": "placement_k3_double100pct_cap16_retrained",
        "note": ("absorbed: d_real = k*hstar + delta_hold (keyed by source, core, d); "
                 "non-absorbed: d_real = d_original + delta_imm (keyed by source, core). "
                 "Both deltas come from the step-level congestion simulation with "
                 "cap=640 flits per router."),
        "baseline_acc": base_acc,
        "baseline_loss": float(base_loss),
        "variants": results,
    }
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nwritten -> {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
