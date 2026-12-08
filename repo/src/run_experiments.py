"""Run the full grid: method x fraction x config x seed. Resumable: finished
runs (one JSON each) are skipped, so a Colab disconnect only costs the run in flight."""
import argparse
import json
import os
import time
import torch

from . import config as C
from .common import get_device, pretrained_enabled
from .data import load_cache
from .finetune import train_finetune
from .probe import extract_features, train_probe
from .splits import make_all_splits, save_splits, subset_key


def result_path(results_dir, method, fraction, cfg_id, seed):
    d = os.path.join(results_dir, method, f"f{fraction}")
    os.makedirs(d, exist_ok=True)
    return os.path.join(d, f"cfg{cfg_id:02d}_seed{seed}.json")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--method", choices=["probe", "finetune", "all"], default="all")
    p.add_argument("--fractions", type=float, nargs="+", default=C.FRACTIONS)
    p.add_argument("--seeds", type=int, nargs="+", default=C.SEEDS)
    p.add_argument("--n_configs", type=int, default=C.N_CONFIGS)
    p.add_argument("--epochs", type=int, default=C.FT_EPOCHS)
    p.add_argument("--probe_steps", type=int, default=C.PROBE_STEPS)
    p.add_argument("--data_root", default="data")
    p.add_argument("--cache_dir", default="cache")
    p.add_argument("--results_dir", default="results")
    p.add_argument("--splits_dir", default="splits")
    p.add_argument("--smoke", action="store_true",
                   help="tiny run to check the pipeline end to end (writes to results_smoke)")
    a = p.parse_args()
    if a.smoke:
        a.fractions, a.seeds, a.n_configs = [0.1], [0], 2
        a.epochs, a.probe_steps = 2, 50
        a.results_dir = "results_smoke"

    device = get_device()
    print(f"device={device} pretrained={pretrained_enabled()}")
    os.makedirs(a.splits_dir, exist_ok=True)
    meta_path = os.path.join(a.splits_dir, "meta.json")
    data = load_cache(a.data_root, a.cache_dir, meta_path)

    labels_tv_cpu = data["trainval"]["labels"]
    splits = make_all_splits(labels_tv_cpu.numpy(), a.seeds, a.fractions)
    save_splits(splits, os.path.join(a.splits_dir, "splits.json"))
    print(f"train pool={len(splits['train_pool'])} val={len(splits['val'])} "
          f"test={len(data['test']['labels'])}")

    # Keep the uint8 image cache on the GPU (about 1.5 GB) to avoid host->device copies.
    images_tv = data["trainval"]["images"].to(device)
    images_te = data["test"]["images"].to(device)
    labels_tv, labels_te = labels_tv_cpu.to(device), data["test"]["labels"].to(device)
    va_idx = splits["val"]

    methods = ["probe", "finetune"] if a.method == "all" else [a.method]
    if "probe" in methods:
        tag = "pt" if pretrained_enabled() else "rand"
        fpath = os.path.join(a.cache_dir, f"features_{tag}.pt")
        if os.path.exists(fpath):
            feats = torch.load(fpath)
        else:
            feats = {"trainval": extract_features(images_tv, device),
                     "test": extract_features(images_te, device)}
            torch.save(feats, fpath)

    for method in methods:
        cfgs = C.sample_configs(method, a.n_configs)
        for frac in a.fractions:
            for cid, cfg in enumerate(cfgs):
                for seed in a.seeds:
                    path = result_path(a.results_dir, method, frac, cid, seed)
                    if os.path.exists(path):
                        continue
                    tr_idx = splits["subsets"][subset_key(frac, seed)]
                    if method == "probe":
                        r = train_probe(
                            feats["trainval"][tr_idx], labels_tv_cpu[tr_idx],
                            feats["trainval"][va_idx], labels_tv_cpu[va_idx],
                            feats["test"], data["test"]["labels"],
                            cfg, seed, device, a.probe_steps)
                    else:
                        r = train_finetune(
                            images_tv, labels_tv, images_te, labels_te,
                            tr_idx, va_idx, cfg, seed, device,
                            a.epochs, C.BATCH_SIZE)
                    r.update(method=method, fraction=frac, cfg_id=cid, seed=seed,
                             lr=cfg["lr"], wd=cfg["wd"], n_train=len(tr_idx))
                    with open(path, "w") as f:
                        json.dump(r, f)
                    print(f"{method} f={frac} cfg={cid} seed={seed} "
                          f"val={r['val_acc']:.3f} test={r['test_acc']:.3f} "
                          f"({r['seconds']:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
