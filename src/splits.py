"""Stratified train/validation hold-out and per-seed training subsets.

Pure numpy (no torch) so it can be unit-tested anywhere. All indices refer to
positions in the Oxford-IIIT Pet `trainval` split. The test split is never
touched here.
"""
import json
import numpy as np

SPLIT_SEED = 0  # the train/val hold-out is fixed across all seeds and methods


def stratified_holdout(labels, val_frac=0.2, seed=SPLIT_SEED):
    """Split indices into (train_pool, val), stratified by class."""
    labels = np.asarray(labels)
    rng = np.random.RandomState(seed)
    train, val = [], []
    for c in np.unique(labels):
        idx = np.where(labels == c)[0]
        rng.shuffle(idx)
        n_val = int(round(val_frac * len(idx)))
        val.extend(idx[:n_val].tolist())
        train.extend(idx[n_val:].tolist())
    return sorted(train), sorted(val)


def stratified_subset(labels, pool_idx, fraction, seed):
    """Draw `fraction` of the pool per class (at least 1 image per class)."""
    labels = np.asarray(labels)
    pool_idx = np.asarray(pool_idx)
    if fraction >= 1.0:
        return sorted(pool_idx.tolist())
    rng = np.random.RandomState(1000 * seed + int(round(fraction * 100)))
    out = []
    for c in np.unique(labels[pool_idx]):
        idx = pool_idx[labels[pool_idx] == c]
        k = max(1, int(round(fraction * len(idx))))
        out.extend(rng.choice(idx, size=k, replace=False).tolist())
    return sorted(out)


def subset_key(fraction, seed):
    return f"{fraction}_{seed}"


def make_all_splits(labels, seeds, fractions, val_frac=0.2):
    train_pool, val = stratified_holdout(labels, val_frac)
    subsets = {
        subset_key(f, s): stratified_subset(labels, train_pool, f, s)
        for f in fractions
        for s in seeds
    }
    return {"train_pool": train_pool, "val": val, "subsets": subsets}


def save_splits(splits, path):
    with open(path, "w") as f:
        json.dump(splits, f)


def load_splits(path):
    with open(path) as f:
        return json.load(f)
