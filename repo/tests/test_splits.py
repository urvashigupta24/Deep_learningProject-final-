import numpy as np
from src.splits import stratified_holdout, stratified_subset, make_all_splits

LABELS = np.repeat(np.arange(37), 100)  # 3,700 images, 100 per class


def test_holdout_disjoint_and_complete():
    tr, va = stratified_holdout(LABELS)
    assert set(tr).isdisjoint(va)
    assert len(tr) + len(va) == len(LABELS)
    assert set(LABELS[va]) == set(range(37)) and set(LABELS[tr]) == set(range(37))


def test_subsets_inside_pool_and_stratified():
    tr, va = stratified_holdout(LABELS)
    for frac in (0.1, 0.25, 1.0):
        s = stratified_subset(LABELS, tr, frac, seed=0)
        assert set(s) <= set(tr) and set(s).isdisjoint(va)
        counts = np.bincount(LABELS[s], minlength=37)
        assert counts.min() >= 1
        assert abs(len(s) - frac * len(tr)) <= 37


def test_deterministic_and_seed_dependent():
    tr, _ = stratified_holdout(LABELS)
    a = stratified_subset(LABELS, tr, 0.1, seed=0)
    assert a == stratified_subset(LABELS, tr, 0.1, seed=0)
    assert a != stratified_subset(LABELS, tr, 0.1, seed=1)


def test_make_all_splits_keys():
    s = make_all_splits(LABELS, [0, 1, 2], [0.1, 0.25, 1.0])
    assert len(s["subsets"]) == 9
    assert set(s["train_pool"]).isdisjoint(s["val"])
