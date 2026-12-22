"""Leak-free group and temporal cross-validation splitters with runtime guards."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from p04_env.data import EnvironmentalDataset, validate_positive_int


@dataclass(frozen=True)
class SplitFold:
    """Single train/test split fold with explicit strategy metadata."""

    fold_id: int
    train_idx: np.ndarray
    test_idx: np.ndarray
    split_strategy: str


def assert_no_index_overlap(train_idx: np.ndarray, test_idx: np.ndarray) -> None:
    """Assert train and test row indices are non-empty and strictly disjoint."""
    if train_idx.size == 0 or test_idx.size == 0:
        raise ValueError("Both train_idx and test_idx must be non-empty")
    overlap = np.intersect1d(train_idx, test_idx)
    if overlap.size > 0:
        raise ValueError(f"Index leakage detected: {overlap.size} overlapping rows")


def assert_no_group_leakage(
    groups: np.ndarray, train_idx: np.ndarray, test_idx: np.ndarray
) -> None:
    """Assert zero group/station overlap between train and test folds."""
    assert_no_index_overlap(train_idx, test_idx)
    train_groups = set(groups[train_idx].tolist())
    test_groups = set(groups[test_idx].tolist())
    shared = train_groups & test_groups
    if shared:
        raise ValueError(f"Group leakage detected across stations: {sorted(shared)}")


def assert_no_temporal_leakage(
    timestamps: np.ndarray, train_idx: np.ndarray, test_idx: np.ndarray
) -> None:
    """Assert strictly causal split: max(train_timestamps) < min(test_timestamps)."""
    assert_no_index_overlap(train_idx, test_idx)
    max_train_t = int(np.max(timestamps[train_idx]))
    min_test_t = int(np.min(timestamps[test_idx]))
    if max_train_t >= min_test_t:
        raise ValueError(
            f"Temporal leakage detected: max_train_t={max_train_t} >= min_test_t={min_test_t}"
        )


def group_kfold_splits(
    dataset: EnvironmentalDataset, n_splits: int = 4
) -> list[SplitFold]:
    """Deterministic group K-fold splits partitioned by sorted station IDs."""
    k = validate_positive_int("n_splits", n_splits)
    if k < 2:
        raise ValueError(f"n_splits must be >= 2, got {k}")
    unique_groups = sorted(set(dataset.groups.tolist()))
    if len(unique_groups) < k:
        raise ValueError(
            f"Number of unique groups ({len(unique_groups)}) must be >= n_splits ({k})"
        )

    group_buckets: list[set[str]] = [set() for _ in range(k)]
    for idx, grp in enumerate(unique_groups):
        group_buckets[idx % k].add(grp)

    folds: list[SplitFold] = []
    all_idx = np.arange(dataset.n_samples, dtype=np.int64)
    for fold_id, test_grp_set in enumerate(group_buckets):
        test_mask = np.array([g in test_grp_set for g in dataset.groups], dtype=bool)
        test_idx = all_idx[test_mask]
        train_idx = all_idx[~test_mask]
        assert_no_group_leakage(dataset.groups, train_idx, test_idx)
        folds.append(
            SplitFold(
                fold_id=fold_id,
                train_idx=train_idx,
                test_idx=test_idx,
                split_strategy="group_kfold",
            )
        )
    return folds


def temporal_forward_splits(
    dataset: EnvironmentalDataset, n_splits: int = 4
) -> list[SplitFold]:
    """Expanding-window forward temporal splits guaranteeing max(train_t) < min(test_t)."""
    k = validate_positive_int("n_splits", n_splits)
    if k < 2:
        raise ValueError(f"n_splits must be >= 2, got {k}")
    unique_times = np.sort(np.unique(dataset.timestamps))
    if unique_times.size < k + 1:
        raise ValueError(
            f"Need at least n_splits + 1 ({k + 1}) unique timestamps, got {unique_times.size}"
        )

    chunks = np.array_split(unique_times, k + 1)
    folds: list[SplitFold] = []
    for fold_id in range(k):
        train_times = set(np.concatenate(chunks[: fold_id + 1]).tolist())
        test_times = set(chunks[fold_id + 1].tolist())
        train_idx = np.flatnonzero(
            np.array([int(t) in train_times for t in dataset.timestamps], dtype=bool)
        )
        test_idx = np.flatnonzero(
            np.array([int(t) in test_times for t in dataset.timestamps], dtype=bool)
        )
        assert_no_temporal_leakage(dataset.timestamps, train_idx, test_idx)
        folds.append(
            SplitFold(
                fold_id=fold_id,
                train_idx=train_idx,
                test_idx=test_idx,
                split_strategy="temporal_forward",
            )
        )
    return folds
