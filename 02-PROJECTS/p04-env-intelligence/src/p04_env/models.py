"""Leak-free NumPy/SciPy baseline regression pipelines, OOF evaluation, and calibration."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import numpy as np
from scipy import linalg

from p04_env.data import EnvironmentalDataset, validate_non_negative_int
from p04_env.splits import (
    SplitFold,
    assert_no_group_leakage,
    assert_no_index_overlap,
    assert_no_temporal_leakage,
)

SUPPORTED_MODELS = ("dummy_mean", "linear", "ridge", "random_forest")


def spawn_pipeline_rngs(
    seed: int, names: tuple[str, ...]
) -> tuple[dict[str, int], dict[str, np.random.Generator]]:
    """Spawn deterministic child seeds and RNGs via numpy.random.SeedSequence."""
    base_seed = validate_non_negative_int("seed", seed)
    if not names:
        raise ValueError("names must be a non-empty tuple")
    parent = np.random.SeedSequence(base_seed)
    children = parent.spawn(len(names))
    child_seeds: dict[str, int] = {}
    rngs: dict[str, np.random.Generator] = {}
    for name, child in zip(names, children, strict=True):
        child_seeds[name] = int(child.generate_state(1, dtype=np.uint64)[0])
        rngs[name] = np.random.default_rng(child)
    return child_seeds, rngs


class MedianImputer:
    """Per-column median imputer fit strictly on training data."""

    def __init__(self) -> None:
        self.statistics_: np.ndarray | None = None

    def fit(self, x: np.ndarray) -> MedianImputer:
        arr = np.asarray(x, dtype=np.float64)
        self.statistics_ = np.nanmedian(arr, axis=0)
        return self

    def transform(self, x: np.ndarray) -> np.ndarray:
        if self.statistics_ is None:
            raise RuntimeError("MedianImputer must be fitted before transform")
        arr = np.array(x, dtype=np.float64, copy=True)
        nan_mask = np.isnan(arr)
        if np.any(nan_mask):
            col_idx = np.where(nan_mask)[1]
            arr[nan_mask] = self.statistics_[col_idx]
        return arr

    def fit_transform(self, x: np.ndarray) -> np.ndarray:
        return self.fit(x).transform(x)


class StandardScaler:
    """Zero-mean unit-variance scaler fit strictly on training data."""

    def __init__(self) -> None:
        self.mean_: np.ndarray | None = None
        self.scale_: np.ndarray | None = None

    def fit(self, x: np.ndarray) -> StandardScaler:
        arr = np.asarray(x, dtype=np.float64)
        self.mean_ = np.mean(arr, axis=0)
        std = np.std(arr, axis=0)
        self.scale_ = np.where(std > 1e-12, std, 1.0)
        return self

    def transform(self, x: np.ndarray) -> np.ndarray:
        if self.mean_ is None or self.scale_ is None:
            raise RuntimeError("StandardScaler must be fitted before transform")
        arr = np.asarray(x, dtype=np.float64)
        return (arr - self.mean_) / self.scale_

    def fit_transform(self, x: np.ndarray) -> np.ndarray:
        return self.fit(x).transform(x)


class DummyMeanRegressor:
    """Constant-mean baseline regressor."""

    def __init__(self) -> None:
        self.mean_: float = 0.0

    def fit(self, x: np.ndarray, y: np.ndarray) -> DummyMeanRegressor:
        del x
        self.mean_ = float(np.mean(y))
        return self

    def predict(self, x: np.ndarray) -> np.ndarray:
        return np.full(x.shape[0], self.mean_, dtype=np.float64)


class LinearRegressor:
    """Ordinary least-squares linear regression via scipy.linalg.lstsq."""

    def __init__(self) -> None:
        self.coef_: np.ndarray | None = None
        self.intercept_: float = 0.0

    def fit(self, x: np.ndarray, y: np.ndarray) -> LinearRegressor:
        x_mean = np.mean(x, axis=0)
        y_mean = float(np.mean(y))
        coef, *_ = linalg.lstsq(x - x_mean, y - y_mean)
        self.coef_ = np.asarray(coef, dtype=np.float64)
        self.intercept_ = y_mean - float(x_mean @ self.coef_)
        return self

    def predict(self, x: np.ndarray) -> np.ndarray:
        if self.coef_ is None:
            raise RuntimeError("LinearRegressor must be fitted before predict")
        return x @ self.coef_ + self.intercept_


class RidgeRegressor:
    """L2-regularized linear regression via scipy.linalg.solve."""

    def __init__(self, alpha: float = 1.0) -> None:
        self.alpha = float(alpha)
        self.coef_: np.ndarray | None = None
        self.intercept_: float = 0.0

    def fit(self, x: np.ndarray, y: np.ndarray) -> RidgeRegressor:
        x_mean = np.mean(x, axis=0)
        y_mean = float(np.mean(y))
        xc = x - x_mean
        yc = y - y_mean
        gram = xc.T @ xc + self.alpha * np.eye(xc.shape[1], dtype=np.float64)
        self.coef_ = np.asarray(
            linalg.solve(gram, xc.T @ yc, assume_a="pos"), dtype=np.float64
        )
        self.intercept_ = y_mean - float(x_mean @ self.coef_)
        return self

    def predict(self, x: np.ndarray) -> np.ndarray:
        if self.coef_ is None:
            raise RuntimeError("RidgeRegressor must be fitted before predict")
        return x @ self.coef_ + self.intercept_


@dataclass
class _TreeNode:
    feature_idx: int | None = None
    threshold: float = 0.0
    left: _TreeNode | None = None
    right: _TreeNode | None = None
    value: float = 0.0


class _CARTRegressor:
    """Pure NumPy CART regression tree with feature subsampling."""

    def __init__(
        self,
        max_depth: int = 6,
        min_samples_leaf: int = 4,
        max_features: int | None = None,
    ) -> None:
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.root_: _TreeNode | None = None
        self.importance_gains_: np.ndarray | None = None

    def fit(
        self, x: np.ndarray, y: np.ndarray, rng: np.random.Generator
    ) -> _CARTRegressor:
        n_features = x.shape[1]
        self.importance_gains_ = np.zeros(n_features, dtype=np.float64)
        self.root_ = self._build(x, y, depth=0, rng=rng)
        return self

    def _build(
        self, x: np.ndarray, y: np.ndarray, depth: int, rng: np.random.Generator
    ) -> _TreeNode:
        n_samples, n_features = x.shape
        node_val = float(np.mean(y))
        if (
            depth >= self.max_depth
            or n_samples < 2 * self.min_samples_leaf
            or float(np.var(y)) <= 1e-12
        ):
            return _TreeNode(value=node_val)

        m_try = n_features if self.max_features is None else min(n_features, self.max_features)
        feat_candidates = rng.choice(n_features, size=m_try, replace=False)

        best_gain = 0.0
        best_feat: int | None = None
        best_thresh = 0.0
        parent_sse = float(np.sum((y - node_val) ** 2))

        for feat in feat_candidates:
            col = x[:, feat]
            order = np.argsort(col, kind="mergesort")
            x_sorted = col[order]
            y_sorted = y[order]

            prefix_sum = np.cumsum(y_sorted)
            prefix_sq = np.cumsum(y_sorted * y_sorted)
            total_sum = prefix_sum[-1]
            total_sq = prefix_sq[-1]

            lo = self.min_samples_leaf
            hi = n_samples - self.min_samples_leaf
            if lo > hi:
                continue

            # Candidate split positions i in [lo, hi] (left has i items, right has n-i items)
            idx = np.arange(lo, hi + 1)
            valid = x_sorted[idx - 1] < x_sorted[idx] - 1e-12
            if not np.any(valid):
                continue

            idx = idx[valid]
            left_n = idx.astype(np.float64)
            right_n = (n_samples - idx).astype(np.float64)
            left_sum = prefix_sum[idx - 1]
            left_sq = prefix_sq[idx - 1]
            right_sum = total_sum - left_sum
            right_sq = total_sq - left_sq

            left_sse = left_sq - (left_sum * left_sum) / left_n
            right_sse = right_sq - (right_sum * right_sum) / right_n
            gains = parent_sse - (left_sse + right_sse)

            best_pos = int(np.argmax(gains))
            gain = float(gains[best_pos])
            if gain > best_gain:
                best_gain = gain
                best_feat = int(feat)
                split_i = int(idx[best_pos])
                best_thresh = 0.5 * float(x_sorted[split_i - 1] + x_sorted[split_i])

        if best_feat is None or best_gain <= 1e-12:
            return _TreeNode(value=node_val)

        if self.importance_gains_ is not None:
            self.importance_gains_[best_feat] += best_gain

        left_mask = x[:, best_feat] <= best_thresh
        return _TreeNode(
            feature_idx=best_feat,
            threshold=best_thresh,
            left=self._build(x[left_mask], y[left_mask], depth + 1, rng),
            right=self._build(x[~left_mask], y[~left_mask], depth + 1, rng),
            value=node_val,
        )

    def _predict_row(self, row: np.ndarray) -> float:
        node = self.root_
        while node is not None and node.feature_idx is not None:
            if row[node.feature_idx] <= node.threshold:
                node = node.left
            else:
                node = node.right
        return 0.0 if node is None else node.value

    def predict(self, x: np.ndarray) -> np.ndarray:
        return np.array([self._predict_row(row) for row in x], dtype=np.float64)


class RandomForestRegressor:
    """Pure NumPy bootstrap-aggregated CART ensemble regressor."""

    def __init__(
        self,
        n_estimators: int = 25,
        max_depth: int = 6,
        min_samples_leaf: int = 4,
        random_state: int | None = None,
    ) -> None:
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.random_state = random_state
        self.trees_: list[_CARTRegressor] = []
        self.feature_importances_: np.ndarray | None = None

    def fit(self, x: np.ndarray, y: np.ndarray) -> RandomForestRegressor:
        n_samples, n_features = x.shape
        m_try = max(1, int(round(math.sqrt(n_features))))
        seed = 0 if self.random_state is None else int(self.random_state)
        children = np.random.SeedSequence(seed).spawn(self.n_estimators)

        self.trees_ = []
        total_gains = np.zeros(n_features, dtype=np.float64)
        for child in children:
            rng = np.random.default_rng(child)
            boot_idx = rng.integers(0, n_samples, size=n_samples)
            tree = _CARTRegressor(
                max_depth=self.max_depth,
                min_samples_leaf=self.min_samples_leaf,
                max_features=m_try,
            ).fit(x[boot_idx], y[boot_idx], rng=rng)
            self.trees_.append(tree)
            if tree.importance_gains_ is not None:
                total_gains += tree.importance_gains_

        gain_sum = float(np.sum(total_gains))
        self.feature_importances_ = (
            total_gains / gain_sum if gain_sum > 0.0 else total_gains
        )
        return self

    def predict(self, x: np.ndarray) -> np.ndarray:
        preds = np.vstack([tree.predict(x) for tree in self.trees_])
        return np.mean(preds, axis=0)


class LeakFreePipeline:
    """Per-fold preprocessing + regression estimator pipeline."""

    def __init__(self, model_name: str, random_state: int | None = None) -> None:
        self.model_name = model_name
        self.random_state = random_state
        if model_name == "dummy_mean":
            estimator: Any = DummyMeanRegressor()
        elif model_name == "linear":
            estimator = LinearRegressor()
        elif model_name == "ridge":
            estimator = RidgeRegressor(alpha=1.0)
        elif model_name == "random_forest":
            estimator = RandomForestRegressor(
                n_estimators=25,
                max_depth=6,
                min_samples_leaf=4,
                random_state=random_state,
            )
        else:
            raise ValueError(
                f"Unsupported model_name {model_name!r}; expected one of {SUPPORTED_MODELS}"
            )

        self.named_steps: dict[str, Any] = {
            "imputer": MedianImputer(),
            "scaler": StandardScaler(),
            "model": estimator,
        }

    def fresh_clone(self) -> LeakFreePipeline:
        return LeakFreePipeline(self.model_name, random_state=self.random_state)

    def fit(self, x: np.ndarray, y: np.ndarray) -> LeakFreePipeline:
        x_imp = self.named_steps["imputer"].fit_transform(x)
        x_scaled = self.named_steps["scaler"].fit_transform(x_imp)
        self.named_steps["model"].fit(x_scaled, y)
        return self

    def predict(self, x: np.ndarray) -> np.ndarray:
        x_imp = self.named_steps["imputer"].transform(x)
        x_scaled = self.named_steps["scaler"].transform(x_imp)
        return self.named_steps["model"].predict(x_scaled)


def build_leak_free_pipeline(
    model_name: str, random_state: int | None = None
) -> LeakFreePipeline:
    """Create an unfitted preprocessing + estimator pipeline for per-fold fitting."""
    return LeakFreePipeline(model_name, random_state=random_state)


def compute_regression_metrics(
    y_true: np.ndarray, y_pred: np.ndarray
) -> dict[str, float]:
    """Compute finite regression error and goodness-of-fit metrics."""
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    if yt.shape != yp.shape or yt.size == 0:
        raise ValueError("y_true and y_pred must be non-empty arrays of identical shape")
    err = yp - yt
    abs_err = np.abs(err)
    mse = float(np.mean(err * err))
    rmse = math.sqrt(mse)
    mae = float(np.mean(abs_err))
    bias = float(np.mean(err))
    max_abs = float(np.max(abs_err))
    ss_res = float(np.sum(err * err))
    ss_tot = float(np.sum((yt - np.mean(yt)) ** 2))
    r2 = 0.0 if ss_tot <= 1e-15 else 1.0 - (ss_res / ss_tot)
    return {
        "mae": mae,
        "rmse": rmse,
        "r2": float(r2),
        "bias": bias,
        "max_abs_error": max_abs,
    }


def _verify_fold_leakage(dataset: EnvironmentalDataset, fold: SplitFold) -> None:
    if fold.split_strategy == "group_kfold":
        assert_no_group_leakage(dataset.groups, fold.train_idx, fold.test_idx)
    elif fold.split_strategy == "temporal_forward":
        assert_no_temporal_leakage(dataset.timestamps, fold.train_idx, fold.test_idx)
    else:
        assert_no_index_overlap(fold.train_idx, fold.test_idx)


def _split_conformal_halfwidth(
    pipeline: LeakFreePipeline,
    x_train: np.ndarray,
    y_train: np.ndarray,
    alpha: float = 0.10,
) -> float:
    """Compute leak-free split-conformal half-width strictly inside training fold."""
    n = x_train.shape[0]
    n_fit = max(10, int(0.8 * n))
    cal_pipe = pipeline.fresh_clone()
    if n - n_fit < 5:
        cal_pipe.fit(x_train, y_train)
        resid = np.abs(y_train - cal_pipe.predict(x_train))
    else:
        cal_pipe.fit(x_train[:n_fit], y_train[:n_fit])
        resid = np.abs(y_train[n_fit:] - cal_pipe.predict(x_train[n_fit:]))
    q_level = min(1.0, (1.0 - alpha) * (1.0 + 1.0 / max(resid.size, 1)))
    return float(np.quantile(resid, q_level))


@dataclass(frozen=True)
class ModelCVResult:
    """Aggregated out-of-fold CV metrics, calibration, and fitted fold pipelines."""

    model_name: str
    split_strategy: str
    n_folds: int
    oof_metrics: dict[str, float]
    fold_metrics: list[dict[str, Any]]
    calibration: dict[str, float]
    fitted_pipelines: list[LeakFreePipeline]

    def to_summary_dict(self) -> dict[str, Any]:
        """Serialize OOF results to native Python JSON-safe dict."""
        return {
            "model_name": self.model_name,
            "split_strategy": self.split_strategy,
            "n_folds": int(self.n_folds),
            "oof_metrics": {k: float(v) for k, v in self.oof_metrics.items()},
            "calibration_90pct": {k: float(v) for k, v in self.calibration.items()},
            "fold_metrics": self.fold_metrics,
        }


def evaluate_oof_cv(
    dataset: EnvironmentalDataset,
    folds: list[SplitFold],
    model_name: str,
    random_state: int | None = None,
) -> ModelCVResult:
    """Fit pipelines strictly per-fold and aggregate pooled OOF metrics."""
    if not folds:
        raise ValueError("folds must be non-empty")

    oof_true: list[np.ndarray] = []
    oof_pred: list[np.ndarray] = []
    covered_flags: list[np.ndarray] = []
    half_widths: list[float] = []
    fold_rows: list[dict[str, Any]] = []
    fitted_pipes: list[LeakFreePipeline] = []

    for fold in folds:
        _verify_fold_leakage(dataset, fold)

        x_train = dataset.features[fold.train_idx]
        y_train = dataset.target[fold.train_idx]
        x_test = dataset.features[fold.test_idx]
        y_test = dataset.target[fold.test_idx]

        fold_seed = None if random_state is None else int(random_state) + fold.fold_id
        pipe = build_leak_free_pipeline(model_name, random_state=fold_seed)
        half_w = _split_conformal_halfwidth(pipe, x_train, y_train, alpha=0.10)
        pipe.fit(x_train, y_train)
        preds = pipe.predict(x_test)

        metrics = compute_regression_metrics(y_test, preds)
        cov = np.abs(y_test - preds) <= half_w

        oof_true.append(y_test)
        oof_pred.append(preds)
        covered_flags.append(cov)
        half_widths.append(half_w)
        fitted_pipes.append(pipe)

        fold_rows.append(
            {
                "fold_id": int(fold.fold_id),
                "n_train": int(fold.train_idx.size),
                "n_test": int(fold.test_idx.size),
                **metrics,
                "conformal_90_halfwidth": float(half_w),
                "conformal_90_coverage": float(np.mean(cov)),
            }
        )

    pooled_true = np.concatenate(oof_true)
    pooled_pred = np.concatenate(oof_pred)
    pooled_cov = np.concatenate(covered_flags)

    return ModelCVResult(
        model_name=model_name,
        split_strategy=folds[0].split_strategy,
        n_folds=len(folds),
        oof_metrics=compute_regression_metrics(pooled_true, pooled_pred),
        fold_metrics=fold_rows,
        calibration={
            "target_coverage": 0.90,
            "empirical_coverage": float(np.mean(pooled_cov)),
            "mean_halfwidth": float(np.mean(half_widths)),
        },
        fitted_pipelines=fitted_pipes,
    )
