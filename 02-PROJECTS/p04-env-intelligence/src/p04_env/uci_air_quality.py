"""UCI Air Quality (ID 360) ingestion, imbalance handling, RF tuning, and SHAP/LIME XAI."""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from datetime import datetime
import json
import math
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import linalg

from p04_env.data import validate_non_negative_int
from p04_env.models import MedianImputer

_UCI_SENSOR_FEATURES: tuple[str, ...] = (
    "PT08.S1(CO)",
    "C6H6(GT)",
    "PT08.S2(NMHC)",
    "NOx(GT)",
    "PT08.S3(NOx)",
    "NO2(GT)",
    "PT08.S4(NO2)",
    "PT08.S5(O3)",
    "T",
    "RH",
    "AH",
)
_TIME_FEATURES: tuple[str, ...] = ("hour", "month", "season", "is_weekend")
_ANNOTATION_BOX = {
    "boxstyle": "round,pad=0.35",
    "facecolor": "white",
    "edgecolor": "#94a3b8",
    "alpha": 0.92,
}


@dataclass(frozen=True)
class UCIAirQualityDataset:
    """Cleaned UCI Air Quality (ID 360) classification dataset in chronological order."""

    features: np.ndarray
    target: np.ndarray
    co_values: np.ndarray
    timestamps_iso: tuple[str, ...]
    feature_names: tuple[str, ...]
    raw_row_count: int
    dropped_missing_target_rows: int
    raw_missing_counts: dict[str, int]
    dropped_columns: tuple[str, ...]
    target_threshold: float

    @property
    def n_samples(self) -> int:
        return int(self.features.shape[0])

    @property
    def n_features(self) -> int:
        return int(self.features.shape[1])


def _parse_uci_float(raw: str) -> float:
    text = raw.strip().replace(",", ".")
    if not text:
        return math.nan
    val = float(text)
    if math.isclose(val, -200.0, abs_tol=1e-9) or not math.isfinite(val):
        return math.nan
    return val


def _month_to_season(month: int) -> int:
    # 0=Winter(DJF), 1=Spring(MAM), 2=Summer(JJA), 3=Autumn(SON)
    if month in (12, 1, 2):
        return 0
    if month in (3, 4, 5):
        return 1
    if month in (6, 7, 8):
        return 2
    return 3


def load_uci_air_quality(
    csv_path: Path, co_threshold: float = 3.0
) -> UCIAirQualityDataset:
    """Load and parse UCI Air Quality ID 360 CSV with -200 sentinel -> NaN handling."""
    src = Path(csv_path)
    if not src.is_file():
        raise FileNotFoundError(f"UCI Air Quality CSV not found: {src}")

    with src.open("r", encoding="utf-8", errors="replace", newline="") as handle:
        reader = csv.reader(handle, delimiter=";")
        header = [col.strip() for col in next(reader)]
        while header and header[-1] == "":
            header.pop()

        col_idx = {name: i for i, name in enumerate(header)}
        required = {"Date", "Time", "CO(GT)", *_UCI_SENSOR_FEATURES}
        missing_cols = sorted(required - set(col_idx))
        if missing_cols:
            raise ValueError(f"UCI CSV missing required columns: {missing_cols}")

        raw_rows = 0
        dropped_target = 0
        raw_missing_counts: dict[str, int] = {
            c: 0 for c in ("CO(GT)", "NMHC(GT)", *_UCI_SENSOR_FEATURES)
        }
        feat_rows: list[list[float]] = []
        target_vals: list[int] = []
        co_vals: list[float] = []
        ts_list: list[str] = []

        for row in reader:
            if not row or all(cell.strip() == "" for cell in row):
                continue
            date_s = row[col_idx["Date"]].strip()
            time_s = row[col_idx["Time"]].strip()
            if not date_s or not time_s:
                continue
            raw_rows += 1

            dt = datetime.strptime(f"{date_s} {time_s}", "%d/%m/%Y %H.%M.%S")
            if "NMHC(GT)" in col_idx and math.isnan(_parse_uci_float(row[col_idx["NMHC(GT)"]])):
                raw_missing_counts["NMHC(GT)"] += 1

            co_val = _parse_uci_float(row[col_idx["CO(GT)"]])
            if math.isnan(co_val):
                raw_missing_counts["CO(GT)"] += 1
                dropped_target += 1
                continue

            sensor_vals: list[float] = []
            for col in _UCI_SENSOR_FEATURES:
                v = _parse_uci_float(row[col_idx[col]])
                if math.isnan(v):
                    raw_missing_counts[col] += 1
                sensor_vals.append(v)

            hour = float(dt.hour)
            month = float(dt.month)
            season = float(_month_to_season(dt.month))
            is_weekend = 1.0 if dt.weekday() >= 5 else 0.0

            feat_rows.append([*sensor_vals, hour, month, season, is_weekend])
            co_vals.append(co_val)
            target_vals.append(1 if co_val >= co_threshold else 0)
            ts_list.append(dt.isoformat())

    if not feat_rows:
        raise ValueError("No valid rows with non-missing CO(GT) found in UCI CSV")

    return UCIAirQualityDataset(
        features=np.asarray(feat_rows, dtype=np.float64),
        target=np.asarray(target_vals, dtype=np.int64),
        co_values=np.asarray(co_vals, dtype=np.float64),
        timestamps_iso=tuple(ts_list),
        feature_names=(*_UCI_SENSOR_FEATURES, *_TIME_FEATURES),
        raw_row_count=raw_rows,
        dropped_missing_target_rows=dropped_target,
        raw_missing_counts=raw_missing_counts,
        dropped_columns=("NMHC(GT)",),
        target_threshold=float(co_threshold),
    )


@dataclass
class _ClfTreeNode:
    feature_idx: int | None = None
    threshold: float = 0.0
    left: _ClfTreeNode | None = None
    right: _ClfTreeNode | None = None
    prob_pos: float = 0.0


class _CARTClassifier:
    """Pure NumPy Gini-impurity binary CART decision tree."""

    def __init__(
        self,
        max_depth: int = 6,
        min_samples_leaf: int = 10,
        max_features: int | None = None,
    ) -> None:
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.root_: _ClfTreeNode | None = None

    def fit(self, x: np.ndarray, y: np.ndarray, rng: np.random.Generator) -> _CARTClassifier:
        self.root_ = self._build(x, y, depth=0, rng=rng)
        return self

    def _build(
        self, x: np.ndarray, y: np.ndarray, depth: int, rng: np.random.Generator
    ) -> _ClfTreeNode:
        n_samples, n_features = x.shape
        pos_rate = float(np.mean(y))
        if (
            depth >= self.max_depth
            or n_samples < 2 * self.min_samples_leaf
            or pos_rate <= 0.0
            or pos_rate >= 1.0
        ):
            return _ClfTreeNode(prob_pos=pos_rate)

        parent_gini = 1.0 - (pos_rate * pos_rate + (1.0 - pos_rate) ** 2)
        m_try = n_features if self.max_features is None else min(n_features, self.max_features)
        feat_candidates = rng.choice(n_features, size=m_try, replace=False)

        best_gain = 0.0
        best_feat: int | None = None
        best_thresh = 0.0
        total_pos = float(np.sum(y))

        for feat in feat_candidates:
            col = x[:, feat]
            order = np.argsort(col, kind="mergesort")
            x_sorted = col[order]
            y_sorted = y[order]
            prefix_pos = np.cumsum(y_sorted)

            lo = self.min_samples_leaf
            hi = n_samples - self.min_samples_leaf
            if lo > hi:
                continue

            idx = np.arange(lo, hi + 1)
            valid = x_sorted[idx - 1] < x_sorted[idx] - 1e-12
            if not np.any(valid):
                continue

            idx = idx[valid]
            left_n = idx.astype(np.float64)
            right_n = (n_samples - idx).astype(np.float64)
            left_p = prefix_pos[idx - 1] / left_n
            right_p = (total_pos - prefix_pos[idx - 1]) / right_n

            left_gini = 1.0 - (left_p * left_p + (1.0 - left_p) ** 2)
            right_gini = 1.0 - (right_p * right_p + (1.0 - right_p) ** 2)
            weighted_gini = (left_n * left_gini + right_n * right_gini) / n_samples
            gains = parent_gini - weighted_gini

            best_pos = int(np.argmax(gains))
            gain = float(gains[best_pos])
            if gain > best_gain:
                best_gain = gain
                best_feat = int(feat)
                split_i = int(idx[best_pos])
                best_thresh = 0.5 * float(x_sorted[split_i - 1] + x_sorted[split_i])

        if best_feat is None or best_gain <= 1e-12:
            return _ClfTreeNode(prob_pos=pos_rate)

        left_mask = x[:, best_feat] <= best_thresh
        return _ClfTreeNode(
            feature_idx=best_feat,
            threshold=best_thresh,
            left=self._build(x[left_mask], y[left_mask], depth + 1, rng),
            right=self._build(x[~left_mask], y[~left_mask], depth + 1, rng),
            prob_pos=pos_rate,
        )

    def _predict_row(self, row: np.ndarray) -> float:
        node = self.root_
        while node is not None and node.feature_idx is not None:
            if row[node.feature_idx] <= node.threshold:
                node = node.left
            else:
                node = node.right
        return 0.0 if node is None else node.prob_pos

    def predict_proba_pos(self, x: np.ndarray) -> np.ndarray:
        return np.array([self._predict_row(row) for row in x], dtype=np.float64)


class PureNumpyRandomForestClassifier:
    """Pure NumPy Random Forest binary classifier (used while sklearn DLL is blocked)."""

    def __init__(
        self,
        n_estimators: int = 25,
        max_depth: int = 6,
        min_samples_leaf: int = 10,
        seed: int = 42,
    ) -> None:
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.seed = seed
        self.trees_: list[_CARTClassifier] = []

    def fit(self, x: np.ndarray, y: np.ndarray) -> PureNumpyRandomForestClassifier:
        n_samples, n_features = x.shape
        m_try = max(1, int(round(math.sqrt(n_features))))
        children = np.random.SeedSequence(self.seed).spawn(self.n_estimators)
        self.trees_ = []
        for child in children:
            rng = np.random.default_rng(child)
            boot_idx = rng.integers(0, n_samples, size=n_samples)
            tree = _CARTClassifier(
                max_depth=self.max_depth,
                min_samples_leaf=self.min_samples_leaf,
                max_features=m_try,
            ).fit(x[boot_idx], y[boot_idx], rng=rng)
            self.trees_.append(tree)
        return self

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        probs = np.mean(
            np.vstack([tree.predict_proba_pos(x) for tree in self.trees_]),
            axis=0,
        )
        return np.column_stack([1.0 - probs, probs])


def compute_classification_metrics(
    y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5
) -> dict[str, Any]:
    """Compute F1, precision, recall, accuracy, ROC-AUC, and 2x2 confusion matrix."""
    yt = np.asarray(y_true, dtype=np.int64)
    yp = np.asarray(y_prob, dtype=np.float64)
    y_pred = (yp >= threshold).astype(np.int64)

    tp = int(np.sum((yt == 1) & (y_pred == 1)))
    tn = int(np.sum((yt == 0) & (y_pred == 0)))
    fp = int(np.sum((yt == 0) & (y_pred == 1)))
    fn = int(np.sum((yt == 1) & (y_pred == 0)))

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    acc = (tp + tn) / max(yt.size, 1)

    # Exact trapezoidal ROC curve
    order = np.argsort(-yp, kind="mergesort")
    y_sorted = yt[order]
    n_pos = int(np.sum(yt == 1))
    n_neg = int(np.sum(yt == 0))
    if n_pos == 0 or n_neg == 0:
        roc_auc = 0.5
        fpr_pts = [0.0, 1.0]
        tpr_pts = [0.0, 1.0]
    else:
        tps = np.cumsum(y_sorted == 1)
        fps = np.cumsum(y_sorted == 0)
        tpr = np.concatenate(([0.0], tps / n_pos))
        fpr = np.concatenate(([0.0], fps / n_neg))
        roc_auc = float(np.trapezoid(tpr, fpr))
        fpr_pts = [float(v) for v in fpr[:: max(1, fpr.size // 60)]]
        tpr_pts = [float(v) for v in tpr[:: max(1, tpr.size // 60)]]
        if fpr_pts[-1] != 1.0:
            fpr_pts.append(1.0)
            tpr_pts.append(1.0)

    return {
        "f1_score": float(f1),
        "precision": float(precision),
        "recall": float(recall),
        "accuracy": float(acc),
        "roc_auc": float(roc_auc),
        "confusion_matrix": [[tn, fp], [fn, tp]],
        "roc_curve": {"fpr": fpr_pts, "tpr": tpr_pts},
    }


def _balance_train_oversample(
    x_train: np.ndarray, y_train: np.ndarray, seed: int
) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic minority-class random oversampling strictly on training fold."""
    rng = np.random.default_rng(np.random.SeedSequence(seed))
    pos_idx = np.flatnonzero(y_train == 1)
    neg_idx = np.flatnonzero(y_train == 0)
    if pos_idx.size == 0 or neg_idx.size == 0:
        return x_train.copy(), y_train.copy()
    if pos_idx.size < neg_idx.size:
        extra = rng.choice(pos_idx, size=neg_idx.size - pos_idx.size, replace=True)
        bal_idx = np.concatenate([neg_idx, pos_idx, extra])
    elif neg_idx.size < pos_idx.size:
        extra = rng.choice(neg_idx, size=pos_idx.size - neg_idx.size, replace=True)
        bal_idx = np.concatenate([pos_idx, neg_idx, extra])
    else:
        bal_idx = np.arange(y_train.size)
    rng.shuffle(bal_idx)
    return x_train[bal_idx], y_train[bal_idx]


def compute_shap_values(
    model: PureNumpyRandomForestClassifier,
    x_background: np.ndarray,
    x_explain: np.ndarray,
    seed: int,
    n_permutations: int = 24,
) -> dict[str, Any]:
    """Monte Carlo Shapley attribution against training background sample."""
    rng = np.random.default_rng(np.random.SeedSequence(seed))
    bg_preds = model.predict_proba(x_background)[:, 1]
    base_value = float(np.mean(bg_preds))

    n_eval, n_feat = x_explain.shape
    shap_mat = np.zeros((n_eval, n_feat), dtype=np.float64)
    n_bg = x_background.shape[0]

    for i in range(n_eval):
        x_row = x_explain[i]
        for _ in range(n_permutations):
            perm = rng.permutation(n_feat)
            bg_row = x_background[int(rng.integers(0, n_bg))]
            hybrid = bg_row.copy()
            prev_pred = float(model.predict_proba(hybrid[None, :])[0, 1])
            for feat in perm:
                hybrid[feat] = x_row[feat]
                cur_pred = float(model.predict_proba(hybrid[None, :])[0, 1])
                shap_mat[i, feat] += cur_pred - prev_pred
                prev_pred = cur_pred
        shap_mat[i] /= float(n_permutations)

    return {"base_value": base_value, "values": shap_mat}


def compute_lime_explanation(
    model: PureNumpyRandomForestClassifier,
    x_train: np.ndarray,
    x_instance: np.ndarray,
    feature_names: tuple[str, ...],
    seed: int,
    n_samples: int = 300,
) -> dict[str, Any]:
    """Local Interpretable Model-Agnostic Explanation via kernel-weighted Ridge."""
    rng = np.random.default_rng(np.random.SeedSequence(seed))
    feat_mean = np.mean(x_train, axis=0)
    feat_std = np.where(np.std(x_train, axis=0) > 1e-12, np.std(x_train, axis=0), 1.0)

    n_feat = x_instance.size
    z_pert = rng.normal(0.0, 1.0, size=(n_samples, n_feat))
    z_pert[0] = (x_instance - feat_mean) / feat_std
    x_pert = z_pert * feat_std + feat_mean

    y_pert = model.predict_proba(x_pert)[:, 1]
    z_inst = z_pert[0]
    dists = np.linalg.norm(z_pert - z_inst, axis=1)
    kernel_w = 0.75 * math.sqrt(n_feat)
    weights = np.exp(-(dists * dists) / (kernel_w * kernel_w))

    # Weighted Ridge regression on standardized local perturbations
    w_sqrt = np.sqrt(weights)[:, None]
    z_mean = np.average(z_pert, axis=0, weights=weights)
    y_mean = float(np.average(y_pert, weights=weights))
    zc = (z_pert - z_mean) * w_sqrt
    yc = (y_pert - y_mean) * w_sqrt[:, 0]
    gram = zc.T @ zc + 1.0 * np.eye(n_feat, dtype=np.float64)
    coef = linalg.solve(gram, zc.T @ yc, assume_a="pos")
    intercept = y_mean - float(z_mean @ coef)
    local_preds = z_pert @ coef + intercept

    ss_res = float(np.sum(weights * (y_pert - local_preds) ** 2))
    ss_tot = float(np.sum(weights * (y_pert - y_mean) ** 2))
    fidelity_r2 = 1.0 - ss_res / ss_tot if ss_tot > 1e-12 else 0.0

    return {
        "weights": {name: float(coef[i]) for i, name in enumerate(feature_names)},
        "intercept": float(intercept),
        "local_fidelity_r2": float(fidelity_r2),
        "predicted_prob": float(model.predict_proba(x_instance[None, :])[0, 1]),
    }


def run_uci_pipeline(
    csv_path: Path,
    seed: int = 42,
    co_threshold: float = 3.0,
) -> dict[str, Any]:
    """Run full UCI Air Quality ID 360 preprocessing, tuning, evaluation, and XAI."""
    base_seed = validate_non_negative_int("seed", seed)
    ds = load_uci_air_quality(csv_path, co_threshold=co_threshold)

    n = ds.n_samples
    n_train = int(0.60 * n)
    n_val = int(0.20 * n)

    x_train_raw, y_train_raw = ds.features[:n_train], ds.target[:n_train]
    x_val_raw, y_val = ds.features[n_train : n_train + n_val], ds.target[n_train : n_train + n_val]
    x_test_raw, y_test = ds.features[n_train + n_val :], ds.target[n_train + n_val :]

    imputer = MedianImputer().fit(x_train_raw)
    x_train = imputer.transform(x_train_raw)
    x_val = imputer.transform(x_val_raw)
    x_test = imputer.transform(x_test_raw)

    before_counts = {
        "neg_0": int(np.sum(y_train_raw == 0)),
        "pos_1": int(np.sum(y_train_raw == 1)),
    }
    x_train_bal, y_train_bal = _balance_train_oversample(x_train, y_train_raw, seed=base_seed + 1)
    after_counts = {
        "neg_0": int(np.sum(y_train_bal == 0)),
        "pos_1": int(np.sum(y_train_bal == 1)),
    }

    # Hyperparameter tuning on chronological validation split
    grid_results: list[dict[str, Any]] = []
    best_cfg: dict[str, Any] | None = None
    best_model: PureNumpyRandomForestClassifier | None = None
    best_val_f1 = -1.0

    for max_depth in (4, 6, 8):
        for min_leaf in (5, 15):
            clf = PureNumpyRandomForestClassifier(
                n_estimators=25,
                max_depth=max_depth,
                min_samples_leaf=min_leaf,
                seed=base_seed + 10,
            ).fit(x_train_bal, y_train_bal)
            val_prob = clf.predict_proba(x_val)[:, 1]
            val_metrics = compute_classification_metrics(y_val, val_prob)
            row = {
                "n_estimators": 25,
                "max_depth": max_depth,
                "min_samples_leaf": min_leaf,
                "val_f1": val_metrics["f1_score"],
                "val_roc_auc": val_metrics["roc_auc"],
            }
            grid_results.append(row)
            if val_metrics["f1_score"] > best_val_f1:
                best_val_f1 = val_metrics["f1_score"]
                best_cfg = {"n_estimators": 25, "max_depth": max_depth, "min_samples_leaf": min_leaf}
                best_model = clf

    assert best_model is not None and best_cfg is not None
    test_prob = best_model.predict_proba(x_test)[:, 1]
    test_metrics = compute_classification_metrics(y_test, test_prob)

    # Global SHAP on deterministic subset of test set + 2 local instances (1 pos, 1 neg)
    rng = np.random.default_rng(np.random.SeedSequence(base_seed + 20))
    bg_idx = rng.choice(x_train_bal.shape[0], size=min(60, x_train_bal.shape[0]), replace=False)
    x_bg = x_train_bal[bg_idx]

    eval_idx = rng.choice(x_test.shape[0], size=min(80, x_test.shape[0]), replace=False)
    shap_global = compute_shap_values(
        best_model, x_bg, x_test[eval_idx], seed=base_seed + 30, n_permutations=20
    )
    mean_abs_shap = np.mean(np.abs(shap_global["values"]), axis=0)
    global_ranking = [
        {"feature": ds.feature_names[i], "mean_abs_shap": float(mean_abs_shap[i])}
        for i in np.argsort(-mean_abs_shap)
    ]

    pos_test_idx = int(np.argmax(test_prob))
    neg_test_idx = int(np.argmin(test_prob))
    local_indices = [pos_test_idx, neg_test_idx]
    local_shap = compute_shap_values(
        best_model, x_bg, x_test[local_indices], seed=base_seed + 40, n_permutations=40
    )

    local_explanations: list[dict[str, Any]] = []
    for slot, (t_idx, label) in enumerate(
        ((pos_test_idx, "high_co_predicted"), (neg_test_idx, "normal_co_predicted"))
    ):
        shap_dict = {
            name: float(local_shap["values"][slot, j])
            for j, name in enumerate(ds.feature_names)
        }
        lime_res = compute_lime_explanation(
            best_model, x_train_bal, x_test[t_idx], ds.feature_names, seed=base_seed + 50 + slot
        )
        top_shap = [
            k for k, _ in sorted(shap_dict.items(), key=lambda kv: -abs(kv[1]))[:3]
        ]
        top_lime = [
            k for k, _ in sorted(lime_res["weights"].items(), key=lambda kv: -abs(kv[1]))[:3]
        ]
        local_explanations.append(
            {
                "label": label,
                "test_row_index": int(t_idx),
                "timestamp": ds.timestamps_iso[n_train + n_val + t_idx],
                "actual_class": int(y_test[t_idx]),
                "predicted_prob": float(test_prob[t_idx]),
                "shap_base_value": float(local_shap["base_value"]),
                "shap_sum_check": float(
                    local_shap["base_value"] + float(np.sum(local_shap["values"][slot]))
                ),
                "shap_values": shap_dict,
                "top_3_shap": top_shap,
                "lime": lime_res,
                "top_3_lime": top_lime,
            }
        )

    # EDA statistics for plotting
    co_all = ds.co_values
    months = ds.features[:, ds.feature_names.index("month")].astype(np.int64)
    hours = ds.features[:, ds.feature_names.index("hour")].astype(np.int64)
    no2_col = ds.features[:, ds.feature_names.index("NO2(GT)")]

    monthly_stats = []
    for m in sorted(set(months.tolist())):
        mask = months == m
        monthly_stats.append(
            {
                "month": int(m),
                "mean_co": float(np.mean(co_all[mask])),
                "mean_no2": float(np.nanmean(no2_col[mask])),
            }
        )
    hourly_stats = [
        {"hour": int(h), "mean_co": float(np.mean(co_all[hours == h]))}
        for h in range(24)
        if np.any(hours == h)
    ]

    # Correlation matrix on imputed full dataset (for EDA visualization only)
    x_full_imp = imputer.transform(ds.features)
    corr_cols = (*_UCI_SENSOR_FEATURES[:6], "hour", "month")
    corr_idx = [ds.feature_names.index(c) for c in corr_cols]
    corr_mat = np.corrcoef(np.column_stack([x_full_imp[:, corr_idx], co_all]), rowvar=False)

    return {
        "metadata": {
            "dataset": "UCI Air Quality (ID 360)",
            "provenance": f"LOCAL_UCI_CSV:{csv_path.name}",
            "seed": int(base_seed),
            "target_definition": f"high_co_event = int(CO(GT) >= {co_threshold})",
            "time_features_extracted": list(_TIME_FEATURES),
            "raw_rows": int(ds.raw_row_count),
            "dropped_missing_target_rows": int(ds.dropped_missing_target_rows),
            "usable_rows": int(ds.n_samples),
            "split_sizes": {"train": n_train, "val": n_val, "test": n - n_train - n_val},
            "dropped_columns": list(ds.dropped_columns),
            "imputation_strategy": "Drop NMHC(GT) (>90% missing); drop missing CO(GT); train-only median imputation for sensor -200 sentinels",
            "imbalance_strategy": "Chronological train-only random minority oversampling to 1:1 balance (prevents majority-class bias while preserving unmodified val/test splits)",
            "sklearn_status": "BLOCKED_BY_APP_CONTROL_POLICY (_openmp_helpers.pyd); pure NumPy RandomForestClassifier active",
        },
        "missingness": ds.raw_missing_counts,
        "class_balance": {
            "train_before": before_counts,
            "train_after": after_counts,
            "test": {
                "neg_0": int(np.sum(y_test == 0)),
                "pos_1": int(np.sum(y_test == 1)),
            },
        },
        "tuning": {
            "best_params": best_cfg,
            "grid_results": grid_results,
        },
        "test_evaluation": test_metrics,
        "explainability": {
            "shap_global_ranking": global_ranking,
            "local_explanations": local_explanations,
        },
        "eda": {
            "monthly_stats": monthly_stats,
            "hourly_stats": hourly_stats,
            "corr_labels": [*corr_cols, "CO(GT)"],
            "corr_matrix": [[float(v) for v in row] for row in corr_mat],
        },
    }


def plot_uci_artifacts(summary: dict[str, Any], output_dir: Path) -> dict[str, Path]:
    """Generate uci_eda.png, uci_evaluation.png, and uci_shap_lime.png."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. EDA Figure (2x2)
    eda = summary["eda"]
    bal = summary["class_balance"]
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.2), dpi=150)

    # (a) Monthly seasonal trend
    ax = axes[0, 0]
    m_vals = [r["month"] for r in eda["monthly_stats"]]
    m_co = [r["mean_co"] for r in eda["monthly_stats"]]
    ax.plot(m_vals, m_co, marker="o", color="#2563eb", linewidth=1.8, label="Mean CO(GT) mg/m^3")
    ax.set_xticks(m_vals)
    ax.set_title("Monthly Mean CO(GT) Trend")
    ax.set_xlabel("Month")
    ax.set_ylabel("Mean CO(GT)")
    ax.grid(True, alpha=0.3, linestyle=":")
    ax.legend(loc="upper right", fontsize=8.5)

    # (b) Class balance before vs after
    ax = axes[0, 1]
    cats = ["Normal CO (<3.0)", "High CO (>=3.0)"]
    x_pos = np.arange(2)
    w = 0.35
    b_vals = [bal["train_before"]["neg_0"], bal["train_before"]["pos_1"]]
    a_vals = [bal["train_after"]["neg_0"], bal["train_after"]["pos_1"]]
    bars1 = ax.bar(x_pos - w / 2, b_vals, w, color="#64748b", label="Before (Train)")
    bars2 = ax.bar(x_pos + w / 2, a_vals, w, color="#16a34a", label="After Oversampling")
    for bar in list(bars1) + list(bars2):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + 60,
            str(int(bar.get_height())),
            ha="center",
            va="bottom",
            fontsize=8.2,
        )
    ax.set_xticks(x_pos)
    ax.set_xticklabels(cats)
    ax.set_ylim(0, max(b_vals + a_vals) * 1.2)
    ax.set_title("Train Class Distribution Before vs. After Balancing")
    ax.set_ylabel("Sample Count")
    ax.legend(loc="upper right", fontsize=8.2)
    ax.grid(True, axis="y", alpha=0.3, linestyle=":")

    # (c) Correlation heatmap
    ax = axes[1, 0]
    corr = np.array(eda["corr_matrix"], dtype=np.float64)
    im = ax.imshow(corr, cmap="coolwarm", vmin=-1.0, vmax=1.0)
    labels = eda["corr_labels"]
    ax.set_xticks(np.arange(len(labels)))
    ax.set_yticks(np.arange(len(labels)))
    ax.set_xticklabels(labels, rotation=35, ha="right", fontsize=7.8)
    ax.set_yticklabels(labels, fontsize=7.8)
    ax.set_title("Sensor & Time Feature Correlation Heatmap")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    # (d) Hourly diurnal CO pattern
    ax = axes[1, 1]
    hrs = [r["hour"] for r in eda["hourly_stats"]]
    h_co = [r["mean_co"] for r in eda["hourly_stats"]]
    ax.plot(hrs, h_co, marker="s", color="#f97316", linewidth=1.8)
    ax.set_xticks(hrs[::2])
    ax.set_title("Diurnal Hourly Mean CO(GT) Profile")
    ax.set_xlabel("Hour of Day")
    ax.set_ylabel("Mean CO(GT)")
    ax.grid(True, alpha=0.3, linestyle=":")

    fig.suptitle("UCI Air Quality (ID 360) — Exploratory Data Analysis", fontsize=13, fontweight="bold")
    fig.tight_layout()
    eda_path = out_dir / "uci_eda.png"
    fig.savefig(eda_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    # 2. Evaluation Figure (1x2)
    ev = summary["test_evaluation"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.0, 5.0), dpi=150)

    roc = ev["roc_curve"]
    ax1.plot(roc["fpr"], roc["tpr"], color="#2563eb", linewidth=2.0, label=f"RF (AUC = {ev['roc_auc']:.4f})")
    ax1.plot([0, 1], [0, 1], color="#94a3b8", linestyle="--", linewidth=1.2, label="Random (0.50)")
    ax1.set_title("Test ROC Curve (Chronological Holdout)")
    ax1.set_xlabel("False Positive Rate")
    ax1.set_ylabel("True Positive Rate")
    ax1.grid(True, alpha=0.3, linestyle=":")
    ax1.legend(loc="lower right", frameon=True)

    cm = np.array(ev["confusion_matrix"], dtype=np.int64)
    ax2.imshow(cm, cmap="Blues")
    for r in range(2):
        for c in range(2):
            val = int(cm[r, c])
            ax2.text(
                c,
                r,
                str(val),
                ha="center",
                va="center",
                color="white" if val > cm.max() * 0.55 else "#111827",
                fontsize=12,
                fontweight="bold",
            )
    ax2.set_xticks([0, 1])
    ax2.set_yticks([0, 1])
    ax2.set_xticklabels(["Pred 0", "Pred 1"])
    ax2.set_yticklabels(["Actual 0", "Actual 1"])
    ax2.set_title("Test Confusion Matrix & Metrics")
    ax2.text(
        0.5,
        -0.22,
        (
            f"F1={ev['f1_score']:.4f} | Precision={ev['precision']:.4f} | "
            f"Recall={ev['recall']:.4f} | Acc={ev['accuracy']:.4f}"
        ),
        transform=ax2.transAxes,
        ha="center",
        va="top",
        fontsize=8.8,
        bbox=_ANNOTATION_BOX,
    )

    best_p = summary["tuning"]["best_params"]
    fig.suptitle(
        f"UCI Air Quality Test Evaluation | Tuned Pure-NumPy RF (depth={best_p['max_depth']}, leaf={best_p['min_samples_leaf']})",
        fontsize=12.0,
        fontweight="bold",
    )
    fig.tight_layout()
    eval_path = out_dir / "uci_evaluation.png"
    fig.savefig(eval_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    # 3. SHAP & LIME Figure (1x3)
    exp = summary["explainability"]
    g_rank = exp["shap_global_ranking"][:8]
    loc1, loc2 = exp["local_explanations"][0], exp["local_explanations"][1]

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(16.5, 5.4), dpi=150)

    # Global SHAP
    g_feats = [r["feature"] for r in g_rank]
    g_vals = [r["mean_abs_shap"] for r in g_rank]
    y_g = np.arange(len(g_feats))
    ax1.barh(y_g, g_vals, color="#2563eb", alpha=0.9)
    ax1.set_yticks(y_g)
    ax1.set_yticklabels(g_feats, fontsize=8.5)
    ax1.invert_yaxis()
    ax1.set_title("Global SHAP Importance (Top 8)")
    ax1.set_xlabel("Mean |SHAP| (Prob Impact)")
    ax1.grid(True, axis="x", alpha=0.3, linestyle=":")

    # Local SHAP (2 instances)
    top_loc_feats = g_feats[:6]
    y_l = np.arange(len(top_loc_feats))
    h = 0.36
    s1_vals = [loc1["shap_values"][f] for f in top_loc_feats]
    s2_vals = [loc2["shap_values"][f] for f in top_loc_feats]
    ax2.barh(y_l - h / 2, s1_vals, h, color="#dc2626", alpha=0.88, label=f"Inst 1 (p={loc1['predicted_prob']:.2f})")
    ax2.barh(y_l + h / 2, s2_vals, h, color="#16a34a", alpha=0.88, label=f"Inst 2 (p={loc2['predicted_prob']:.2f})")
    ax2.axvline(0.0, color="#111827", linewidth=0.9)
    ax2.set_yticks(y_l)
    ax2.set_yticklabels(top_loc_feats, fontsize=8.5)
    ax2.invert_yaxis()
    ax2.set_title("Local SHAP (2 Individual Instances)")
    ax2.set_xlabel("SHAP Attribution")
    ax2.legend(loc="lower right", fontsize=8.0)
    ax2.grid(True, axis="x", alpha=0.3, linestyle=":")

    # Local LIME (same 2 instances)
    l1_vals = [loc1["lime"]["weights"][f] for f in top_loc_feats]
    l2_vals = [loc2["lime"]["weights"][f] for f in top_loc_feats]
    ax3.barh(y_l - h / 2, l1_vals, h, color="#dc2626", alpha=0.88, label=f"Inst 1 (R2={loc1['lime']['local_fidelity_r2']:.2f})")
    ax3.barh(y_l + h / 2, l2_vals, h, color="#16a34a", alpha=0.88, label=f"Inst 2 (R2={loc2['lime']['local_fidelity_r2']:.2f})")
    ax3.axvline(0.0, color="#111827", linewidth=0.9)
    ax3.set_yticks(y_l)
    ax3.set_yticklabels(top_loc_feats, fontsize=8.5)
    ax3.invert_yaxis()
    ax3.set_title("Local LIME Weights (Same 2 Instances)")
    ax3.set_xlabel("Local Linear Weight")
    ax3.legend(loc="lower right", fontsize=8.0)
    ax3.grid(True, axis="x", alpha=0.3, linestyle=":")

    fig.suptitle("UCI Air Quality XAI: Global SHAP & Local SHAP vs. LIME", fontsize=12.5, fontweight="bold")
    fig.tight_layout()
    xai_path = out_dir / "uci_shap_lime.png"
    fig.savefig(xai_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    return {
        "uci_eda": eda_path,
        "uci_evaluation": eval_path,
        "uci_shap_lime": xai_path,
    }


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for UCI Air Quality ID 360 pipeline."""
    parser = argparse.ArgumentParser(
        prog="p04_env.uci_air_quality",
        description="Run UCI Air Quality ID 360 classification and SHAP/LIME pipeline.",
    )
    parser.add_argument("--csv", type=Path, default=Path("data/AirQualityUCI.csv"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    summary = run_uci_pipeline(args.csv, seed=args.seed)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "uci_summary.json"
    json_path.write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    plots = plot_uci_artifacts(summary, out_dir)

    ev = summary["test_evaluation"]
    print(
        f"UCI Air Quality (ID 360) | usable_rows={summary['metadata']['usable_rows']} | "
        f"F1={ev['f1_score']:.4f} | ROC-AUC={ev['roc_auc']:.4f} | CM={ev['confusion_matrix']}"
    )
    print("Generated:", json_path.name, ", ".join(p.name for p in plots.values()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
