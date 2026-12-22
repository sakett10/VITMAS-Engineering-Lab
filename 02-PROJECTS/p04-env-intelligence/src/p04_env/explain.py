"""Out-of-fold permutation importance, intrinsic weights, and stability checks."""

from __future__ import annotations

import itertools
import math
from typing import Any

import numpy as np
from scipy.stats import spearmanr

from p04_env.data import EnvironmentalDataset, validate_non_negative_int, validate_positive_int
from p04_env.models import LeakFreePipeline
from p04_env.splits import SplitFold


def compute_oof_permutation_importance(
    dataset: EnvironmentalDataset,
    folds: list[SplitFold],
    fitted_pipelines: list[LeakFreePipeline],
    seed: int,
    n_repeats: int = 10,
) -> dict[str, dict[str, float]]:
    """Compute held-out OOF permutation importance (RMSE increase) across folds."""
    if len(folds) != len(fitted_pipelines):
        raise ValueError("folds and fitted_pipelines must have identical lengths")
    base_seed = validate_non_negative_int("seed", seed)
    repeats = validate_positive_int("n_repeats", n_repeats)

    fold_rngs = [
        np.random.default_rng(child)
        for child in np.random.SeedSequence(base_seed).spawn(len(folds))
    ]
    n_feat = dataset.n_features
    deltas = np.zeros((len(folds), repeats, n_feat), dtype=np.float64)

    for f_idx, (fold, pipe, rng) in enumerate(
        zip(folds, fitted_pipelines, fold_rngs, strict=True)
    ):
        x_test = dataset.features[fold.test_idx]
        y_test = dataset.target[fold.test_idx]
        base_preds = pipe.predict(x_test)
        base_rmse = math.sqrt(float(np.mean((y_test - base_preds) ** 2)))

        for col_idx in range(n_feat):
            x_perm = x_test.copy()
            for r_idx in range(repeats):
                x_perm[:, col_idx] = rng.permutation(x_test[:, col_idx])
                perm_preds = pipe.predict(x_perm)
                perm_rmse = math.sqrt(float(np.mean((y_test - perm_preds) ** 2)))
                deltas[f_idx, r_idx, col_idx] = perm_rmse - base_rmse

    mean_imp = np.mean(deltas, axis=(0, 1))
    std_imp = np.std(deltas, axis=(0, 1))
    order = np.argsort(-mean_imp, kind="mergesort")
    ranks = np.empty(n_feat, dtype=np.int64)
    for rank_idx, feat_idx in enumerate(order, start=1):
        ranks[feat_idx] = rank_idx

    return {
        name: {
            "mean_rmse_increase": float(mean_imp[i]),
            "std_rmse_increase": float(std_imp[i]),
            "rank": int(ranks[i]),
        }
        for i, name in enumerate(dataset.feature_names)
    }


def compute_intrinsic_importance(
    fitted_pipelines: list[LeakFreePipeline], feature_names: tuple[str, ...]
) -> dict[str, float] | None:
    """Extract normalized intrinsic importance (|coef_| or feature_importances_)."""
    if not fitted_pipelines:
        return None
    n_feat = len(feature_names)
    vectors: list[np.ndarray] = []

    for pipe in fitted_pipelines:
        est = pipe.named_steps["model"]
        if hasattr(est, "coef_"):
            raw = np.abs(np.asarray(est.coef_, dtype=np.float64)).ravel()
        elif hasattr(est, "feature_importances_"):
            raw = np.asarray(est.feature_importances_, dtype=np.float64).ravel()
        else:
            return None
        if raw.size != n_feat:
            return None
        denom = float(np.sum(raw))
        vectors.append(raw / denom if denom > 0.0 else raw)

    avg = np.mean(np.vstack(vectors), axis=0)
    return {name: float(avg[i]) for i, name in enumerate(feature_names)}


def evaluate_explanation_stability(
    dataset: EnvironmentalDataset,
    folds: list[SplitFold],
    fitted_pipelines: list[LeakFreePipeline],
    seeds: tuple[int, ...] = (101, 202, 303),
    n_repeats: int = 10,
    top_k: int = 3,
) -> dict[str, Any]:
    """Evaluate OOF permutation importance stability across multiple RNG seeds."""
    if len(seeds) < 2:
        raise ValueError("Need at least 2 seeds to measure explanation stability")
    k = min(validate_positive_int("top_k", top_k), dataset.n_features)

    per_seed_maps: dict[str, dict[str, dict[str, float]]] = {}
    score_vectors: list[np.ndarray] = []
    top_k_sets: list[set[str]] = []

    for s in seeds:
        imp_map = compute_oof_permutation_importance(
            dataset, folds, fitted_pipelines, seed=s, n_repeats=n_repeats
        )
        per_seed_maps[str(s)] = imp_map
        score_vectors.append(
            np.array(
                [imp_map[name]["mean_rmse_increase"] for name in dataset.feature_names],
                dtype=np.float64,
            )
        )
        ranked = sorted(
            dataset.feature_names, key=lambda n: imp_map[n]["rank"]
        )
        top_k_sets.append(set(ranked[:k]))

    spearman_vals: list[float] = []
    jaccard_vals: list[float] = []
    for i, j in itertools.combinations(range(len(seeds)), 2):
        rho, _ = spearmanr(score_vectors[i], score_vectors[j])
        spearman_vals.append(0.0 if math.isnan(float(rho)) else float(rho))
        inter = len(top_k_sets[i] & top_k_sets[j])
        union = len(top_k_sets[i] | top_k_sets[j])
        jaccard_vals.append(1.0 if union == 0 else inter / union)

    mean_scores = np.mean(np.vstack(score_vectors), axis=0)
    consensus_ranking = [
        {
            "feature": name,
            "mean_rmse_increase": float(mean_scores[idx]),
        }
        for idx, name in sorted(
            enumerate(dataset.feature_names),
            key=lambda pair: -float(mean_scores[pair[0]]),
        )
    ]

    intrinsic = compute_intrinsic_importance(fitted_pipelines, dataset.feature_names)
    return {
        "seeds": [int(s) for s in seeds],
        "n_repeats": int(n_repeats),
        "top_k": int(k),
        "min_spearman": float(min(spearman_vals)),
        "mean_spearman": float(np.mean(spearman_vals)),
        "min_top_k_jaccard": float(min(jaccard_vals)),
        "mean_top_k_jaccard": float(np.mean(jaccard_vals)),
        "consensus_ranking": consensus_ranking,
        "intrinsic_importance": intrinsic,
        "per_seed": per_seed_maps,
    }
