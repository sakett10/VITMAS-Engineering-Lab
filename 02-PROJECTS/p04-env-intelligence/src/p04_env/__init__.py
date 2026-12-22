"""P04 Explainable Environmental Intelligence package."""

from p04_env.data import (
    EnvironmentalDataset,
    EnvironmentalSchema,
    generate_synthetic_env_dataset,
    load_environmental_csv,
    load_environmental_file,
)
from p04_env.explain import (
    compute_intrinsic_importance,
    compute_oof_permutation_importance,
    evaluate_explanation_stability,
)
from p04_env.models import (
    SUPPORTED_MODELS,
    LeakFreePipeline,
    ModelCVResult,
    build_leak_free_pipeline,
    compute_regression_metrics,
    evaluate_oof_cv,
    spawn_pipeline_rngs,
)
from p04_env.plotting import (
    generate_plots_from_json,
    generate_plots_from_summary,
    plot_explainability_stability,
    plot_model_comparison,
)
from p04_env.splits import (
    SplitFold,
    assert_no_group_leakage,
    assert_no_index_overlap,
    assert_no_temporal_leakage,
    group_kfold_splits,
    temporal_forward_splits,
)

__all__ = [
    "EnvironmentalDataset",
    "EnvironmentalSchema",
    "LeakFreePipeline",
    "ModelCVResult",
    "SUPPORTED_MODELS",
    "SplitFold",
    "assert_no_group_leakage",
    "assert_no_index_overlap",
    "assert_no_temporal_leakage",
    "build_leak_free_pipeline",
    "compute_intrinsic_importance",
    "compute_oof_permutation_importance",
    "compute_regression_metrics",
    "evaluate_explanation_stability",
    "evaluate_oof_cv",
    "generate_plots_from_json",
    "generate_plots_from_summary",
    "generate_synthetic_env_dataset",
    "group_kfold_splits",
    "load_environmental_csv",
    "load_environmental_file",
    "plot_explainability_stability",
    "plot_model_comparison",
    "spawn_pipeline_rngs",
    "temporal_forward_splits",
]
