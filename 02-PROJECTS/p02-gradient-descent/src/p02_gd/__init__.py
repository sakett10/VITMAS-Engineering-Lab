"""P02 Gradient Descent Laboratory package."""

from p02_gd.lr_scaling_study import (
    plot_lr_scaling_comparison,
    run_lr_and_scaling_study,
)
from p02_gd.objectives import (
    ConvexQuadraticObjective,
    GradientCheckResult,
    LinearRegressionMSEObjective,
    Objective,
    RosenbrockObjective,
    central_difference_grad,
    check_gradient,
    make_ill_conditioned_quadratic,
    make_synthetic_linear_regression,
)
from p02_gd.optimizers import (
    OptimizationResult,
    adam,
    batch_gradient_descent,
    momentum_gd,
    run_benchmark_suite,
    sgd,
    spawn_optimizer_rngs,
)
from p02_gd.plotting import (
    generate_plots_from_json,
    generate_plots_from_summary,
    plot_convergence_curves,
    plot_rosenbrock_trajectories,
)

__all__ = [
    "ConvexQuadraticObjective",
    "GradientCheckResult",
    "LinearRegressionMSEObjective",
    "Objective",
    "OptimizationResult",
    "RosenbrockObjective",
    "adam",
    "batch_gradient_descent",
    "central_difference_grad",
    "check_gradient",
    "generate_plots_from_json",
    "generate_plots_from_summary",
    "make_ill_conditioned_quadratic",
    "make_synthetic_linear_regression",
    "momentum_gd",
    "plot_convergence_curves",
    "plot_lr_scaling_comparison",
    "plot_rosenbrock_trajectories",
    "run_benchmark_suite",
    "run_lr_and_scaling_study",
    "sgd",
    "spawn_optimizer_rngs",
]
