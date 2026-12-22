"""First-order gradient descent optimizers and benchmark suite."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import numpy as np

from p02_gd.objectives import (
    Objective,
    check_gradient,
    make_ill_conditioned_quadratic,
    make_synthetic_linear_regression,
    RosenbrockObjective,
    validate_beta,
    validate_non_negative_float,
    validate_non_negative_int,
    validate_positive_float,
    validate_positive_int,
    validate_vector,
)


def spawn_optimizer_rngs(
    seed: int, names: tuple[str, ...]
) -> tuple[dict[str, int], dict[str, np.random.Generator]]:
    """Spawn deterministic child RNGs and record child seeds via SeedSequence."""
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


def _checkpoint_indices(total_points: int, max_points: int) -> np.ndarray:
    """Select deterministic sorted indices including endpoints 0 and total_points-1."""
    if total_points <= max_points:
        return np.arange(total_points, dtype=np.int64)
    idx = np.unique(np.rint(np.linspace(0, total_points - 1, num=max_points)).astype(np.int64))
    if idx[0] != 0:
        idx = np.insert(idx, 0, 0)
    if idx[-1] != total_points - 1:
        idx = np.append(idx, total_points - 1)
    return idx


@dataclass(frozen=True)
class OptimizationResult:
    """Full trajectory and summary metrics for one optimization run."""

    optimizer: str
    objective_name: str
    hyperparameters: dict[str, Any]
    seed: int | None
    iterations_run: int
    max_iters: int
    converged: bool
    stop_reason: str
    f_initial: float
    f_final: float
    grad_norm_initial: float
    grad_norm_final: float
    distance_to_opt: float | None
    suboptimality_gap: float | None
    losses: np.ndarray
    grad_norms: np.ndarray
    path: np.ndarray

    def to_summary_dict(self, max_trajectory_points: int = 25) -> dict[str, Any]:
        """Serialize metrics and sampled trajectory checkpoints to native Python types."""
        limit = validate_positive_int("max_trajectory_points", max_trajectory_points)
        idx = _checkpoint_indices(self.losses.size, limit)
        checkpoints = [
            {
                "step": int(i),
                "loss": float(self.losses[i]),
                "grad_norm": float(self.grad_norms[i]),
                "x": [float(v) for v in self.path[i]],
            }
            for i in idx
        ]
        return {
            "optimizer": self.optimizer,
            "objective": self.objective_name,
            "hyperparameters": dict(self.hyperparameters),
            "seed": self.seed,
            "iterations_run": int(self.iterations_run),
            "max_iters": int(self.max_iters),
            "converged": bool(self.converged),
            "stop_reason": self.stop_reason,
            "f_initial": float(self.f_initial),
            "f_final": float(self.f_final),
            "grad_norm_initial": float(self.grad_norm_initial),
            "grad_norm_final": float(self.grad_norm_final),
            "distance_to_opt": (
                None if self.distance_to_opt is None else float(self.distance_to_opt)
            ),
            "suboptimality_gap": (
                None if self.suboptimality_gap is None else float(self.suboptimality_gap)
            ),
            "x_final": [float(v) for v in self.path[-1]],
            "trajectory_checkpoints": checkpoints,
        }


def _build_result(
    optimizer: str,
    objective: Objective,
    hyperparameters: dict[str, Any],
    seed: int | None,
    max_iters: int,
    converged: bool,
    stop_reason: str,
    losses: list[float],
    grad_norms: list[float],
    path: list[np.ndarray],
) -> OptimizationResult:
    loss_arr = np.asarray(losses, dtype=np.float64)
    gnorm_arr = np.asarray(grad_norms, dtype=np.float64)
    path_arr = np.vstack(path).astype(np.float64)

    dist_opt: float | None = None
    if objective.x_star is not None:
        dist_opt = float(np.linalg.norm(path_arr[-1] - objective.x_star))

    subopt_gap: float | None = None
    if objective.f_star is not None:
        subopt_gap = float(loss_arr[-1] - objective.f_star)

    return OptimizationResult(
        optimizer=optimizer,
        objective_name=objective.name,
        hyperparameters=hyperparameters,
        seed=seed,
        iterations_run=int(loss_arr.size - 1),
        max_iters=int(max_iters),
        converged=converged,
        stop_reason=stop_reason,
        f_initial=float(loss_arr[0]),
        f_final=float(loss_arr[-1]),
        grad_norm_initial=float(gnorm_arr[0]),
        grad_norm_final=float(gnorm_arr[-1]),
        distance_to_opt=dist_opt,
        suboptimality_gap=subopt_gap,
        losses=loss_arr,
        grad_norms=gnorm_arr,
        path=path_arr,
    )


def batch_gradient_descent(
    objective: Objective,
    x0: np.ndarray,
    lr: float = 0.05,
    max_iters: int = 500,
    tol: float = 1e-6,
) -> OptimizationResult:
    """Deterministic full-gradient descent."""
    x = validate_vector("x0", x0, expected_dim=objective.dim)
    step_size = validate_positive_float("lr", lr)
    n_iters = validate_positive_int("max_iters", max_iters)
    grad_tol = validate_non_negative_float("tol", tol)

    f_val = objective.value(x)
    g = objective.grad(x)
    gnorm = float(np.linalg.norm(g))

    losses = [f_val]
    grad_norms = [gnorm]
    path = [x.copy()]

    converged = gnorm <= grad_tol
    stop_reason = "grad_norm_tol" if converged else "max_iters"

    if not converged:
        for _ in range(n_iters):
            x = x - step_size * g
            f_val = objective.value(x)
            g = objective.grad(x)
            gnorm = float(np.linalg.norm(g))
            if not (math.isfinite(f_val) and math.isfinite(gnorm)):
                raise FloatingPointError("batch_gradient_descent diverged to non-finite values")
            losses.append(f_val)
            grad_norms.append(gnorm)
            path.append(x.copy())
            if gnorm <= grad_tol:
                converged = True
                stop_reason = "grad_norm_tol"
                break

    return _build_result(
        optimizer="batch_gd",
        objective=objective,
        hyperparameters={"lr": step_size, "tol": grad_tol},
        seed=None,
        max_iters=n_iters,
        converged=converged,
        stop_reason=stop_reason,
        losses=losses,
        grad_norms=grad_norms,
        path=path,
    )


def sgd(
    objective: Objective,
    x0: np.ndarray,
    rng: np.random.Generator,
    lr: float = 0.05,
    max_iters: int = 500,
    tol: float = 1e-6,
    batch_size: int = 16,
    lr_decay: float = 0.0,
    seed: int | None = None,
) -> OptimizationResult:
    """Stochastic gradient descent with optional inverse-time learning-rate decay."""
    x = validate_vector("x0", x0, expected_dim=objective.dim)
    if not isinstance(rng, np.random.Generator):
        raise ValueError("rng must be a numpy.random.Generator")
    base_lr = validate_positive_float("lr", lr)
    n_iters = validate_positive_int("max_iters", max_iters)
    grad_tol = validate_non_negative_float("tol", tol)
    b_size = validate_positive_int("batch_size", batch_size)
    decay = validate_non_negative_float("lr_decay", lr_decay)
    if seed is not None:
        seed = validate_non_negative_int("seed", seed)

    f_val = objective.value(x)
    g_exact = objective.grad(x)
    gnorm = float(np.linalg.norm(g_exact))

    losses = [f_val]
    grad_norms = [gnorm]
    path = [x.copy()]

    converged = gnorm <= grad_tol
    stop_reason = "grad_norm_tol" if converged else "max_iters"

    if not converged:
        for step in range(n_iters):
            cur_lr = base_lr / (1.0 + decay * step)
            g_stoch = objective.stochastic_grad(x, rng, batch_size=b_size)
            x = x - cur_lr * g_stoch
            f_val = objective.value(x)
            g_exact = objective.grad(x)
            gnorm = float(np.linalg.norm(g_exact))
            if not (math.isfinite(f_val) and math.isfinite(gnorm)):
                raise FloatingPointError("sgd diverged to non-finite values")
            losses.append(f_val)
            grad_norms.append(gnorm)
            path.append(x.copy())
            if gnorm <= grad_tol:
                converged = True
                stop_reason = "grad_norm_tol"
                break

    return _build_result(
        optimizer="sgd",
        objective=objective,
        hyperparameters={
            "lr": base_lr,
            "batch_size": b_size,
            "lr_decay": decay,
            "tol": grad_tol,
        },
        seed=seed,
        max_iters=n_iters,
        converged=converged,
        stop_reason=stop_reason,
        losses=losses,
        grad_norms=grad_norms,
        path=path,
    )


def momentum_gd(
    objective: Objective,
    x0: np.ndarray,
    lr: float = 0.05,
    beta: float = 0.9,
    nesterov: bool = False,
    max_iters: int = 500,
    tol: float = 1e-6,
) -> OptimizationResult:
    """Gradient descent with classical Polyak momentum or Nesterov acceleration."""
    x = validate_vector("x0", x0, expected_dim=objective.dim)
    step_size = validate_positive_float("lr", lr)
    mom_beta = validate_beta("beta", beta)
    if not isinstance(nesterov, bool):
        raise ValueError(f"nesterov must be a bool, got {nesterov!r}")
    n_iters = validate_positive_int("max_iters", max_iters)
    grad_tol = validate_non_negative_float("tol", tol)

    v = np.zeros_like(x)
    f_val = objective.value(x)
    g = objective.grad(x)
    gnorm = float(np.linalg.norm(g))

    losses = [f_val]
    grad_norms = [gnorm]
    path = [x.copy()]

    converged = gnorm <= grad_tol
    stop_reason = "grad_norm_tol" if converged else "max_iters"

    if not converged:
        for _ in range(n_iters):
            grad_at_query = objective.grad(x - step_size * mom_beta * v) if nesterov else g
            v = mom_beta * v + grad_at_query
            x = x - step_size * v
            f_val = objective.value(x)
            g = objective.grad(x)
            gnorm = float(np.linalg.norm(g))
            if not (math.isfinite(f_val) and math.isfinite(gnorm)):
                raise FloatingPointError("momentum_gd diverged to non-finite values")
            losses.append(f_val)
            grad_norms.append(gnorm)
            path.append(x.copy())
            if gnorm <= grad_tol:
                converged = True
                stop_reason = "grad_norm_tol"
                break

    return _build_result(
        optimizer="nesterov_momentum" if nesterov else "momentum",
        objective=objective,
        hyperparameters={
            "lr": step_size,
            "beta": mom_beta,
            "nesterov": nesterov,
            "tol": grad_tol,
        },
        seed=None,
        max_iters=n_iters,
        converged=converged,
        stop_reason=stop_reason,
        losses=losses,
        grad_norms=grad_norms,
        path=path,
    )


def adam(
    objective: Objective,
    x0: np.ndarray,
    lr: float = 0.1,
    beta1: float = 0.9,
    beta2: float = 0.999,
    eps: float = 1e-8,
    max_iters: int = 500,
    tol: float = 1e-6,
) -> OptimizationResult:
    """Adam optimizer with bias-corrected first and second moment estimates."""
    x = validate_vector("x0", x0, expected_dim=objective.dim)
    step_size = validate_positive_float("lr", lr)
    b1 = validate_beta("beta1", beta1)
    b2 = validate_beta("beta2", beta2)
    epsilon = validate_positive_float("eps", eps)
    n_iters = validate_positive_int("max_iters", max_iters)
    grad_tol = validate_non_negative_float("tol", tol)

    m = np.zeros_like(x)
    v = np.zeros_like(x)
    f_val = objective.value(x)
    g = objective.grad(x)
    gnorm = float(np.linalg.norm(g))

    losses = [f_val]
    grad_norms = [gnorm]
    path = [x.copy()]

    converged = gnorm <= grad_tol
    stop_reason = "grad_norm_tol" if converged else "max_iters"

    if not converged:
        for t in range(1, n_iters + 1):
            m = b1 * m + (1.0 - b1) * g
            v = b2 * v + (1.0 - b2) * (g * g)
            m_hat = m / (1.0 - b1**t)
            v_hat = v / (1.0 - b2**t)
            x = x - step_size * m_hat / (np.sqrt(v_hat) + epsilon)

            f_val = objective.value(x)
            g = objective.grad(x)
            gnorm = float(np.linalg.norm(g))
            if not (math.isfinite(f_val) and math.isfinite(gnorm)):
                raise FloatingPointError("adam diverged to non-finite values")
            losses.append(f_val)
            grad_norms.append(gnorm)
            path.append(x.copy())
            if gnorm <= grad_tol:
                converged = True
                stop_reason = "grad_norm_tol"
                break

    return _build_result(
        optimizer="adam",
        objective=objective,
        hyperparameters={
            "lr": step_size,
            "beta1": b1,
            "beta2": b2,
            "eps": epsilon,
            "tol": grad_tol,
        },
        seed=None,
        max_iters=n_iters,
        converged=converged,
        stop_reason=stop_reason,
        losses=losses,
        grad_norms=grad_norms,
        path=path,
    )


def run_benchmark_suite(
    seed: int = 42,
    max_iters: int = 500,
    tol: float = 1e-6,
) -> dict[str, Any]:
    """Run finite-difference gradient checks and all 4 optimizers across 3 baselines."""
    base_seed = validate_non_negative_int("seed", seed)
    n_iters = validate_positive_int("max_iters", max_iters)
    grad_tol = validate_non_negative_float("tol", tol)

    rng_names = (
        "linear_regression_data",
        "sgd_quadratic",
        "sgd_linear_regression",
        "sgd_rosenbrock",
    )
    child_seeds, rngs = spawn_optimizer_rngs(base_seed, rng_names)

    quad_obj = make_ill_conditioned_quadratic(
        dim=2, condition_number=10.0, x_star=np.array([1.0, -2.0]), noise_std=0.05
    )
    linreg_obj = make_synthetic_linear_regression(
        n_samples=200,
        dim=4,
        noise_std=0.1,
        l2_reg=1e-2,
        seed=int(child_seeds["linear_regression_data"] % (2**32)),
    )
    rosen_obj = RosenbrockObjective(dim=2, a=1.0, b=100.0, noise_std=0.05)

    quad_x0 = np.array([-4.0, 3.0], dtype=np.float64)
    linreg_x0 = np.zeros(linreg_obj.dim, dtype=np.float64)
    rosen_x0 = np.array([-1.2, 1.0], dtype=np.float64)

    gradient_checks = {
        "convex_quadratic": check_gradient(quad_obj, quad_x0).to_dict(),
        "linear_regression_mse": check_gradient(
            linreg_obj, np.ones(linreg_obj.dim, dtype=np.float64) * 0.5
        ).to_dict(),
        "rosenbrock": check_gradient(rosen_obj, rosen_x0).to_dict(),
    }

    benchmarks = {
        "convex_quadratic": {
            "dim": quad_obj.dim,
            "condition_number": quad_obj.condition_number,
            "f_star": quad_obj.f_star,
            "x_star": [float(v) for v in quad_obj.x_star],
            "optimizers": {
                "batch_gd": batch_gradient_descent(
                    quad_obj, quad_x0, lr=0.1, max_iters=n_iters, tol=grad_tol
                ).to_summary_dict(),
                "sgd": sgd(
                    quad_obj,
                    quad_x0,
                    rngs["sgd_quadratic"],
                    lr=0.1,
                    max_iters=n_iters,
                    tol=grad_tol,
                    batch_size=16,
                    lr_decay=0.01,
                    seed=child_seeds["sgd_quadratic"],
                ).to_summary_dict(),
                "momentum": momentum_gd(
                    quad_obj, quad_x0, lr=0.05, beta=0.8, max_iters=n_iters, tol=grad_tol
                ).to_summary_dict(),
                "adam": adam(
                    quad_obj, quad_x0, lr=0.2, max_iters=n_iters, tol=grad_tol
                ).to_summary_dict(),
            },
        },
        "linear_regression_mse": {
            "dim": linreg_obj.dim,
            "n_samples": linreg_obj.n_samples,
            "f_star": linreg_obj.f_star,
            "x_star": [float(v) for v in linreg_obj.x_star],
            "optimizers": {
                "batch_gd": batch_gradient_descent(
                    linreg_obj, linreg_x0, lr=0.2, max_iters=n_iters, tol=grad_tol
                ).to_summary_dict(),
                "sgd": sgd(
                    linreg_obj,
                    linreg_x0,
                    rngs["sgd_linear_regression"],
                    lr=0.2,
                    max_iters=n_iters,
                    tol=grad_tol,
                    batch_size=32,
                    lr_decay=0.005,
                    seed=child_seeds["sgd_linear_regression"],
                ).to_summary_dict(),
                "momentum": momentum_gd(
                    linreg_obj, linreg_x0, lr=0.1, beta=0.8, max_iters=n_iters, tol=grad_tol
                ).to_summary_dict(),
                "adam": adam(
                    linreg_obj, linreg_x0, lr=0.1, max_iters=n_iters, tol=grad_tol
                ).to_summary_dict(),
            },
        },
        "rosenbrock": {
            "dim": rosen_obj.dim,
            "f_star": rosen_obj.f_star,
            "x_star": [float(v) for v in rosen_obj.x_star],
            "optimizers": {
                "batch_gd": batch_gradient_descent(
                    rosen_obj, rosen_x0, lr=0.001, max_iters=n_iters, tol=grad_tol
                ).to_summary_dict(),
                "sgd": sgd(
                    rosen_obj,
                    rosen_x0,
                    rngs["sgd_rosenbrock"],
                    lr=0.001,
                    max_iters=n_iters,
                    tol=grad_tol,
                    batch_size=16,
                    lr_decay=0.001,
                    seed=child_seeds["sgd_rosenbrock"],
                ).to_summary_dict(),
                "momentum": momentum_gd(
                    rosen_obj, rosen_x0, lr=0.001, beta=0.85, max_iters=n_iters, tol=grad_tol
                ).to_summary_dict(),
                "adam": adam(
                    rosen_obj, rosen_x0, lr=0.05, max_iters=n_iters, tol=grad_tol
                ).to_summary_dict(),
            },
        },
    }

    return {
        "metadata": {
            "spec_status": "UNVERIFIED_SPEC",
            "seed": int(base_seed),
            "max_iters": int(n_iters),
            "tol": float(grad_tol),
            "child_seeds": child_seeds,
        },
        "gradient_checks": gradient_checks,
        "benchmarks": benchmarks,
    }
