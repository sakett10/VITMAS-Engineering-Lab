"""Unit and integration tests for P02 Gradient Descent Laboratory."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from p02_gd.cli import main
from p02_gd.objectives import (
    ConvexQuadraticObjective,
    LinearRegressionMSEObjective,
    RosenbrockObjective,
    check_gradient,
    make_ill_conditioned_quadratic,
    make_synthetic_linear_regression,
)
from p02_gd.optimizers import (
    adam,
    batch_gradient_descent,
    momentum_gd,
    run_benchmark_suite,
    sgd,
    spawn_optimizer_rngs,
)


def test_central_difference_gradient_checks() -> None:
    """Analytic gradients match central finite differences across all objectives."""
    quad = make_ill_conditioned_quadratic(dim=3, condition_number=12.0, x_star=np.array([1.0, -2.0, 0.5]))
    linreg = make_synthetic_linear_regression(n_samples=120, dim=4, l2_reg=0.05, seed=7)
    rosen = RosenbrockObjective(dim=3, a=1.0, b=100.0)

    for obj, pt in (
        (quad, np.array([-3.0, 1.5, 4.2])),
        (linreg, np.array([0.4, -0.7, 1.1, -0.2])),
        (rosen, np.array([-1.2, 1.0, 0.8])),
    ):
        res = check_gradient(obj, pt)
        assert res.passed is True
        assert res.max_abs_error < 1e-6
        assert res.relative_error < 1e-6

    # Perturbed analytic gradient must fail the gradient check.
    class BrokenObjective(ConvexQuadraticObjective):
        def grad(self, x: np.ndarray) -> np.ndarray:
            return super().grad(x) + 0.25

    broken = BrokenObjective(np.eye(2))
    broken_res = check_gradient(broken, np.array([1.0, -1.0]))
    assert broken_res.passed is False
    assert broken_res.max_abs_error >= 0.24

    # Full-batch stochastic_grad on LinearRegressionMSEObjective equals exact grad.
    _, rngs = spawn_optimizer_rngs(11, ("full_batch",))
    w = np.array([0.2, -0.5, 0.8, 0.1])
    full_g = linreg.stochastic_grad(w, rngs["full_batch"], batch_size=linreg.n_samples)
    assert np.allclose(full_g, linreg.grad(w), rtol=1e-12, atol=1e-12)


def test_convex_quadratic_convergence_all_optimizers() -> None:
    """Batch GD, Momentum (Polyak & Nesterov), Adam, and SGD converge on convex quadratic."""
    quad = make_ill_conditioned_quadratic(
        dim=2, condition_number=10.0, x_star=np.array([1.0, -2.0]), noise_std=0.05
    )
    x0 = np.array([-4.0, 3.0])

    det_results = [
        batch_gradient_descent(quad, x0, lr=0.1, max_iters=500, tol=1e-6),
        momentum_gd(quad, x0, lr=0.05, beta=0.8, nesterov=False, max_iters=500, tol=1e-6),
        momentum_gd(quad, x0, lr=0.05, beta=0.8, nesterov=True, max_iters=500, tol=1e-6),
        adam(quad, x0, lr=0.2, max_iters=500, tol=1e-6),
    ]
    for res in det_results:
        assert res.converged is True
        assert res.f_final < 1e-8
        assert res.distance_to_opt is not None and res.distance_to_opt < 1e-4
        assert res.losses.size == res.iterations_run + 1
        assert res.grad_norms.size == res.iterations_run + 1
        assert res.path.shape == (res.iterations_run + 1, quad.dim)

    _, rngs = spawn_optimizer_rngs(42, ("sgd_q",))
    sgd_res = sgd(
        quad,
        x0,
        rngs["sgd_q"],
        lr=0.1,
        max_iters=500,
        tol=1e-6,
        batch_size=16,
        lr_decay=0.01,
    )
    assert sgd_res.f_final < 0.01 * sgd_res.f_initial
    assert sgd_res.distance_to_opt is not None and sgd_res.distance_to_opt < 0.05


def test_linear_regression_and_rosenbrock_progress() -> None:
    """Optimizers make strong progress on linear regression MSE and Rosenbrock."""
    linreg = make_synthetic_linear_regression(n_samples=200, dim=4, l2_reg=1e-2, seed=123)
    w0 = np.zeros(4)
    _, rngs = spawn_optimizer_rngs(42, ("sgd_lr",))

    bgd = batch_gradient_descent(linreg, w0, lr=0.2, max_iters=500, tol=1e-6)
    sgd_res = sgd(
        linreg, w0, rngs["sgd_lr"], lr=0.2, max_iters=500, tol=1e-6, batch_size=32, lr_decay=0.005
    )
    assert bgd.converged is True
    assert bgd.suboptimality_gap is not None and bgd.suboptimality_gap < 1e-10
    assert sgd_res.f_final < linreg.f_star + 0.05

    rosen = RosenbrockObjective(dim=2, a=1.0, b=100.0)
    r0 = np.array([-1.2, 1.0])
    adam_rosen = adam(rosen, r0, lr=0.05, max_iters=500, tol=1e-6)
    mom_rosen = momentum_gd(rosen, r0, lr=0.001, beta=0.85, max_iters=500, tol=1e-6)
    assert adam_rosen.f_final < 0.05 * adam_rosen.f_initial
    assert mom_rosen.f_final < 0.1 * mom_rosen.f_initial


def test_determinism_seed_sequence() -> None:
    """Identical SeedSequence seeds yield identical SGD paths and benchmark summaries."""
    quad = make_ill_conditioned_quadratic(dim=2, condition_number=10.0)
    x0 = np.array([-3.0, 2.5])

    seeds_a, rngs_a = spawn_optimizer_rngs(42, ("sgd",))
    seeds_b, rngs_b = spawn_optimizer_rngs(42, ("sgd",))
    seeds_c, rngs_c = spawn_optimizer_rngs(99, ("sgd",))

    res_a = sgd(quad, x0, rngs_a["sgd"], lr=0.1, max_iters=100, seed=seeds_a["sgd"])
    res_b = sgd(quad, x0, rngs_b["sgd"], lr=0.1, max_iters=100, seed=seeds_b["sgd"])
    res_c = sgd(quad, x0, rngs_c["sgd"], lr=0.1, max_iters=100, seed=seeds_c["sgd"])

    assert seeds_a == seeds_b
    assert np.array_equal(res_a.path, res_b.path)
    assert np.array_equal(res_a.losses, res_b.losses)

    assert seeds_a != seeds_c
    assert not np.array_equal(res_a.path, res_c.path)

    suite_1 = run_benchmark_suite(seed=42, max_iters=150, tol=1e-6)
    suite_2 = run_benchmark_suite(seed=42, max_iters=150, tol=1e-6)
    assert suite_1 == suite_2


@pytest.mark.parametrize(
    "bad_call",
    [
        lambda: ConvexQuadraticObjective(np.array([[1.0, 2.0], [0.0, 1.0]])),  # non-symmetric
        lambda: ConvexQuadraticObjective(np.array([[1.0, 0.0], [0.0, -1.0]])),  # indefinite
        lambda: make_ill_conditioned_quadratic(dim=1, condition_number=5.0),
        lambda: make_ill_conditioned_quadratic(dim=2, condition_number=0.5),
        lambda: LinearRegressionMSEObjective(np.ones((5, 2)), np.ones(4)),
        lambda: RosenbrockObjective(dim=1),
        lambda: batch_gradient_descent(make_ill_conditioned_quadratic(), np.zeros(2), lr=0.0),
        lambda: batch_gradient_descent(make_ill_conditioned_quadratic(), np.zeros(2), max_iters=0),
        lambda: batch_gradient_descent(make_ill_conditioned_quadratic(), np.zeros(2), max_iters=True),  # type: ignore[arg-type]
        lambda: batch_gradient_descent(make_ill_conditioned_quadratic(), np.zeros(2), tol=-1e-3),
        lambda: batch_gradient_descent(make_ill_conditioned_quadratic(), np.array([math.nan, 0.0])),
        lambda: batch_gradient_descent(make_ill_conditioned_quadratic(), np.zeros(3)),  # dim mismatch
        lambda: momentum_gd(make_ill_conditioned_quadratic(), np.zeros(2), beta=1.0),
        lambda: momentum_gd(make_ill_conditioned_quadratic(), np.zeros(2), beta=-0.1),
        lambda: adam(make_ill_conditioned_quadratic(), np.zeros(2), beta1=1.0),
        lambda: adam(make_ill_conditioned_quadratic(), np.zeros(2), beta2=-0.5),
        lambda: adam(make_ill_conditioned_quadratic(), np.zeros(2), eps=0.0),
        lambda: sgd(make_ill_conditioned_quadratic(), np.zeros(2), "not_an_rng"),  # type: ignore[arg-type]
        lambda: sgd(make_ill_conditioned_quadratic(), np.zeros(2), np.random.default_rng(0), batch_size=0),
        lambda: sgd(make_ill_conditioned_quadratic(), np.zeros(2), np.random.default_rng(0), lr_decay=-0.1),
        lambda: spawn_optimizer_rngs(-1, ("sgd",)),
        lambda: spawn_optimizer_rngs(True, ("sgd",)),  # type: ignore[arg-type]
    ],
)
def test_invalid_inputs_raise_value_error(bad_call) -> None:
    """Invalid parameters and malformed inputs raise ValueError."""
    with pytest.raises(ValueError):
        bad_call()


def test_cli_writes_deterministic_json(tmp_path: Path) -> None:
    """CLI exits cleanly and produces byte-identical JSON for identical seeds."""
    out_a = tmp_path / "run_a" / "summary.json"
    out_b = tmp_path / "run_b" / "summary.json"

    rc_a = main(["--seed", "42", "--max-iters", "300", "--output", str(out_a)])
    rc_b = main(["--seed", "42", "--max-iters", "300", "--output", str(out_b)])

    assert rc_a == 0
    assert rc_b == 0
    assert out_a.is_file()
    assert out_b.is_file()

    raw_a = out_a.read_text(encoding="utf-8")
    raw_b = out_b.read_text(encoding="utf-8")
    assert raw_a == raw_b

    payload = json.loads(raw_a)
    assert payload["metadata"]["spec_status"] == "UNVERIFIED_SPEC"
    assert payload["metadata"]["seed"] == 42
    assert set(payload["gradient_checks"]) == {
        "convex_quadratic",
        "linear_regression_mse",
        "rosenbrock",
    }
    for chk in payload["gradient_checks"].values():
        assert chk["passed"] is True

    for bench_name in ("convex_quadratic", "linear_regression_mse", "rosenbrock"):
        opts = payload["benchmarks"][bench_name]["optimizers"]
        assert set(opts) == {"batch_gd", "sgd", "momentum", "adam"}
        for opt_res in opts.values():
            assert len(opt_res["trajectory_checkpoints"]) >= 2
