"""Differentiable optimization objectives and central finite-difference gradient checks."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
import math
from typing import Any, Callable

import numpy as np
from scipy import linalg


def validate_positive_int(name: str, value: Any) -> int:
    """Validate that *value* is an integer >= 1 (rejecting booleans)."""
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer >= 1, got {value!r}")
    int_val = int(value)
    if int_val < 1:
        raise ValueError(f"{name} must be >= 1, got {int_val}")
    return int_val


def validate_non_negative_int(name: str, value: Any) -> int:
    """Validate that *value* is an integer >= 0 (rejecting booleans)."""
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer >= 0, got {value!r}")
    int_val = int(value)
    if int_val < 0:
        raise ValueError(f"{name} must be >= 0, got {int_val}")
    return int_val


def validate_positive_float(name: str, value: Any) -> float:
    """Validate that *value* is a finite number > 0.0 (rejecting booleans)."""
    if isinstance(value, bool) or not isinstance(value, (int, float, np.number)):
        raise ValueError(f"{name} must be a finite number > 0, got {value!r}")
    val = float(value)
    if not math.isfinite(val) or val <= 0.0:
        raise ValueError(f"{name} must be > 0 and finite, got {val}")
    return val


def validate_non_negative_float(name: str, value: Any) -> float:
    """Validate that *value* is a finite number >= 0.0 (rejecting booleans)."""
    if isinstance(value, bool) or not isinstance(value, (int, float, np.number)):
        raise ValueError(f"{name} must be a finite number >= 0, got {value!r}")
    val = float(value)
    if not math.isfinite(val) or val < 0.0:
        raise ValueError(f"{name} must be >= 0 and finite, got {val}")
    return val


def validate_beta(name: str, value: Any) -> float:
    """Validate a decay/momentum hyperparameter in [0.0, 1.0)."""
    if isinstance(value, bool) or not isinstance(value, (int, float, np.number)):
        raise ValueError(f"{name} must be in [0.0, 1.0), got {value!r}")
    val = float(value)
    if not math.isfinite(val) or val < 0.0 or val >= 1.0:
        raise ValueError(f"{name} must be in [0.0, 1.0), got {val}")
    return val


def validate_vector(
    name: str, x: Any, expected_dim: int | None = None
) -> np.ndarray:
    """Validate a 1D finite float64 NumPy vector."""
    if isinstance(x, bool):
        raise ValueError(f"{name} must be a 1D numeric vector, got {x!r}")
    try:
        arr = np.asarray(x, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} could not be converted to float64 vector") from exc
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError(f"{name} must be a non-empty 1D vector, got shape {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} contains non-finite values")
    if expected_dim is not None and arr.size != expected_dim:
        raise ValueError(
            f"{name} expected dimension {expected_dim}, got {arr.size}"
        )
    return arr.copy()


class Objective(ABC):
    """Abstract base class for differentiable optimization objectives."""

    name: str

    @property
    @abstractmethod
    def dim(self) -> int:
        """Parameter vector dimension."""

    @property
    def x_star(self) -> np.ndarray | None:
        """Known global minimizer if available."""
        return None

    @property
    def f_star(self) -> float | None:
        """Known optimal objective value if available."""
        return None

    @abstractmethod
    def value(self, x: np.ndarray) -> float:
        """Evaluate objective f(x)."""

    @abstractmethod
    def grad(self, x: np.ndarray) -> np.ndarray:
        """Evaluate exact analytic gradient grad f(x)."""

    @abstractmethod
    def stochastic_grad(
        self, x: np.ndarray, rng: np.random.Generator, batch_size: int = 1
    ) -> np.ndarray:
        """Evaluate an unbiased stochastic/minibatch gradient estimate."""


class ConvexQuadraticObjective(Objective):
    """Strictly convex quadratic f(x) = 0.5 * (x - x*)^T A (x - x*) + offset."""

    def __init__(
        self,
        matrix_a: np.ndarray,
        x_star: np.ndarray | None = None,
        offset: float = 0.0,
        noise_std: float = 0.05,
        name: str = "convex_quadratic",
    ) -> None:
        mat = np.asarray(matrix_a, dtype=np.float64)
        if mat.ndim != 2 or mat.shape[0] == 0 or mat.shape[0] != mat.shape[1]:
            raise ValueError(
                f"matrix_a must be a non-empty square 2D matrix, got {mat.shape}"
            )
        if not np.all(np.isfinite(mat)):
            raise ValueError("matrix_a contains non-finite values")
        if not np.allclose(mat, mat.T, rtol=1e-10, atol=1e-12):
            raise ValueError("matrix_a must be symmetric")
        try:
            linalg.cholesky(mat, lower=True)
        except linalg.LinAlgError as exc:
            raise ValueError("matrix_a must be symmetric positive definite") from exc

        self._a = mat.copy()
        d = mat.shape[0]
        self._x_star = (
            np.zeros(d, dtype=np.float64)
            if x_star is None
            else validate_vector("x_star", x_star, expected_dim=d)
        )
        if isinstance(offset, bool) or not math.isfinite(float(offset)):
            raise ValueError(f"offset must be finite, got {offset!r}")
        self._offset = float(offset)
        self._noise_std = validate_non_negative_float("noise_std", noise_std)
        self.name = name

        eigs = linalg.eigvalsh(self._a)
        self._min_eig = float(eigs[0])
        self._max_eig = float(eigs[-1])

    @property
    def dim(self) -> int:
        return int(self._a.shape[0])

    @property
    def x_star(self) -> np.ndarray:
        return self._x_star.copy()

    @property
    def f_star(self) -> float:
        return self._offset

    @property
    def condition_number(self) -> float:
        return self._max_eig / self._min_eig

    @property
    def lipschitz_constant(self) -> float:
        return self._max_eig

    def value(self, x: np.ndarray) -> float:
        vec = validate_vector("x", x, expected_dim=self.dim)
        diff = vec - self._x_star
        return float(0.5 * diff @ (self._a @ diff) + self._offset)

    def grad(self, x: np.ndarray) -> np.ndarray:
        vec = validate_vector("x", x, expected_dim=self.dim)
        return self._a @ (vec - self._x_star)

    def stochastic_grad(
        self, x: np.ndarray, rng: np.random.Generator, batch_size: int = 1
    ) -> np.ndarray:
        if not isinstance(rng, np.random.Generator):
            raise ValueError("rng must be a numpy.random.Generator")
        b = validate_positive_int("batch_size", batch_size)
        exact = self.grad(x)
        if self._noise_std == 0.0:
            return exact
        scale = self._noise_std / math.sqrt(b)
        return exact + rng.normal(0.0, scale, size=self.dim)


def make_ill_conditioned_quadratic(
    dim: int = 2,
    condition_number: float = 10.0,
    x_star: np.ndarray | None = None,
    noise_std: float = 0.05,
) -> ConvexQuadraticObjective:
    """Create a diagonal-spectrum convex quadratic with exact condition number."""
    d = validate_positive_int("dim", dim)
    if d < 2:
        raise ValueError(f"dim must be >= 2 for ill-conditioned quadratic, got {d}")
    cond = validate_positive_float("condition_number", condition_number)
    if cond < 1.0:
        raise ValueError(f"condition_number must be >= 1.0, got {cond}")
    eigs = np.geomspace(1.0, cond, num=d)
    return ConvexQuadraticObjective(
        np.diag(eigs), x_star=x_star, noise_std=noise_std
    )


class LinearRegressionMSEObjective(Objective):
    """L2-regularized least-squares MSE: 0.5/n ||Xw - y||^2 + 0.5*l2*||w||^2."""

    def __init__(
        self,
        x_data: np.ndarray,
        y_data: np.ndarray,
        l2_reg: float = 0.0,
        name: str = "linear_regression_mse",
    ) -> None:
        x_arr = np.asarray(x_data, dtype=np.float64)
        y_arr = np.asarray(y_data, dtype=np.float64)
        if x_arr.ndim != 2 or x_arr.shape[0] == 0 or x_arr.shape[1] == 0:
            raise ValueError(f"x_data must be non-empty 2D array, got {x_arr.shape}")
        if y_arr.ndim != 1 or y_arr.shape[0] != x_arr.shape[0]:
            raise ValueError(
                f"y_data must be 1D with length {x_arr.shape[0]}, got {y_arr.shape}"
            )
        if not (np.all(np.isfinite(x_arr)) and np.all(np.isfinite(y_arr))):
            raise ValueError("x_data and y_data must be finite")

        self._x_data = x_arr.copy()
        self._y_data = y_arr.copy()
        self._n, self._d = self._x_data.shape
        self._l2 = validate_non_negative_float("l2_reg", l2_reg)
        self.name = name

        gram = (self._x_data.T @ self._x_data) / self._n + self._l2 * np.eye(self._d)
        rhs = (self._x_data.T @ self._y_data) / self._n
        try:
            self._x_star = linalg.solve(gram, rhs, assume_a="pos")
        except linalg.LinAlgError:
            self._x_star, *_ = linalg.lstsq(gram, rhs)
        self._f_star = self.value(self._x_star)

    @property
    def dim(self) -> int:
        return int(self._d)

    @property
    def n_samples(self) -> int:
        return int(self._n)

    @property
    def x_star(self) -> np.ndarray:
        return self._x_star.copy()

    @property
    def f_star(self) -> float:
        return float(self._f_star)

    def value(self, x: np.ndarray) -> float:
        w = validate_vector("x", x, expected_dim=self.dim)
        residual = self._x_data @ w - self._y_data
        mse = 0.5 * float(np.mean(residual * residual))
        reg = 0.5 * self._l2 * float(w @ w)
        return mse + reg

    def grad(self, x: np.ndarray) -> np.ndarray:
        w = validate_vector("x", x, expected_dim=self.dim)
        residual = self._x_data @ w - self._y_data
        return (self._x_data.T @ residual) / self._n + self._l2 * w

    def stochastic_grad(
        self, x: np.ndarray, rng: np.random.Generator, batch_size: int = 16
    ) -> np.ndarray:
        if not isinstance(rng, np.random.Generator):
            raise ValueError("rng must be a numpy.random.Generator")
        b = validate_positive_int("batch_size", batch_size)
        if b > self._n:
            raise ValueError(
                f"batch_size ({b}) cannot exceed n_samples ({self._n})"
            )
        w = validate_vector("x", x, expected_dim=self.dim)
        idx = rng.choice(self._n, size=b, replace=False)
        xb = self._x_data[idx]
        yb = self._y_data[idx]
        residual = xb @ w - yb
        return (xb.T @ residual) / b + self._l2 * w


def make_synthetic_linear_regression(
    n_samples: int = 200,
    dim: int = 4,
    noise_std: float = 0.1,
    l2_reg: float = 1e-2,
    seed: int = 0,
) -> LinearRegressionMSEObjective:
    """Generate a reproducible synthetic linear regression MSE objective."""
    n = validate_positive_int("n_samples", n_samples)
    d = validate_positive_int("dim", dim)
    sigma = validate_non_negative_float("noise_std", noise_std)
    reg = validate_non_negative_float("l2_reg", l2_reg)
    base_seed = validate_non_negative_int("seed", seed)

    rng = np.random.default_rng(np.random.SeedSequence(base_seed))
    x_data = rng.normal(0.0, 1.0, size=(n, d))
    w_true = rng.normal(0.0, 1.5, size=d)
    y_data = x_data @ w_true + rng.normal(0.0, sigma, size=n)
    return LinearRegressionMSEObjective(x_data, y_data, l2_reg=reg)


class RosenbrockObjective(Objective):
    """Generalized N-dimensional Rosenbrock benchmark (non-convex)."""

    def __init__(
        self,
        dim: int = 2,
        a: float = 1.0,
        b: float = 100.0,
        noise_std: float = 0.05,
        name: str = "rosenbrock",
    ) -> None:
        d = validate_positive_int("dim", dim)
        if d < 2:
            raise ValueError(f"Rosenbrock dim must be >= 2, got {d}")
        if isinstance(a, bool) or not math.isfinite(float(a)):
            raise ValueError(f"a must be finite, got {a!r}")
        self._dim = d
        self._a = float(a)
        self._b = validate_positive_float("b", b)
        self._noise_std = validate_non_negative_float("noise_std", noise_std)
        self.name = name

        self._x_star = np.full(d, self._a, dtype=np.float64)
        for i in range(1, d):
            self._x_star[i] = self._x_star[i - 1] ** 2

    @property
    def dim(self) -> int:
        return self._dim

    @property
    def x_star(self) -> np.ndarray:
        return self._x_star.copy()

    @property
    def f_star(self) -> float:
        return 0.0 if math.isclose(self._a, 1.0, abs_tol=1e-12) else self.value(self._x_star)

    def value(self, x: np.ndarray) -> float:
        vec = validate_vector("x", x, expected_dim=self._dim)
        t1 = self._a - vec[:-1]
        t2 = vec[1:] - vec[:-1] ** 2
        return float(np.sum(t1 * t1 + self._b * (t2 * t2)))

    def grad(self, x: np.ndarray) -> np.ndarray:
        vec = validate_vector("x", x, expected_dim=self._dim)
        g = np.zeros_like(vec)
        diff = vec[1:] - vec[:-1] ** 2
        g[:-1] += -2.0 * (self._a - vec[:-1]) - 4.0 * self._b * vec[:-1] * diff
        g[1:] += 2.0 * self._b * diff
        return g

    def stochastic_grad(
        self, x: np.ndarray, rng: np.random.Generator, batch_size: int = 1
    ) -> np.ndarray:
        if not isinstance(rng, np.random.Generator):
            raise ValueError("rng must be a numpy.random.Generator")
        b = validate_positive_int("batch_size", batch_size)
        exact = self.grad(x)
        if self._noise_std == 0.0:
            return exact
        scale = self._noise_std / math.sqrt(b)
        return exact + rng.normal(0.0, scale, size=self._dim)


def central_difference_grad(
    func: Callable[[np.ndarray], float],
    x: np.ndarray,
    eps: float = 1e-6,
) -> np.ndarray:
    """Compute central finite-difference gradient approximation."""
    point = validate_vector("x", x)
    step = validate_positive_float("eps", eps)
    grad_approx = np.zeros_like(point)
    for idx in range(point.size):
        pert = np.zeros_like(point)
        pert[idx] = step
        f_plus = float(func(point + pert))
        f_minus = float(func(point - pert))
        grad_approx[idx] = (f_plus - f_minus) / (2.0 * step)
    return grad_approx


@dataclass(frozen=True)
class GradientCheckResult:
    """Summary of a central finite-difference gradient verification check."""

    objective_name: str
    point: np.ndarray
    analytic_grad: np.ndarray
    numerical_grad: np.ndarray
    max_abs_error: float
    relative_error: float
    eps: float
    rtol: float
    atol: float
    passed: bool

    def to_dict(self) -> dict[str, Any]:
        """Convert gradient check result into JSON-serializable native Python types."""
        return {
            "objective": self.objective_name,
            "point": [float(v) for v in self.point],
            "analytic_grad": [float(v) for v in self.analytic_grad],
            "numerical_grad": [float(v) for v in self.numerical_grad],
            "max_abs_error": float(self.max_abs_error),
            "relative_error": float(self.relative_error),
            "eps": float(self.eps),
            "rtol": float(self.rtol),
            "atol": float(self.atol),
            "passed": bool(self.passed),
        }


def check_gradient(
    objective: Objective,
    x: np.ndarray,
    eps: float = 1e-6,
    rtol: float = 1e-5,
    atol: float = 1e-7,
) -> GradientCheckResult:
    """Verify objective.grad(x) against central finite differences."""
    point = validate_vector("x", x, expected_dim=objective.dim)
    step = validate_positive_float("eps", eps)
    rel_tol = validate_positive_float("rtol", rtol)
    abs_tol = validate_non_negative_float("atol", atol)

    analytic = objective.grad(point)
    numerical = central_difference_grad(objective.value, point, eps=step)
    diff = np.abs(analytic - numerical)
    max_abs = float(np.max(diff))
    denom = max(float(np.linalg.norm(analytic)), float(np.linalg.norm(numerical)), 1e-12)
    rel_err = float(np.linalg.norm(analytic - numerical) / denom)
    passed = bool(np.allclose(analytic, numerical, rtol=rel_tol, atol=abs_tol))

    return GradientCheckResult(
        objective_name=objective.name,
        point=point,
        analytic_grad=analytic,
        numerical_grad=numerical,
        max_abs_error=max_abs,
        relative_error=rel_err,
        eps=step,
        rtol=rel_tol,
        atol=abs_tol,
        passed=passed,
    )
