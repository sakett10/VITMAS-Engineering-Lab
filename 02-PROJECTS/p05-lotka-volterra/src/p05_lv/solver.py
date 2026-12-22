"""Lotka-Volterra predator-prey ODE solvers (Euler vs RK4) and invariant diagnostics."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import numpy as np
from scipy.integrate import solve_ivp


@dataclass(frozen=True)
class LotkaVolterraParams:
    """Lotka-Volterra model parameters and initial conditions (PDF defaults)."""

    alpha: float = 0.5
    beta: float = 0.02
    gamma: float = 0.3
    delta: float = 0.01
    x0: float = 40.0
    y0: float = 9.0

    def __post_init__(self) -> None:
        for name, val in (
            ("alpha", self.alpha),
            ("beta", self.beta),
            ("gamma", self.gamma),
            ("delta", self.delta),
            ("x0", self.x0),
            ("y0", self.y0),
        ):
            if isinstance(val, bool) or not math.isfinite(float(val)) or float(val) <= 0.0:
                raise ValueError(f"{name} must be finite and > 0, got {val!r}")


@dataclass(frozen=True)
class ODESolution:
    """Numerical ODE integration trajectory and invariant diagnostics."""

    method: str
    dt: float
    t_end: float
    t: np.ndarray
    x: np.ndarray
    y: np.ndarray
    hamiltonian: np.ndarray
    max_hamiltonian_drift: float

    def to_summary_dict(self) -> dict[str, Any]:
        """Serialize trajectory summary (no NaN/Infinity)."""
        return {
            "method": self.method,
            "dt": float(self.dt),
            "t_end": float(self.t_end),
            "n_steps": int(self.t.size - 1),
            "x_min": float(np.min(self.x)),
            "x_max": float(np.max(self.x)),
            "x_final": float(self.x[-1]),
            "y_min": float(np.min(self.y)),
            "y_max": float(np.max(self.y)),
            "y_final": float(self.y[-1]),
            "hamiltonian_initial": float(self.hamiltonian[0]),
            "max_hamiltonian_drift": float(self.max_hamiltonian_drift),
        }


def rhs(state: np.ndarray, params: LotkaVolterraParams) -> np.ndarray:
    """Lotka-Volterra vector field: dx/dt = alpha*x - beta*x*y, dy/dt = delta*x*y - gamma*y."""
    x_val = float(state[0])
    y_val = float(state[1])
    dx = params.alpha * x_val - params.beta * x_val * y_val
    dy = params.delta * x_val * y_val - params.gamma * y_val
    return np.array([dx, dy], dtype=np.float64)


def equilibrium_point(params: LotkaVolterraParams) -> tuple[float, float]:
    """Non-trivial coexistence equilibrium (x*, y*) = (gamma/delta, alpha/beta)."""
    return (params.gamma / params.delta, params.alpha / params.beta)


def hamiltonian_invariant(
    x: np.ndarray, y: np.ndarray, params: LotkaVolterraParams
) -> np.ndarray:
    """Exact conserved Lotka-Volterra quantity V(x,y) = delta*x - gamma*ln(x) + beta*y - alpha*ln(y)."""
    x_arr = np.asarray(x, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)
    if np.any(x_arr <= 0.0) or np.any(y_arr <= 0.0):
        raise ValueError("Populations must remain strictly positive for Hamiltonian invariant")
    return (
        params.delta * x_arr
        - params.gamma * np.log(x_arr)
        + params.beta * y_arr
        - params.alpha * np.log(y_arr)
    )


def _validate_time_grid(t_end: float, dt: float) -> np.ndarray:
    if isinstance(t_end, bool) or not math.isfinite(float(t_end)) or float(t_end) <= 0.0:
        raise ValueError(f"t_end must be > 0, got {t_end!r}")
    if isinstance(dt, bool) or not math.isfinite(float(dt)) or float(dt) <= 0.0:
        raise ValueError(f"dt must be > 0, got {dt!r}")
    n_steps = int(round(float(t_end) / float(dt)))
    if n_steps < 1:
        raise ValueError("t_end / dt must produce at least 1 step")
    return np.linspace(0.0, n_steps * float(dt), n_steps + 1, dtype=np.float64)


def solve_euler(
    params: LotkaVolterraParams, t_end: float = 100.0, dt: float = 0.01
) -> ODESolution:
    """Explicit forward Euler solver."""
    t_grid = _validate_time_grid(t_end, dt)
    n_pts = t_grid.size
    x = np.empty(n_pts, dtype=np.float64)
    y = np.empty(n_pts, dtype=np.float64)
    x[0] = params.x0
    y[0] = params.y0

    for i in range(n_pts - 1):
        deriv = rhs(np.array([x[i], y[i]]), params)
        x[i + 1] = x[i] + dt * deriv[0]
        y[i + 1] = y[i] + dt * deriv[1]

    ham = hamiltonian_invariant(x, y, params)
    drift = float(np.max(np.abs(ham - ham[0])))
    return ODESolution("euler", float(dt), float(t_grid[-1]), t_grid, x, y, ham, drift)


def solve_rk4(
    params: LotkaVolterraParams, t_end: float = 100.0, dt: float = 0.01
) -> ODESolution:
    """Classical 4th-order Runge-Kutta (RK4) solver."""
    t_grid = _validate_time_grid(t_end, dt)
    n_pts = t_grid.size
    x = np.empty(n_pts, dtype=np.float64)
    y = np.empty(n_pts, dtype=np.float64)
    x[0] = params.x0
    y[0] = params.y0

    for i in range(n_pts - 1):
        st = np.array([x[i], y[i]], dtype=np.float64)
        k1 = rhs(st, params)
        k2 = rhs(st + 0.5 * dt * k1, params)
        k3 = rhs(st + 0.5 * dt * k2, params)
        k4 = rhs(st + dt * k3, params)
        nxt = st + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        x[i + 1] = nxt[0]
        y[i + 1] = nxt[1]

    ham = hamiltonian_invariant(x, y, params)
    drift = float(np.max(np.abs(ham - ham[0])))
    return ODESolution("rk4", float(dt), float(t_grid[-1]), t_grid, x, y, ham, drift)


def step_refinement_study(
    params: LotkaVolterraParams,
    t_end: float = 20.0,
    dts: tuple[float, ...] = (0.04, 0.02, 0.01),
) -> dict[str, Any]:
    """Compare Euler and RK4 final-state errors against high-precision SciPy DOP853."""
    ref = solve_ivp(
        lambda _t, s: rhs(s, params),
        (0.0, t_end),
        [params.x0, params.y0],
        method="DOP853",
        rtol=1e-12,
        atol=1e-14,
    )
    ref_final = ref.y[:, -1]

    euler_errs: list[float] = []
    rk4_errs: list[float] = []
    for dt in dts:
        e_sol = solve_euler(params, t_end=t_end, dt=dt)
        r_sol = solve_rk4(params, t_end=t_end, dt=dt)
        euler_errs.append(float(np.linalg.norm(np.array([e_sol.x[-1], e_sol.y[-1]]) - ref_final)))
        rk4_errs.append(float(np.linalg.norm(np.array([r_sol.x[-1], r_sol.y[-1]]) - ref_final)))

    euler_orders = [math.log2(euler_errs[i] / euler_errs[i + 1]) for i in range(len(dts) - 1)]
    rk4_orders = [math.log2(rk4_errs[i] / rk4_errs[i + 1]) for i in range(len(dts) - 1)]
    return {
        "t_end": float(t_end),
        "dts": [float(d) for d in dts],
        "euler_errors": euler_errs,
        "rk4_errors": rk4_errs,
        "euler_observed_orders": euler_orders,
        "rk4_observed_orders": rk4_orders,
    }
