"""Unit and convergence-order tests for P05 Lotka-Volterra."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from p05_lv.cli import main
from p05_lv.solver import (
    LotkaVolterraParams,
    equilibrium_point,
    solve_euler,
    solve_rk4,
    step_refinement_study,
)

_PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


def test_equilibrium_fixed_point_and_positivity() -> None:
    """Coexistence equilibrium remains stationary and PDF trajectory stays positive."""
    params = LotkaVolterraParams()
    eq_x, eq_y = equilibrium_point(params)
    assert (eq_x, eq_y) == (30.0, 25.0)

    eq_params = LotkaVolterraParams(x0=eq_x, y0=eq_y)
    sol_eq = solve_rk4(eq_params, t_end=10.0, dt=0.01)
    assert np.allclose(sol_eq.x, eq_x, atol=1e-12)
    assert np.allclose(sol_eq.y, eq_y, atol=1e-12)

    rk4 = solve_rk4(params, t_end=100.0, dt=0.01)
    euler = solve_euler(params, t_end=100.0, dt=0.01)
    assert np.all(rk4.x > 0.0) and np.all(rk4.y > 0.0)
    assert np.all(euler.x > 0.0) and np.all(euler.y > 0.0)
    assert rk4.max_hamiltonian_drift < 1e-7
    assert rk4.max_hamiltonian_drift < euler.max_hamiltonian_drift * 1e-5


def test_step_refinement_orders_euler_and_rk4() -> None:
    """Step halving confirms O(h) Euler (~1.0) and O(h^4) RK4 (~4.0)."""
    params = LotkaVolterraParams()
    ref = step_refinement_study(params, t_end=20.0, dts=(0.04, 0.02, 0.01))
    assert all(0.9 <= o <= 1.15 for o in ref["euler_observed_orders"])
    assert all(3.8 <= o <= 4.2 for o in ref["rk4_observed_orders"])


def test_invalid_inputs_raise_value_error() -> None:
    """Non-positive parameters or step sizes raise ValueError."""
    with pytest.raises(ValueError):
        LotkaVolterraParams(alpha=0.0)
    with pytest.raises(ValueError):
        LotkaVolterraParams(x0=-1.0)
    with pytest.raises(ValueError):
        solve_rk4(LotkaVolterraParams(), t_end=0.0, dt=0.01)
    with pytest.raises(ValueError):
        solve_euler(LotkaVolterraParams(), t_end=10.0, dt=0.0)


def test_cli_outputs_strict_json_and_pngs(tmp_path: Path) -> None:
    """CLI writes strict JSON (no NaN/Infinity) and valid non-empty PNGs."""
    out_json = tmp_path / "summary.json"
    rc = main(["--t-end", "50.0", "--dt", "0.01", "--output", str(out_json)])
    assert rc == 0
    assert out_json.is_file()

    def _reject_nan(val: str) -> None:
        raise ValueError(f"Invalid JSON constant: {val}")

    payload = json.loads(out_json.read_text(encoding="utf-8"), parse_constant=_reject_nan)
    assert payload["metadata"]["params"]["x0"] == 40.0

    for name in ("population_vs_time.png", "phase_portrait.png"):
        img = tmp_path / name
        assert img.is_file()
        raw = img.read_bytes()
        assert len(raw) > 10_000
        assert raw[:8] == _PNG_MAGIC
