"""Plotting smoke and artifact tests for P02 Gradient Descent Laboratory."""

from __future__ import annotations

from pathlib import Path

import pytest

from p02_gd.cli import main
from p02_gd.plotting import generate_plots_from_summary

_PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


def test_cli_generates_non_empty_pngs(tmp_path: Path) -> None:
    """Default CLI run creates summary.json and both valid non-empty PNG figures."""
    summary_path = tmp_path / "summary.json"
    rc = main(["--seed", "42", "--max-iters", "200", "--output", str(summary_path)])
    assert rc == 0
    assert summary_path.is_file()

    for name in ("convergence_curves.png", "rosenbrock_trajectories.png"):
        img = tmp_path / name
        assert img.is_file()
        raw = img.read_bytes()
        assert len(raw) > 10_000
        assert raw[:8] == _PNG_MAGIC


def test_generate_plots_from_existing_json_and_no_plots_flag(tmp_path: Path) -> None:
    """--no-plots skips PNGs; --from-summary renders them from summary.json alone."""
    summary_path = tmp_path / "summary.json"
    rc_no_plots = main(
        ["--seed", "42", "--max-iters", "200", "--output", str(summary_path), "--no-plots"]
    )
    assert rc_no_plots == 0
    assert summary_path.is_file()
    assert not (tmp_path / "convergence_curves.png").exists()
    assert not (tmp_path / "rosenbrock_trajectories.png").exists()

    rc_from_json = main(["--from-summary", str(summary_path)])
    assert rc_from_json == 0
    for name in ("convergence_curves.png", "rosenbrock_trajectories.png"):
        img = tmp_path / name
        assert img.is_file()
        assert img.read_bytes()[:8] == _PNG_MAGIC


def test_plotting_invalid_summary_raises_value_error(tmp_path: Path) -> None:
    """Malformed summary dicts raise ValueError instead of silently plotting."""
    with pytest.raises(ValueError):
        generate_plots_from_summary({}, tmp_path)

    with pytest.raises(ValueError):
        generate_plots_from_summary({"metadata": {}, "benchmarks": {}}, tmp_path)
