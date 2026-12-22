"""Plotting smoke and CLI flag tests for P03 Graph Algorithm Laboratory."""

from __future__ import annotations

from pathlib import Path

import pytest

from p03_graph.cli import main
from p03_graph.plotting import generate_plots_from_summary

_PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


def test_cli_generates_non_empty_pngs(tmp_path: Path) -> None:
    """Default CLI run creates summary.json and both valid non-empty PNG figures."""
    summary_path = tmp_path / "summary.json"
    rc = main(["--seed", "42", "--output", str(summary_path)])
    assert rc == 0
    assert summary_path.is_file()

    for name in ("oracle_parity.png", "runtime_scaling.png"):
        img = tmp_path / name
        assert img.is_file()
        raw = img.read_bytes()
        assert len(raw) > 10_000
        assert raw[:8] == _PNG_MAGIC


def test_no_plots_and_from_summary_flags(tmp_path: Path) -> None:
    """--no-plots skips PNGs; --from-summary renders them from summary.json alone."""
    summary_path = tmp_path / "summary.json"
    rc_no_plots = main(["--seed", "42", "--output", str(summary_path), "--no-plots"])
    assert rc_no_plots == 0
    assert summary_path.is_file()
    assert not (tmp_path / "oracle_parity.png").exists()
    assert not (tmp_path / "runtime_scaling.png").exists()

    rc_from_json = main(["--from-summary", str(summary_path)])
    assert rc_from_json == 0
    for name in ("oracle_parity.png", "runtime_scaling.png"):
        img = tmp_path / name
        assert img.is_file()
        assert img.read_bytes()[:8] == _PNG_MAGIC


def test_plotting_invalid_summary_raises_value_error(tmp_path: Path) -> None:
    """Malformed summary dicts raise ValueError instead of silently plotting."""
    with pytest.raises(ValueError):
        generate_plots_from_summary({}, tmp_path)

    with pytest.raises(ValueError):
        generate_plots_from_summary({"metadata": {}, "oracle_checks": {}}, tmp_path)
