"""Tests for P02 3-LR and unscaled-vs-standardized comparison study."""

from __future__ import annotations

import json
from pathlib import Path

from p02_gd.lr_scaling_study import main, run_lr_and_scaling_study

_PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


def test_lr_and_scaling_study_behaviors() -> None:
    """Verify 3-LR ordering, standardized > unscaled, and 1D regression R2."""
    study = run_lr_and_scaling_study(seed=42, max_iters=300)
    lr_exp = study["lr_experiment"]
    sc_exp = study["scaling_experiment"]

    assert lr_exp["well_suited"]["diverged"] is False
    assert lr_exp["too_small"]["diverged"] is False
    assert lr_exp["too_large"]["diverged"] is True
    assert lr_exp["well_suited"]["loss_final"] < lr_exp["too_small"]["loss_final"]

    assert sc_exp["unscaled_unstable_lr_0.01"]["diverged"] is True
    assert sc_exp["standardized_lr_0.1"]["loss_final"] < sc_exp["unscaled_safe_lr_5e-5"]["loss_final"]
    assert study["regression_1d"]["metrics"]["r2"] > 0.90


def test_lr_scaling_cli_outputs_strict_json_and_png(tmp_path: Path) -> None:
    """CLI writes strict JSON (no NaN/Infinity) and valid non-empty PNG."""
    rc = main(["--seed", "42", "--max-iters", "200", "--output-dir", str(tmp_path)])
    assert rc == 0

    json_file = tmp_path / "lr_scaling_summary.json"
    png_file = tmp_path / "lr_scaling_comparison.png"
    assert json_file.is_file()
    assert png_file.is_file()

    def _reject_nan(val: str) -> None:
        raise ValueError(f"Invalid JSON constant: {val}")

    payload = json.loads(json_file.read_text(encoding="utf-8"), parse_constant=_reject_nan)
    assert payload["metadata"]["seed"] == 42

    raw_png = png_file.read_bytes()
    assert len(raw_png) > 10_000
    assert raw_png[:8] == _PNG_MAGIC
