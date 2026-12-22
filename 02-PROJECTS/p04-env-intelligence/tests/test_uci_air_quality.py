"""Tests for UCI Air Quality (ID 360) ingestion, classification, and SHAP/LIME XAI."""

from __future__ import annotations

import json
import math
from pathlib import Path

from p04_env.uci_air_quality import load_uci_air_quality, main, run_uci_pipeline

_PNG_MAGIC = b"\x89PNG\r\n\x1a\n"
_CSV_PATH = Path(__file__).resolve().parents[1] / "data" / "AirQualityUCI.csv"


def test_uci_ingestion_time_features_and_sentinels() -> None:
    """UCI loader parses semicolon/comma decimals, drops NMHC, extracts >=2 time features."""
    ds = load_uci_air_quality(_CSV_PATH)
    assert ds.n_samples > 7000
    assert "NMHC(GT)" in ds.dropped_columns
    for t_col in ("hour", "month", "season", "is_weekend"):
        assert t_col in ds.feature_names
    assert set(ds.target.tolist()) <= {0, 1}


def test_uci_pipeline_imbalance_tuning_and_xai(tmp_path: Path) -> None:
    """Chronological split, train-only balancing, F1/ROC-AUC, SHAP, and LIME pass."""
    rc = main(["--csv", str(_CSV_PATH), "--output-dir", str(tmp_path), "--seed", "42"])
    assert rc == 0

    summary_file = tmp_path / "uci_summary.json"
    assert summary_file.is_file()

    def _reject_nan(val: str) -> None:
        raise ValueError(f"Invalid JSON constant: {val}")

    payload = json.loads(summary_file.read_text(encoding="utf-8"), parse_constant=_reject_nan)
    bal = payload["class_balance"]
    assert bal["train_before"]["pos_1"] < bal["train_before"]["neg_0"]
    assert bal["train_after"]["pos_1"] == bal["train_after"]["neg_0"]

    ev = payload["test_evaluation"]
    assert 0.5 < ev["f1_score"] <= 1.0
    assert 0.7 < ev["roc_auc"] <= 1.0
    assert sum(sum(r) for r in ev["confusion_matrix"]) == payload["metadata"]["split_sizes"]["test"]

    locals_xai = payload["explainability"]["local_explanations"]
    assert len(locals_xai) == 2
    for loc in locals_xai:
        assert math.isclose(loc["shap_sum_check"], loc["predicted_prob"], abs_tol=0.18)
        assert "local_fidelity_r2" in loc["lime"]

    for name in ("uci_eda.png", "uci_evaluation.png", "uci_shap_lime.png"):
        img = tmp_path / name
        assert img.is_file()
        raw = img.read_bytes()
        assert len(raw) > 10_000
        assert raw[:8] == _PNG_MAGIC
