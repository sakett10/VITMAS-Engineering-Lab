"""Schema-validated environmental dataset loader and deterministic synthetic fixture."""

from __future__ import annotations

import csv
from dataclasses import dataclass
import math
from pathlib import Path
from typing import Any

import numpy as np


def validate_positive_int(name: str, value: Any) -> int:
    """Validate integer >= 1 (explicitly rejecting booleans)."""
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer >= 1, got {value!r}")
    iv = int(value)
    if iv < 1:
        raise ValueError(f"{name} must be >= 1, got {iv}")
    return iv


def validate_non_negative_int(name: str, value: Any) -> int:
    """Validate integer >= 0 (explicitly rejecting booleans)."""
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer >= 0, got {value!r}")
    iv = int(value)
    if iv < 0:
        raise ValueError(f"{name} must be >= 0, got {iv}")
    return iv


@dataclass(frozen=True)
class EnvironmentalSchema:
    """Expected tabular schema for environmental monitoring data."""

    group_col: str = "station_id"
    time_col: str = "timestamp_idx"
    target_col: str = "pm25_ug_m3"
    feature_cols: tuple[str, ...] = (
        "temp_c",
        "rel_humidity_pct",
        "wind_speed_ms",
        "pressure_hpa",
        "no2_ppb",
        "noise_feature",
    )


@dataclass(frozen=True)
class EnvironmentalDataset:
    """Validated environmental tabular dataset with group and time indices."""

    features: np.ndarray
    target: np.ndarray
    groups: np.ndarray
    timestamps: np.ndarray
    feature_names: tuple[str, ...]
    target_name: str
    provenance: str
    allow_feature_nans: bool = False

    def __post_init__(self) -> None:
        x = np.asarray(self.features, dtype=np.float64)
        y = np.asarray(self.target, dtype=np.float64)
        g = np.asarray(self.groups, dtype=object)
        t = np.asarray(self.timestamps, dtype=np.int64)

        if x.ndim != 2 or x.shape[0] == 0 or x.shape[1] == 0:
            raise ValueError(f"features must be a non-empty 2D array, got {x.shape}")
        n_rows, n_cols = x.shape
        if y.ndim != 1 or y.shape[0] != n_rows:
            raise ValueError(f"target must be 1D of length {n_rows}, got {y.shape}")
        if g.ndim != 1 or g.shape[0] != n_rows:
            raise ValueError(f"groups must be 1D of length {n_rows}, got {g.shape}")
        if t.ndim != 1 or t.shape[0] != n_rows:
            raise ValueError(f"timestamps must be 1D of length {n_rows}, got {t.shape}")

        if len(self.feature_names) != n_cols or len(set(self.feature_names)) != n_cols:
            raise ValueError("feature_names must be unique and match feature column count")
        if not self.target_name:
            raise ValueError("target_name must be non-empty")

        if np.any(np.isinf(x)):
            raise ValueError("features contain +/-inf values")
        if not self.allow_feature_nans and np.any(np.isnan(x)):
            raise ValueError("features contain NaN values while allow_feature_nans=False")
        if np.any(np.all(np.isnan(x), axis=0)):
            raise ValueError("features contain an all-NaN column")
        if not np.all(np.isfinite(y)):
            raise ValueError("target contains NaN or +/-inf values")
        if any(grp is None or str(grp).strip() == "" for grp in g):
            raise ValueError("groups contain empty or None identifiers")

        object.__setattr__(self, "features", x.copy())
        object.__setattr__(self, "target", y.copy())
        object.__setattr__(self, "groups", g.copy())
        object.__setattr__(self, "timestamps", t.copy())

    @property
    def n_samples(self) -> int:
        return int(self.features.shape[0])

    @property
    def n_features(self) -> int:
        return int(self.features.shape[1])


def _parse_float(raw: Any, col: str, row_idx: int, *, allow_nan: bool) -> float:
    if raw is None:
        if allow_nan:
            return math.nan
        raise ValueError(f"Missing value in column '{col}' at row {row_idx}")
    text = str(raw).strip()
    if text == "" or text.lower() in {"na", "nan", "null", "none"}:
        if allow_nan:
            return math.nan
        raise ValueError(f"Missing/NaN value in column '{col}' at row {row_idx}")
    try:
        val = float(text)
    except ValueError as exc:
        raise ValueError(
            f"Non-numeric value {raw!r} in column '{col}' at row {row_idx}"
        ) from exc
    if math.isinf(val) or (math.isnan(val) and not allow_nan):
        raise ValueError(f"Invalid float {val} in column '{col}' at row {row_idx}")
    return val


def load_environmental_csv(
    path: Path,
    schema: EnvironmentalSchema | None = None,
    *,
    allow_feature_nans: bool = False,
) -> EnvironmentalDataset:
    """Load and strictly validate an environmental CSV file."""
    src = Path(path)
    if not src.is_file():
        raise FileNotFoundError(f"Dataset CSV not found: {src}")
    sch = EnvironmentalSchema() if schema is None else schema

    with src.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError(f"CSV file '{src}' has no header row")
        required = {sch.group_col, sch.time_col, sch.target_col, *sch.feature_cols}
        missing = sorted(required - set(reader.fieldnames))
        if missing:
            raise ValueError(f"CSV '{src}' missing required columns: {missing}")

        rows = list(reader)
        if not rows:
            raise ValueError(f"CSV '{src}' contains 0 data rows")

    feats = np.empty((len(rows), len(sch.feature_cols)), dtype=np.float64)
    target = np.empty(len(rows), dtype=np.float64)
    groups = np.empty(len(rows), dtype=object)
    timestamps = np.empty(len(rows), dtype=np.int64)

    for i, row in enumerate(rows):
        grp = str(row[sch.group_col]).strip()
        if not grp:
            raise ValueError(f"Empty group '{sch.group_col}' at row {i}")
        groups[i] = grp

        try:
            t_val = int(str(row[sch.time_col]).strip())
        except ValueError as exc:
            raise ValueError(
                f"Invalid integer timestamp {row[sch.time_col]!r} at row {i}"
            ) from exc
        timestamps[i] = t_val
        target[i] = _parse_float(row[sch.target_col], sch.target_col, i, allow_nan=False)
        for j, col in enumerate(sch.feature_cols):
            feats[i, j] = _parse_float(row[col], col, i, allow_nan=allow_feature_nans)

    return EnvironmentalDataset(
        features=feats,
        target=target,
        groups=groups,
        timestamps=timestamps,
        feature_names=sch.feature_cols,
        target_name=sch.target_col,
        provenance=f"LOCAL_CSV:{src.name}",
        allow_feature_nans=allow_feature_nans,
    )


def load_environmental_file(
    path: Path,
    schema: EnvironmentalSchema | None = None,
    *,
    allow_feature_nans: bool = False,
) -> EnvironmentalDataset:
    """Load and validate an environmental CSV or Parquet dataset."""
    src = Path(path)
    suffix = src.suffix.lower()
    if suffix == ".csv":
        return load_environmental_csv(
            src, schema=schema, allow_feature_nans=allow_feature_nans
        )
    if suffix == ".parquet":
        try:
            import pyarrow.parquet as pq  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError(
                "Parquet loading requires optional 'pyarrow', which is not installed"
            ) from exc
        sch = EnvironmentalSchema() if schema is None else schema
        table = pq.read_table(src)
        col_names = set(table.column_names)
        required = {sch.group_col, sch.time_col, sch.target_col, *sch.feature_cols}
        missing = sorted(required - col_names)
        if missing:
            raise ValueError(f"Parquet '{src}' missing required columns: {missing}")
        data = table.to_pydict()
        feats = np.column_stack(
            [np.asarray(data[c], dtype=np.float64) for c in sch.feature_cols]
        )
        return EnvironmentalDataset(
            features=feats,
            target=np.asarray(data[sch.target_col], dtype=np.float64),
            groups=np.asarray(data[sch.group_col], dtype=object),
            timestamps=np.asarray(data[sch.time_col], dtype=np.int64),
            feature_names=sch.feature_cols,
            target_name=sch.target_col,
            provenance=f"LOCAL_PARQUET:{src.name}",
            allow_feature_nans=allow_feature_nans,
        )
    raise ValueError(f"Unsupported dataset format '{suffix}'; expected .csv or .parquet")


def generate_synthetic_env_dataset(
    n_stations: int = 8,
    steps_per_station: int = 45,
    seed: int = 42,
    *,
    missing_rate: float = 0.0,
) -> EnvironmentalDataset:
    """Generate a deterministic synthetic environmental dataset for testing/baselines."""
    n_grp = validate_positive_int("n_stations", n_stations)
    if n_grp < 2:
        raise ValueError(f"n_stations must be >= 2, got {n_grp}")
    n_steps = validate_positive_int("steps_per_station", steps_per_station)
    if n_steps < 2:
        raise ValueError(f"steps_per_station must be >= 2, got {n_steps}")
    base_seed = validate_non_negative_int("seed", seed)
    if isinstance(missing_rate, bool) or not isinstance(missing_rate, (int, float, np.number)):
        raise ValueError(f"missing_rate must be in [0.0, 0.5), got {missing_rate!r}")
    miss_p = float(missing_rate)
    if not math.isfinite(miss_p) or miss_p < 0.0 or miss_p >= 0.5:
        raise ValueError(f"missing_rate must be in [0.0, 0.5), got {miss_p}")

    rng = np.random.default_rng(np.random.SeedSequence(base_seed))
    schema = EnvironmentalSchema()
    total_rows = n_grp * n_steps

    station_offsets = rng.normal(0.0, 1.5, size=n_grp)
    groups = np.empty(total_rows, dtype=object)
    timestamps = np.empty(total_rows, dtype=np.int64)
    feats = np.empty((total_rows, len(schema.feature_cols)), dtype=np.float64)
    target = np.empty(total_rows, dtype=np.float64)

    row = 0
    for s_idx in range(n_grp):
        station_name = f"STN_{s_idx + 1:02d}"
        for t in range(n_steps):
            seasonal = math.sin(2.0 * math.pi * t / max(n_steps, 12))
            temp_c = 22.0 + 4.5 * seasonal + rng.normal(0.0, 1.5)
            rel_humidity = float(np.clip(58.0 - 8.0 * seasonal + rng.normal(0.0, 6.0), 15.0, 95.0))
            wind_speed = float(np.clip(3.2 + rng.normal(0.0, 1.1), 0.3, 12.0))
            pressure = 1013.0 + rng.normal(0.0, 4.0)
            no2_ppb = float(np.clip(26.0 + 3.0 * station_offsets[s_idx] + rng.normal(0.0, 5.5), 2.0, 80.0))
            noise_feat = rng.normal(0.0, 1.0)

            pm25 = (
                12.0
                + 0.85 * no2_ppb
                - 2.6 * wind_speed
                + 0.14 * rel_humidity
                + 0.25 * temp_c
                + 0.04 * (pressure - 1013.0)
                + station_offsets[s_idx]
                + rng.normal(0.0, 1.4)
            )

            groups[row] = station_name
            timestamps[row] = t
            feats[row] = [temp_c, rel_humidity, wind_speed, pressure, no2_ppb, noise_feat]
            target[row] = pm25
            row += 1

    allow_nans = miss_p > 0.0
    if allow_nans:
        mask = rng.random(feats.shape) < miss_p
        feats[mask] = math.nan

    return EnvironmentalDataset(
        features=feats,
        target=target,
        groups=groups,
        timestamps=timestamps,
        feature_names=schema.feature_cols,
        target_name=schema.target_col,
        provenance="SYNTHETIC_FIXTURE_ONLY",
        allow_feature_nans=allow_nans,
    )
