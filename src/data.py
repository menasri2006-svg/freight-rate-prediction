"""Loading, schema validation and cleaning of the raw CSV files."""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config

INPUT_COLUMNS = [
    "load_id", "pickup", "delivery", "pickup_lat", "pickup_lon", "delivery_lat",
    "delivery_lon", "distance", "equipment", "weight", "date", "market_index", "quote_signal",
]
TRAIN_COLUMNS = INPUT_COLUMNS + [config.TARGET]
DECEMBER_COLUMNS = ["pickup", "delivery", "distance", "equipment", "weight", "date", "predicted_rate"]
EQUIPMENT_LEVELS = ["Dry Van", "Flatbed", "Reefer"]


class SchemaError(ValueError):
    pass


def validate_schema(df: pd.DataFrame, expected: list[str], name: str) -> None:
    if list(df.columns) != expected:
        raise SchemaError(f"{name}: expected columns {expected}, got {list(df.columns)}")
    if "load_id" in df and df["load_id"].duplicated().any():
        raise SchemaError(f"{name}: duplicate load_id values")
    unknown = set(df["equipment"].dropna()) - set(EQUIPMENT_LEVELS)
    if unknown:
        raise SchemaError(f"{name}: unknown equipment types {unknown}")
    for col in ["distance"]:
        if df[col].isna().any() or (df[col] <= 0).any():
            raise SchemaError(f"{name}: {col} must be present and positive")


def load_train() -> pd.DataFrame:
    df = pd.read_csv(config.TRAIN_PATH)
    validate_schema(df, TRAIN_COLUMNS, "train_test.csv")
    if df[config.TARGET].isna().any() or (df[config.TARGET] <= 0).any():
        raise SchemaError("train_test.csv: target must be present and positive")
    df["date"] = pd.to_datetime(df["date"])
    return df


def load_validation() -> pd.DataFrame:
    df = pd.read_csv(config.VALIDATION_PATH)
    validate_schema(df, INPUT_COLUMNS, "validation.csv")
    df["date"] = pd.to_datetime(df["date"])
    return df


def load_december() -> pd.DataFrame:
    df = pd.read_csv(config.DECEMBER_PATH)
    if list(df.columns) != DECEMBER_COLUMNS:
        raise SchemaError(f"december_chart_inputs.csv: unexpected columns {list(df.columns)}")
    return df


def clean_inputs(df: pd.DataFrame) -> pd.DataFrame:
    """Input-side cleaning that is applied identically to train, validation and December rows.

    * weight < 0  -> sign error; abs() restores it (EDA: negative weights mirror the positive
      distribution and their rates behave exactly like |weight|).
    * weight NaN  -> kept as NaN (gradient boosting handles it natively) + explicit flag.
    * market_index NaN -> handled by the date-level market calendar (features.py).
    """
    out = df.copy()
    w = pd.to_numeric(out["weight"], errors="coerce")
    out["weight_was_negative"] = (w < 0).astype(np.int8)
    out["weight_missing"] = w.isna().astype(np.int8)
    out["weight"] = w.abs()
    return out


def flag_label_outliers(df: pd.DataFrame, threshold: float = config.LABEL_OUTLIER_LOG_THRESHOLD) -> pd.Series:
    """Flag corrupted target values using a robust, label-only expectation.

    Expected log-rate = equipment-specific quadratic in log(distance) + lane median residual +
    date median residual. Everything is computed with medians so the ~1.4% corrupted labels do
    not distort the reference. Only used to filter *training* rows (never prediction rows).
    """
    d = df.copy()
    y = np.log(d[config.TARGET].to_numpy())
    ld = np.log(d["distance"].to_numpy())
    X = np.column_stack([np.ones(len(d)), ld, ld ** 2] + [
        (d["equipment"] == e).to_numpy(float) for e in EQUIPMENT_LEVELS[1:]
    ])
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    res = pd.Series(y - X @ beta, index=d.index)
    # one robust refit without gross residuals
    keep = (res - res.median()).abs() < 1.0
    beta, *_ = np.linalg.lstsq(X[keep.to_numpy()], y[keep.to_numpy()], rcond=None)
    res = pd.Series(y - X @ beta, index=d.index)
    lane = d["pickup"] + ">" + d["delivery"]
    lane_n = res.groupby(lane).transform("size")
    lane_med = res.groupby(lane).transform("median").where(lane_n >= 3, 0.0)  # sparse lanes: no lane offset
    res = res - lane_med
    res = res - res.groupby(d["date"]).transform("median")
    return res.abs() > threshold
