"""Regression metrics used throughout (all computed in dollar space)."""
from __future__ import annotations

import numpy as np
import pandas as pd


def metrics(y_true, y_pred) -> dict:
    y_true = np.asarray(y_true, float)
    y_pred = np.asarray(y_pred, float)
    err = y_pred - y_true
    ss_res = np.sum(err ** 2)
    ss_tot = np.sum((y_true - y_true.mean()) ** 2)
    return {
        "MAE": float(np.mean(np.abs(err))),
        "RMSE": float(np.sqrt(np.mean(err ** 2))),
        "R2": float(1 - ss_res / ss_tot),
        "MedAE": float(np.median(np.abs(err))),
        "MAPE_%": float(np.mean(np.abs(err) / y_true) * 100),
        "Bias_%": float((np.sum(y_pred) / np.sum(y_true) - 1) * 100),
    }


def metrics_table(y_true, y_pred, clean_mask) -> dict:
    """Metrics on all held-out rows and on rows whose label is not a flagged data-entry error."""
    allm = {f"{k}": v for k, v in metrics(y_true, y_pred).items()}
    cm = {f"clean_{k}": v for k, v in metrics(np.asarray(y_true)[clean_mask], np.asarray(y_pred)[clean_mask]).items()}
    return {**allm, **cm}


def grouped_errors(df: pd.DataFrame, by: str, y="y", p="pred") -> pd.DataFrame:
    g = df.assign(ae=(df[p] - df[y]).abs(), ape=(df[p] - df[y]).abs() / df[y] * 100,
                  bias=(df[p] - df[y]) / df[y] * 100)
    return g.groupby(by, observed=True).agg(n=("ae", "size"), MAE=("ae", "mean"),
                                            MAPE_pct=("ape", "mean"), median_bias_pct=("bias", "median")).round(2)
