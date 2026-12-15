"""Generate the two submission files from the persisted model.

* validation_predictions.csv: filled from data/validation_predictions_template.csv, keeping the
  template's exact ID order; predictions are joined on load_id (never by row position).
* data/december_chart_inputs.csv: predicted_rate filled in place; all other columns and their
  order are preserved. The script is idempotent (re-running overwrites predicted_rate only).

Usage: python -m src.predict
"""
from __future__ import annotations

import joblib
import numpy as np
import pandas as pd

from . import config
from .data import DECEMBER_COLUMNS, clean_inputs, load_december, load_validation


def load_artifact(path=config.MODEL_PATH):
    art = joblib.load(path)
    return art["model"], art["feature_builder"], art["meta"]


def predict_frame(model, fb, frame: pd.DataFrame) -> np.ndarray:
    X = fb.transform(clean_inputs(frame))
    pred = np.exp(model.predict(X))
    if not np.isfinite(pred).all() or (pred <= 0).any():
        raise ValueError("non-finite or non-positive predictions produced")
    return pred


def predict_validation(model, fb) -> pd.DataFrame:
    val = load_validation()
    preds = pd.Series(predict_frame(model, fb, val), index=val["load_id"].to_numpy())
    template = pd.read_csv(config.TEMPLATE_PATH)
    if list(template.columns) != ["load_id", "predicted_rate"]:
        raise ValueError("unexpected template columns")
    if set(template.load_id) != set(preds.index) or len(template) != len(preds):
        raise ValueError("template IDs do not match validation.csv IDs")
    out = template[["load_id"]].copy()
    out["predicted_rate"] = out["load_id"].map(preds).round(2)
    out.to_csv(config.PREDICTIONS_PATH, index=False)
    return out


def predict_december(model, fb) -> pd.DataFrame:
    dec = load_december()
    inputs = dec.drop(columns=["predicted_rate"])
    dec["predicted_rate"] = np.round(predict_frame(model, fb, inputs), 2)
    dec = dec[DECEMBER_COLUMNS]
    dec.to_csv(config.DECEMBER_PATH, index=False)
    return dec


def main():
    model, fb, meta = load_artifact()
    v = predict_validation(model, fb)
    d = predict_december(model, fb)
    print(f"validation_predictions.csv: {len(v):,} rows | min {v.predicted_rate.min():.2f} | "
          f"median {v.predicted_rate.median():.2f} | max {v.predicted_rate.max():.2f}")
    print("December predictions:")
    print(d[["date", "predicted_rate"]].to_string(index=False))


if __name__ == "__main__":
    main()
