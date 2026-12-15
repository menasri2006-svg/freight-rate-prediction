"""Pipeline checks: schema, cleaning, feature consistency, leakage guards, model artefact and
submission-file integrity. Run with:  python -m pytest -q
(Output-file tests require `python -m src.train && python -m src.predict` to have been run.)
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src import config
from src.data import (DECEMBER_COLUMNS, SchemaError, clean_inputs, flag_label_outliers, load_december,
                      load_train, load_validation, validate_schema, INPUT_COLUMNS)
from src.features import BASE_FEATURES, FeatureBuilder


@pytest.fixture(scope="module")
def train():
    return load_train()


@pytest.fixture(scope="module")
def valid():
    return load_validation()


@pytest.fixture(scope="module")
def builder(train, valid):
    return FeatureBuilder().fit([train.drop(columns=[config.TARGET]), valid], category_frame=train)


# ---------------------------------------------------------------- schema / data
def test_input_schema(train, valid):
    assert len(train) == 48_000 and len(valid) == 12_000
    assert train.load_id.is_unique and valid.load_id.is_unique
    assert train.date.max() < valid.date.min(), "scoring set must lie strictly after the labelled window"


def test_schema_validation_rejects_bad_columns(valid):
    with pytest.raises(SchemaError):
        validate_schema(valid.drop(columns=["distance"]), INPUT_COLUMNS, "bad")


def test_cleaning_fixes_weight_sign_and_flags_missing(valid):
    c = clean_inputs(valid)
    assert (c.weight.dropna() > 0).all()
    assert c.weight_missing.sum() == valid.weight.isna().sum()
    assert c.weight_was_negative.sum() == (valid.weight < 0).sum()


def test_label_outlier_flag_is_small_and_targeted(train):
    f = flag_label_outliers(train)
    assert 0.005 < f.mean() < 0.03


# ---------------------------------------------------------------- features
def test_features_have_no_missing_values_except_weight(builder, valid):
    X = builder.transform(clean_inputs(valid))[BASE_FEATURES]
    nan_cols = set(X.columns[X.isna().any()])
    assert nan_cols <= {"weight"}


def test_feature_builder_never_sees_target(builder, train):
    X = builder.transform(clean_inputs(train))
    assert config.TARGET not in X.columns
    assert not any("rate" in c for c in X.columns)


def test_december_features_consistent_with_validation(builder, valid):
    dec = load_december().drop(columns=["predicted_rate"])
    Xd = builder.transform(clean_inputs(dec))
    Xv = builder.transform(clean_inputs(valid))
    assert list(Xd.columns) == list(Xv.columns)
    assert Xd[BASE_FEATURES].notna().all().all()
    # December rows reuse the coordinates that Lexington / Fort Wayne have in the data
    lx = valid.loc[valid.pickup == "Lexington", "pickup_lat"].iloc[0]
    assert np.allclose(Xd.pickup_lat, lx)


def test_market_calendar_covers_every_scoring_date(builder, valid):
    days = pd.date_range("2025-01-01", "2025-12-31")
    assert set(days) <= set(builder.market_calendar)


# ---------------------------------------------------------------- model + outputs
@pytest.fixture(scope="module")
def artefact():
    if not config.MODEL_PATH.exists():
        pytest.skip("run `python -m src.train` first")
    from src.predict import load_artifact
    return load_artifact()


def test_model_loads_and_predicts_positive(artefact, valid):
    model, fb, meta = artefact
    from src.predict import predict_frame
    p = predict_frame(model, fb, valid.head(500))
    assert np.isfinite(p).all() and (p > 0).all()
    assert meta["label_errors_removed"] > 0


def test_validation_predictions_file(valid, artefact):
    sub = pd.read_csv(config.PREDICTIONS_PATH)
    tmpl = pd.read_csv(config.TEMPLATE_PATH)
    assert list(sub.columns) == ["load_id", "predicted_rate"]
    assert len(sub) == 12_000 and sub.load_id.is_unique
    assert sub.load_id.tolist() == tmpl.load_id.tolist(), "template ID order must be preserved"
    assert set(sub.load_id) == {f"TE-{i:06d}" for i in range(1, 12_001)}
    assert sub.predicted_rate.notna().all() and np.isfinite(sub.predicted_rate).all()
    assert (sub.predicted_rate > 0).all()


def test_prediction_id_mapping_is_correct(valid, artefact):
    """Recompute predictions for a shuffled sample and compare by load_id."""
    model, fb, _ = artefact
    from src.predict import predict_frame
    sample = valid.sample(300, random_state=1)
    fresh = pd.Series(predict_frame(model, fb, sample), index=sample.load_id)
    sub = pd.read_csv(config.PREDICTIONS_PATH).set_index("load_id").predicted_rate
    assert np.allclose(sub.loc[fresh.index], fresh.round(2), atol=0.011)


def test_december_file(artefact):
    dec = pd.read_csv(config.DECEMBER_PATH)
    assert list(dec.columns) == DECEMBER_COLUMNS
    assert len(dec) == 31
    assert set(pd.to_datetime(dec.date)) == set(pd.date_range("2025-12-01", "2025-12-31"))
    assert (dec.pickup == "Lexington").all() and (dec.delivery == "Fort Wayne").all()
    assert (dec.distance == 360).all() and (dec.weight == 32000).all() and (dec.equipment == "Dry Van").all()
    assert dec.predicted_rate.notna().all() and (dec.predicted_rate > 0).all()
