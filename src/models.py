"""Model definitions. All learners are fit on log(rate) and predictions are exp()-transformed back.

With clean residual noise of ~4% (sd of log-rate), exp(E[log y]) is the conditional median, the
mean differs by exp(sigma^2/2) ~ +0.08%, so no smearing correction is applied.
"""
from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, SplineTransformer, StandardScaler
from sklearn.compose import ColumnTransformer

from . import config


# --------------------------------------------------------------------------------------------
# Baselines (operate on raw frames + engineered features)
# --------------------------------------------------------------------------------------------
class EquipmentRPMBaseline(BaseEstimator, RegressorMixin):
    """rate = median(rate per mile | equipment) * distance."""

    def fit(self, X, y):
        rpm = np.exp(y) / X["distance"]
        self.rpm_ = rpm.groupby(X["equipment_code"]).median().to_dict()
        return self

    def predict(self, X):
        return np.log(X["equipment_code"].map(self.rpm_) * X["distance"]).to_numpy()


class LaneRPMBaseline(BaseEstimator, RegressorMixin):
    """Lookup-table pricing: median rate-per-mile of (lane, equipment), falling back to
    (lane), then (equipment). Mirrors how a pricing desk would quote from history."""

    def fit(self, X, y):
        rpm = pd.Series(np.exp(y) / X["distance"].to_numpy(), index=X.index)
        lane = X["pickup_code"].astype(str) + ">" + X["delivery_code"].astype(str)
        k1 = lane + "|" + X["equipment_code"].astype(str)
        self.t1_ = rpm.groupby(k1).median().to_dict()
        self.t2_ = rpm.groupby(lane).median().to_dict()
        self.t3_ = rpm.groupby(X["equipment_code"]).median().to_dict()
        # equipment premium relative to lane level for the lane fallback
        return self

    def predict(self, X):
        lane = X["pickup_code"].astype(str) + ">" + X["delivery_code"].astype(str)
        k1 = lane + "|" + X["equipment_code"].astype(str)
        rpm = k1.map(self.t1_)
        rpm = rpm.fillna(lane.map(self.t2_)).fillna(X["equipment_code"].map(self.t3_))
        return np.log(rpm * X["distance"]).to_numpy()


# --------------------------------------------------------------------------------------------
# Linear model with non-linear basis expansion
# --------------------------------------------------------------------------------------------
def make_ridge(features: list[str]):
    num = [f for f in features if f not in ("equipment_code", "dow", "pickup_code", "delivery_code")]
    cat = [f for f in features if f in ("equipment_code", "dow")]
    spline_cols = [c for c in ("log_distance", "weight", "days_to_quarter_end", "market_index") if c in num]
    other = [c for c in num if c not in spline_cols]
    pre = ColumnTransformer([
        ("spl", make_pipeline(SimpleImputer(strategy="median"), SplineTransformer(n_knots=8, degree=3)), spline_cols),
        ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), other),
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat),
    ])
    return make_pipeline(pre, Ridge(alpha=1.0))


# --------------------------------------------------------------------------------------------
# Hybrid: linear time-trend + gradient boosting on the de-trended residual
# --------------------------------------------------------------------------------------------
class TrendPlusGBM(BaseEstimator, RegressorMixin):
    """Tree ensembles cannot extrapolate a time trend: for Nov/Dec they would freeze the October
    level. This estimator fits a small linear model containing the time index together with the
    other date-level drivers (so the trend slope is not confounded with seasonality in the market
    index or the quarter-end ramp), removes only the *trend* component from the target, fits the
    booster on the de-trended target without the time index, and adds the trend back."""

    def __init__(self, gbm=None, gbm_features=None):
        self.gbm = gbm
        self.gbm_features = gbm_features

    @staticmethod
    def _design(X):
        dtq = X["days_to_quarter_end"].to_numpy(float)
        cols = [
            np.ones(len(X)), X["t_days"].to_numpy(float) / 30.0, X["mi_day"].to_numpy(float),
            np.maximum(0, 30 - dtq), X["log_distance"].to_numpy(float), X["log_distance"].to_numpy(float) ** 2,
        ] + [(X["equipment_code"] == k).to_numpy(float) for k in (1, 2)]
        return np.column_stack(cols)

    def fit(self, X, y):
        A = self._design(X)
        beta, *_ = np.linalg.lstsq(A, np.asarray(y), rcond=None)
        self.trend_per_month_ = float(beta[1])
        self.t0_ = float(X["t_days"].mean())
        trend = self.trend_per_month_ * (X["t_days"].to_numpy(float) - self.t0_) / 30.0
        self.gbm_ = clone(self.gbm).fit(X[self.gbm_features], np.asarray(y) - trend)
        return self

    def trend(self, X):
        return self.trend_per_month_ * (X["t_days"].to_numpy(float) - self.t0_) / 30.0

    def predict(self, X):
        return self.gbm_.predict(X[self.gbm_features]) + self.trend(X)


class FeatureSubset(BaseEstimator, RegressorMixin):
    """Wrap an estimator so it only sees a named subset of columns."""

    def __init__(self, est=None, features=None):
        self.est = est
        self.features = features

    def fit(self, X, y):
        self.est_ = clone(self.est).fit(X[self.features], y)
        return self

    def predict(self, X):
        return self.est_.predict(X[self.features])


def lgbm(**overrides):
    params = dict(
        objective="regression", n_estimators=1500, learning_rate=0.03, num_leaves=63,
        min_child_samples=20, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
        reg_lambda=1.0, random_state=config.SEED, n_jobs=2, verbose=-1,
    )
    params.update(overrides)
    return lgb.LGBMRegressor(**params)


def rf():
    return RandomForestRegressor(n_estimators=300, min_samples_leaf=2, max_features=0.5,
                                 n_jobs=2, random_state=config.SEED)


def et():
    return ExtraTreesRegressor(n_estimators=300, min_samples_leaf=2, max_features=0.7,
                               n_jobs=2, random_state=config.SEED)


def hgb():
    return HistGradientBoostingRegressor(max_iter=1500, learning_rate=0.05, max_leaf_nodes=63,
                                         l2_regularization=1.0, random_state=config.SEED)


def impute_wrap(est):
    """RF/ET in sklearn need no NaNs."""
    return make_pipeline(SimpleImputer(strategy="median"), est)


# --------------------------------------------------------------------------------------------
# Ridge (log-linear pricing structure incl. origin/destination effects and time trend)
# + LightGBM on the Ridge residual
# --------------------------------------------------------------------------------------------
def make_ridge_city(features: list[str], alpha: float = 1.0):
    """Log-linear model: splines for the non-linear drivers, a linear time index so the market
    trend can be extrapolated forward, and - only if pickup_code/delivery_code are passed -
    one-hot origin/destination effects (unseen city -> all-zero). The final model does not pass
    the city codes (see ablations)."""
    spline_cols = [c for c in ("log_distance", "weight", "days_to_quarter_end", "market_index") if c in features]
    city_cols = [c for c in ("pickup_code", "delivery_code") if c in features]
    cat = [c for c in ("equipment_code", "dow") if c in features]
    other = [c for c in features if c not in spline_cols + city_cols + cat]
    pre = ColumnTransformer([
        ("spl", make_pipeline(SimpleImputer(strategy="median"), SplineTransformer(n_knots=8, degree=3)), spline_cols),
        ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), other),
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat),
        ("city", make_pipeline(SimpleImputer(strategy="constant", fill_value=-1), OneHotEncoder(handle_unknown="ignore")), city_cols),
    ])
    return make_pipeline(pre, Ridge(alpha=alpha))


class LinearPlusGBM(BaseEstimator, RegressorMixin):
    """Stage 1: log-linear Ridge (captures the multiplicative pricing structure and extrapolates
    the time trend). Stage 2: LightGBM on the Ridge residual using only non-time features
    (captures interactions / non-additive lane effects). Prediction = stage1 + stage2."""

    def __init__(self, linear=None, linear_features=None, gbm=None, gbm_features=None):
        self.linear = linear
        self.linear_features = linear_features
        self.gbm = gbm
        self.gbm_features = gbm_features

    def fit(self, X, y):
        y = np.asarray(y)
        self.linear_ = clone(self.linear).fit(X[self.linear_features], y)
        resid = y - self.linear_.predict(X[self.linear_features])
        self.gbm_ = clone(self.gbm).fit(X[self.gbm_features], resid)
        return self

    def predict(self, X):
        return self.linear_.predict(X[self.linear_features]) + self.gbm_.predict(X[self.gbm_features])


class Blend(BaseEstimator, RegressorMixin):
    """Weighted average (in log space) of two fitted estimators."""

    def __init__(self, a=None, b=None, weight=0.5):
        self.a = a
        self.b = b
        self.weight = weight

    def fit(self, X, y):
        self.a_ = clone(self.a).fit(X, y)
        self.b_ = clone(self.b).fit(X, y)
        return self

    def predict(self, X):
        return self.weight * self.a_.predict(X) + (1 - self.weight) * self.b_.predict(X)


# --------------------------------------------------------------------------------------------
# Selected configuration (chosen on rolling-origin CV; see reports/cv_*.csv)
# --------------------------------------------------------------------------------------------
FINAL_LGBM_PARAMS = dict(learning_rate=0.03, num_leaves=31, min_child_samples=50, n_estimators=1000,
                         colsample_bytree=0.6, reg_lambda=5)
FINAL_RIDGE_ALPHA = 0.1


def final_model():
    from .features import BASE_FEATURES
    # City one-hots were dropped from the linear stage after CV + unseen-city ablation: the booster's
    # smooth lat/lon geography generalises better (unseen-city MAPE 1.60% vs 1.98%).
    linear_features = BASE_FEATURES + ["t_days"]
    return LinearPlusGBM(make_ridge_city(linear_features, FINAL_RIDGE_ALPHA), linear_features,
                         lgbm(**FINAL_LGBM_PARAMS), BASE_FEATURES)
