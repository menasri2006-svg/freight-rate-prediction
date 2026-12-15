"""Model comparison and ablations with forward-in-time (rolling-origin) cross-validation.

The Sep-Oct 2025 holdout is NOT touched here; it is used once in holdout.py.
Usage: python -m src.experiments
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd

from . import config, models
from .data import clean_inputs, flag_label_outliers, load_train, load_validation
from .evaluate import metrics_table
from .features import BASE_FEATURES, FeatureBuilder


def prepare():
    train = clean_inputs(load_train())
    valid_inputs = clean_inputs(load_validation())
    eval_outlier = flag_label_outliers(train)  # used ONLY to define the "clean" evaluation subset
    return train, valid_inputs, eval_outlier


def run_fold(est, train, valid_inputs, eval_outlier, tr_end, va_start, va_end, drop_outliers=True):
    tr = train[train.date < tr_end]
    va = train[(train.date >= va_start) & (train.date < va_end)]
    fb = FeatureBuilder().fit([train.drop(columns=[config.TARGET]), valid_inputs], category_frame=tr)
    if drop_outliers:
        tr = tr[~flag_label_outliers(tr)]
    Xtr, Xva = fb.transform(tr), fb.transform(va)
    t0 = time.time()
    m = est.fit(Xtr, np.log(tr[config.TARGET].to_numpy()))
    pred = np.exp(m.predict(Xva))
    res = metrics_table(va[config.TARGET].to_numpy(), pred, ~eval_outlier.loc[va.index].to_numpy())
    res["fit_s"] = time.time() - t0
    return res, pred, va


def cv(est_factory, data, folds=config.CV_FOLDS, **kw):
    rows = []
    for tr_end, vs, ve in folds:
        r, *_ = run_fold(est_factory(), *data, tr_end, vs, ve, **kw)
        rows.append(r)
    return pd.DataFrame(rows).mean().to_dict()


F = BASE_FEATURES
LF = F + ["t_days"]                       # linear-stage features of the final model (adds the time index)
CITY = ["pickup_code", "delivery_code"]


def hybrid(lin_feats=LF, gbm_feats=F, alpha=models.FINAL_RIDGE_ALPHA, **gbm_overrides):
    p = {**models.FINAL_LGBM_PARAMS, **gbm_overrides}
    return lambda: models.LinearPlusGBM(models.make_ridge_city(lin_feats, alpha), lin_feats, models.lgbm(**p), gbm_feats)


def candidates():
    S = models.FeatureSubset
    return {
        "B0 equipment rate-per-mile": lambda: models.EquipmentRPMBaseline(),
        "B1 lane x equipment rate-per-mile": lambda: models.LaneRPMBaseline(),
        "Ridge (splines, no city, no trend)": lambda: S(models.make_ridge(F), F),
        "RandomForest": lambda: S(models.impute_wrap(models.rf()), F),
        "ExtraTrees": lambda: S(models.impute_wrap(models.et()), F),
        "HistGradientBoosting": lambda: S(models.hgb(), F),
        "LightGBM": lambda: S(models.lgbm(), F),
        "LightGBM + time index (flat extrapolation)": lambda: S(models.lgbm(), F + ["t_days"]),
        "LightGBM + linear trend": lambda: models.TrendPlusGBM(models.lgbm(), F),
        "Ridge (splines + trend)": lambda: S(models.make_ridge_city(LF, models.FINAL_RIDGE_ALPHA), LF),
        "Ridge (splines + city effects + trend)": lambda: S(models.make_ridge_city(LF + CITY, models.FINAL_RIDGE_ALPHA), LF + CITY),
        "Ridge(city, trend) + LightGBM residual": hybrid(LF + CITY, F),
        "FINAL: Ridge(trend) + LightGBM residual": hybrid(),
    }


def ablations():
    swap = lambda feats, a, b: [b if f == a else f for f in feats]
    drop = lambda feats, *cols: [f for f in feats if f not in cols]
    return {
        "FINAL (reference)": (hybrid(), {}),
        "+ quote_signal": (hybrid(LF + ["quote_signal"], F + ["quote_signal"]), {}),
        "daily-mean market index instead of load-level": (hybrid(swap(LF, "market_index", "mi_day"), swap(F, "market_index", "mi_day")), {}),
        "- quarter/month-end features": (hybrid(drop(LF, "days_to_quarter_end", "days_to_month_end"), drop(F, "days_to_quarter_end", "days_to_month_end")), {}),
        "- market index": (hybrid(drop(LF, "market_index"), drop(F, "market_index")), {}),
        "- time index (no trend)": (hybrid(drop(LF, "t_days"), F), {}),
        "+ city one-hot effects in linear stage": (hybrid(LF + CITY, F), {}),
        "+ city IDs in booster": (hybrid(LF, F + CITY), {}),
        "- weight": (hybrid(drop(LF, "weight", "weight_missing"), drop(F, "weight", "weight_missing")), {}),
        "no label-error removal": (hybrid(), {"drop_outliers": False}),
    }


def tuning(data, n_trials=12):
    rng = np.random.default_rng(config.SEED)
    grid = dict(learning_rate=[0.02, 0.03, 0.05], num_leaves=[15, 31, 63], min_child_samples=[20, 50, 100],
                n_estimators=[500, 1000, 2000], colsample_bytree=[0.6, 0.8, 1.0], reg_lambda=[0, 1, 5])
    trials = [dict(models.FINAL_LGBM_PARAMS)] + [{k: v[rng.integers(len(v))] for k, v in grid.items()} for _ in range(n_trials)]
    rows = []
    for p in trials:
        r = cv(hybrid(**p), data); r.update({k: p[k] for k in grid})
        rows.append(r)
        print(f"  {p} -> clean MAPE {r['clean_MAPE_%']:.3f}", flush=True)
    return pd.DataFrame(rows).sort_values("clean_MAPE_%")


def _line(name, r):
    return (f"{name:48s} MAE {r['MAE']:7.2f} RMSE {r['RMSE']:7.2f} MAPE {r['MAPE_%']:5.2f} | clean MAE {r['clean_MAE']:6.2f} "
            f"clean MAPE {r['clean_MAPE_%']:5.3f} clean R2 {r['clean_R2']:.4f} bias {r['clean_Bias_%']:+.2f} ({r['fit_s']:.0f}s)")


def main():
    from .robustness import unseen_city_test
    data = prepare()
    print("== model comparison (rolling-origin CV, mean of 2 folds) ==")
    out = {}
    for name, fac in candidates().items():
        out[name] = cv(fac, data); print(_line(name, out[name]), flush=True)
    pd.DataFrame(out).T.to_csv(config.REPORTS_DIR / "cv_model_comparison.csv")

    print("== ablations of the final model ==")
    ab = {}
    for name, (fac, kw) in ablations().items():
        ab[name] = cv(fac, data, **kw); print(_line(name, ab[name]), flush=True)
    pd.DataFrame(ab).T.to_csv(config.REPORTS_DIR / "cv_ablations.csv")

    print("== residual-booster tuning ==")
    tuning(data).to_csv(config.REPORTS_DIR / "cv_lgbm_tuning.csv", index=False)

    print("== unseen-city stress test ==")
    S = models.FeatureSubset
    r = unseen_city_test({"FINAL: Ridge(trend) + LGBM residual": hybrid(),
                          "Ridge(city, trend) + LGBM residual": hybrid(LF + CITY, F),
                          "Ridge (city + trend)": lambda: S(models.make_ridge_city(LF + CITY, models.FINAL_RIDGE_ALPHA), LF + CITY),
                          "LightGBM + linear trend": lambda: models.TrendPlusGBM(models.lgbm(**models.FINAL_LGBM_PARAMS), F)}, *data)
    s = r.groupby(["model", "subset"])[["n", "MAE", "MAPE_%", "Bias_%"]].mean().round(3)
    s.to_csv(config.REPORTS_DIR / "unseen_city_test.csv"); print(s)


if __name__ == "__main__":
    main()
