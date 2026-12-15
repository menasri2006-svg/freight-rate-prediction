"""Final model pipeline.

1. Evaluate the selected configuration ONCE on the untouched Sep-Oct 2025 holdout
   (trained on Jan-Aug), together with the baselines for context; write error-analysis
   tables + figures.
2. Refit the selected configuration on all labelled data (Jan-Oct 2025, label errors removed)
   and persist model + feature builder + metadata to models/.

Usage: python -m src.train
"""
from __future__ import annotations

import json
import platform

import joblib
import lightgbm
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn

from . import config, models
from .data import clean_inputs, flag_label_outliers, load_train, load_validation
from .evaluate import grouped_errors, metrics, metrics_table
from .features import BASE_FEATURES, FeatureBuilder

INK, ACCENT, GRID, MUTED = "#1F2A30", "#0B6E7F", "#E3E8EA", "#6B7B80"


def _style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(color=GRID, linewidth=0.7)
    ax.set_axisbelow(True)


def holdout_evaluation(train, valid_inputs):
    tr = train[train.date < config.HOLDOUT_START]
    ho = train[(train.date >= config.HOLDOUT_START) & (train.date < config.HOLDOUT_END)]
    fb = FeatureBuilder().fit([train.drop(columns=[config.TARGET]), valid_inputs], category_frame=tr)
    tr_clean = tr[~flag_label_outliers(tr)]
    eval_flag = flag_label_outliers(train).loc[ho.index].to_numpy()
    Xtr, Xho = fb.transform(tr_clean), fb.transform(ho)
    ytr = np.log(tr_clean[config.TARGET].to_numpy())
    y = ho[config.TARGET].to_numpy()

    S = models.FeatureSubset
    contenders = {
        "B0 equipment rate-per-mile": models.EquipmentRPMBaseline(),
        "B1 lane x equipment rate-per-mile": models.LaneRPMBaseline(),
        "LightGBM (no trend)": S(models.lgbm(**models.FINAL_LGBM_PARAMS), BASE_FEATURES),
        "FINAL: Ridge(trend) + LightGBM residual": models.final_model(),
    }
    rows, final_pred = {}, None
    for name, est in contenders.items():
        pred = np.exp(est.fit(Xtr, ytr).predict(Xho))
        rows[name] = metrics_table(y, pred, ~eval_flag)
        if name.startswith("FINAL"):
            final_pred = pred
    table = pd.DataFrame(rows).T
    table.to_csv(config.REPORTS_DIR / "holdout_results.csv")

    ev = ho.assign(y=y, pred=final_pred, label_error=eval_flag)
    ev.to_csv(config.REPORTS_DIR / "holdout_predictions.csv", index=False)
    clean = ev[~ev.label_error].copy()
    clean["price_band"] = pd.qcut(clean.y, 5, labels=["Q1 lowest", "Q2", "Q3", "Q4", "Q5 highest"])
    clean["distance_band"] = pd.cut(clean.distance, [0, 250, 500, 1000, 1500, 2500, 4000])
    clean["days_to_quarter_end"] = Xho.loc[clean.index, "days_to_quarter_end"]
    clean["quarter_end_window"] = np.where(clean.days_to_quarter_end <= 30, "last 30 days of quarter", "other days")
    err = {k: grouped_errors(clean, k) for k in ("equipment", "price_band", "distance_band", "quarter_end_window")}
    with open(config.REPORTS_DIR / "holdout_error_analysis.txt", "w") as f:
        for k, g in err.items():
            f.write(f"== by {k} ==\n{g.to_string()}\n\n")
        f.write(f"label-error rows in holdout: {int(ev.label_error.sum())} of {len(ev)}\n")
    _plots(ev, clean)
    return table, err


def _plots(ev, clean):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
    ax = axes[0]
    ax.scatter(clean.y, clean.pred, s=3, alpha=0.25, color=ACCENT, label="clean labels")
    bad = ev[ev.label_error]
    ax.scatter(bad.y, bad.pred, s=8, alpha=0.7, color="#C8553D", label="flagged label errors")
    lim = [50, ev.y.max() * 1.1]
    ax.plot(lim, lim, color=INK, lw=1)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("Actual rate ($, log)"); ax.set_ylabel("Predicted rate ($, log)")
    ax.set_title("Actual vs predicted (Sep-Oct holdout)", loc="left", fontsize=11)
    ax.legend(frameon=False, fontsize=8); _style(ax)
    ax = axes[1]
    pe = (clean.pred / clean.y - 1) * 100
    ax.hist(pe.clip(-10, 10), bins=80, color=ACCENT)
    ax.set_xlabel("Prediction error (%)  [clean labels]"); ax.set_ylabel("Loads")
    ax.set_title(f"Error distribution: median {pe.median():+.2f}%, IQR {pe.quantile(.25):+.1f}..{pe.quantile(.75):+.1f}%",
                 loc="left", fontsize=11); _style(ax)
    ax = axes[2]
    daily = clean.groupby("date").apply(lambda g: (g.pred.sum() / g.y.sum() - 1) * 100, include_groups=False)
    ax.axhline(0, color=INK, lw=1)
    ax.plot(daily.index, daily.values, color=ACCENT, lw=1.6)
    ax.set_ylabel("Daily aggregate bias (%)")
    ax.set_title("Daily bias: stable in Sep, step down at the 1 Oct quarter start", loc="left", fontsize=11)
    ax.tick_params(axis="x", rotation=30); _style(ax)
    fig.tight_layout(); fig.savefig(config.FIGURES_DIR / "holdout_diagnostics.png", dpi=150); plt.close(fig)


def fit_final(train, valid_inputs):
    fb = FeatureBuilder().fit([train.drop(columns=[config.TARGET]), valid_inputs], category_frame=train)
    flags = flag_label_outliers(train)
    tr = train[~flags]
    X = fb.transform(tr)
    model = models.final_model().fit(X, np.log(tr[config.TARGET].to_numpy()))
    # in-sample fit (sanity only, not a performance claim)
    ins = metrics(tr[config.TARGET], np.exp(model.predict(X)))
    # implied monthly trend: shift every training load 30 days later, all else fixed
    Xs = X.copy(); Xs["t_days"] += 30
    trend = float(np.mean(model.linear_.predict(Xs[model.linear_features]) - model.linear_.predict(X[model.linear_features])))
    meta = {
        "model": "LinearPlusGBM: Ridge(splines, time index) + LightGBM on residual",
        "target": "log(posted_rate)",
        "training_rows_total": int(len(train)), "training_rows_used": int(len(tr)),
        "label_errors_removed": int(flags.sum()),
        "training_dates": [str(train.date.min().date()), str(train.date.max().date())],
        "ridge_alpha": models.FINAL_RIDGE_ALPHA, "lgbm_params": models.FINAL_LGBM_PARAMS,
        "linear_features": model.linear_features, "gbm_features": model.gbm_features,
        "implied_trend_log_per_30_days": trend,
        "in_sample_metrics_clean": ins, "seed": config.SEED,
        "versions": {"python": platform.python_version(), "sklearn": sklearn.__version__,
                     "lightgbm": lightgbm.__version__, "pandas": pd.__version__, "numpy": np.__version__},
    }
    config.MODELS_DIR.mkdir(exist_ok=True)
    joblib.dump({"model": model, "feature_builder": fb, "meta": meta}, config.MODEL_PATH)
    with open(config.MODELS_DIR / "model_metadata.json", "w") as f:
        json.dump(meta, f, indent=2)
    return meta


def main():
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    train = clean_inputs(load_train())
    valid_inputs = clean_inputs(load_validation())
    table, err = holdout_evaluation(train, valid_inputs)
    pd.set_option("display.width", 200)
    print("== Sep-Oct 2025 holdout (trained on Jan-Aug) ==")
    print(table[["MAE", "RMSE", "R2", "MedAE", "MAPE_%", "clean_MAE", "clean_RMSE", "clean_R2", "clean_MAPE_%", "clean_Bias_%"]].round(3).to_string())
    for k, g in err.items():
        print(f"-- {k}\n{g}")
    meta = fit_final(train, valid_inputs)
    print("final model saved:", config.MODEL_PATH, "| rows used", meta["training_rows_used"],
          "| label errors removed", meta["label_errors_removed"],
          f"| trend {meta['implied_trend_log_per_30_days']*100:.2f}%/30d")


if __name__ == "__main__":
    main()
