"""Explain the December chart: counterfactual decomposition of the fixed-load predictions.

Usage: python -m src.december_analysis   (after src.train / src.predict)
"""
from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import config
from .data import clean_inputs, load_train
from .predict import load_artifact


def main():
    model, fb, _ = load_artifact()
    dec = pd.read_csv(config.DECEMBER_PATH)
    X = fb.transform(clean_inputs(dec.drop(columns=["predicted_rate"])))
    full = np.exp(model.predict(X))
    out = {"date": dec.date, "prediction": full}
    # hold one driver at its December-1 value at a time
    for name, cols in {"market_index": ["market_index"], "quarter_end": ["days_to_quarter_end", "days_to_month_end"],
                       "trend": ["t_days"], "weekday": ["dow"]}.items():
        Xc = X.copy()
        for c in cols:
            Xc[c] = X[c].iloc[0]
        out[f"without_{name}_change"] = np.exp(model.predict(Xc))
    d = pd.DataFrame(out)
    d["market_index"] = X["market_index"].to_numpy()
    d.to_csv(config.REPORTS_DIR / "december_decomposition.csv", index=False)

    hist = load_train()
    lane = hist[(hist.pickup == "Lexington") & (hist.delivery == "Fort Wayne") & (hist.equipment == "Dry Van")]
    summary = {
        "dec_min": float(full.min()), "dec_max": float(full.max()), "dec_mean": float(full.mean()),
        "dec_first": float(full[0]), "dec_last": float(full[-1]),
        "rise_dec1_to_dec31_pct": float((full[-1] / full[0] - 1) * 100),
        "effect_quarter_end_pct_dec31": float((full[-1] / d["without_quarter_end_change"].iloc[-1] - 1) * 100),
        "effect_trend_pct_dec31": float((full[-1] / d["without_trend_change"].iloc[-1] - 1) * 100),
        "weekly_swing_from_market_index_pct": float((d.prediction / d.without_market_index_change).max() * 100 -
                                                    (d.prediction / d.without_market_index_change).min() * 100),
        "historical_lane_dry_van_loads": int(len(lane)),
        "historical_lane_rate_range": [float(lane.posted_rate.min()), float(lane.posted_rate.max())],
        "historical_lane_rate_per_mile_median": float((lane.posted_rate / lane.distance).median()),
        "dec_rate_per_mile_mean": float(full.mean() / 360),
    }
    with open(config.REPORTS_DIR / "december_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    fig, ax = plt.subplots(figsize=(10.5, 3.6))
    dt = pd.to_datetime(d.date)
    ax.plot(dt, d.prediction, color="#064A56", lw=2.4, label="model prediction")
    ax.plot(dt, d.without_market_index_change, color="#C8553D", lw=1.6, ls="--", label="market index held at Dec-1 value")
    ax.plot(dt, d.without_quarter_end_change, color="#7FB7BE", lw=1.6, ls="--", label="quarter-end position held at Dec-1")
    ax.spines[["top", "right"]].set_visible(False); ax.grid(axis="y", color="#E3E8EA")
    ax.set_ylabel("Predicted rate ($)"); ax.legend(frameon=False, fontsize=8, loc="upper left")
    ax.set_title("What moves the December curve: weekly market cycle + quarter-end ramp + trend", loc="left", fontsize=11)
    fig.tight_layout(); fig.savefig(config.FIGURES_DIR / "december_decomposition.png", dpi=150); plt.close(fig)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
