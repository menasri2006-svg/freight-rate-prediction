"""Exploratory analysis: data-quality summary (reports/eda_summary.json) + figures.

Usage: python -m src.eda
"""
from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import config
from .data import flag_label_outliers, load_train, load_validation
from .features import haversine_miles

INK, ACCENT, ACCENT2, WARN, GRID = "#1F2A30", "#0B6E7F", "#7FB7BE", "#C8553D", "#E3E8EA"


def _style(ax, title=None):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(color=GRID, linewidth=0.7); ax.set_axisbelow(True)
    if title:
        ax.set_title(title, loc="left", fontsize=11)


def robust_residual(df):
    """Same robust reference as data.flag_label_outliers, returned as a signed log residual."""
    y = np.log(df.posted_rate.to_numpy()); ld = np.log(df.distance.to_numpy())
    X = np.column_stack([np.ones(len(df)), ld, ld ** 2, (df.equipment == "Flatbed"), (df.equipment == "Reefer")]).astype(float)
    b, *_ = np.linalg.lstsq(X, y, rcond=None); r = pd.Series(y - X @ b, index=df.index)
    k = (r - r.median()).abs() < 1.0; b, *_ = np.linalg.lstsq(X[k.to_numpy()], y[k.to_numpy()], rcond=None)
    r = pd.Series(y - X @ b, index=df.index); lane = df.pickup + ">" + df.delivery
    n = r.groupby(lane).transform("size"); r = r - r.groupby(lane).transform("median").where(n >= 3, 0)
    return r - r.groupby(df.date).transform("median")


def main():
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    tr, va = load_train(), load_validation()
    S = {}
    S["train_shape"], S["validation_shape"] = list(tr.shape), list(va.shape)
    S["train_dates"] = [str(tr.date.min().date()), str(tr.date.max().date())]
    S["validation_dates"] = [str(va.date.min().date()), str(va.date.max().date())]
    S["missing_train"] = {k: int(v) for k, v in tr.isna().sum().items() if v}
    S["missing_validation"] = {k: int(v) for k, v in va.isna().sum().items() if v}
    S["duplicate_rows_train"] = int(tr.drop(columns="load_id").duplicated().sum())
    S["duplicate_ids"] = [int(tr.load_id.duplicated().sum()), int(va.load_id.duplicated().sum())]
    S["negative_weight"] = [int((tr.weight < 0).sum()), int((va.weight < 0).sum())]
    seen = set(tr.pickup) | set(tr.delivery); vc = set(va.pickup) | set(va.delivery)
    S["n_cities"] = [len(seen), len(vc)]
    S["unseen_cities"] = sorted(vc - seen)
    S["validation_rows_touching_unseen_city_pct"] = float((va.pickup.isin(vc - seen) | va.delivery.isin(vc - seen)).mean() * 100)
    lanes = set(zip(tr.pickup, tr.delivery))
    S["validation_rows_on_unseen_lane_pct"] = float(100 - np.mean([(p, d) in lanes for p, d in zip(va.pickup, va.delivery)]) * 100)
    S["equipment_share_train"] = tr.equipment.value_counts(normalize=True).round(4).to_dict()
    S["rate_quantiles"] = tr.posted_rate.quantile([0, .01, .5, .99, 1]).round(2).to_dict()
    hv = haversine_miles(tr.pickup_lat, tr.pickup_lon, tr.delivery_lat, tr.delivery_lon)
    S["road_circuity_median"] = float(np.median(tr.distance / hv))
    S["min_distance"] = float(tr.distance.min()); S["rows_at_min_distance"] = int((tr.distance == tr.distance.min()).sum())

    res = robust_residual(tr); flag = flag_label_outliers(tr)
    S["label_errors"] = int(flag.sum()); S["label_errors_pct"] = float(flag.mean() * 100)
    S["label_errors_high"] = int((flag & (res > 0)).sum()); S["label_errors_low"] = int((flag & (res < 0)).sum())
    S["labels_in_gap_0.15_0.5"] = int(((res.abs() > 0.15) & (res.abs() <= 0.5)).sum())
    S["clean_residual_robust_sd"] = float(1.4826 * (res[~flag] - res[~flag].median()).abs().median())
    S["error_multiplier_high_median"] = float(np.exp(res[flag & (res > 0)]).median())
    S["error_multiplier_low_median"] = float(np.exp(res[flag & (res < 0)]).median())

    # market index structure
    a = pd.concat([tr, va]); within = a.groupby("date").market_index.std().mean(); between = a.groupby("date").market_index.mean().std()
    S["market_index_within_day_sd"], S["market_index_between_day_sd"] = float(within), float(between)
    c = tr[~flag].assign(res=res[~flag])
    S["corr_residual_quote_signal"] = float(np.corrcoef(c.res, c.quote_signal)[0, 1])
    # irreducible-noise estimate: clean log-rate after equipment x distance curve, |weight|, lane and day effects
    cc = tr[~flag].copy(); yy = np.log(cc.posted_rate.to_numpy()); l2 = np.log(cc.distance.to_numpy())
    w2 = cc.weight.abs().fillna(cc.weight.abs().median()).to_numpy() / 1e4
    A = np.column_stack([np.ones(len(cc)), l2, l2 ** 2, w2, w2 ** 2, cc.market_index.fillna(cc.market_index.mean()),
                         (cc.equipment == "Flatbed"), (cc.equipment == "Reefer")]).astype(float)
    e = pd.Series(yy - A @ np.linalg.lstsq(A, yy, rcond=None)[0], index=cc.index)
    for _ in range(3):
        e = e - e.groupby(cc.pickup + ">" + cc.delivery).transform("mean")
        e = e - e.groupby(cc.date).transform("mean")
    S["noise_floor_log_sd_estimate"] = float(e.std())
    tr2 = tr.assign(rpm=tr.posted_rate / tr.distance)
    S["corr_rpm_quote_signal_raw"] = float(np.corrcoef(tr2.rpm, tr2.quote_signal)[0, 1])
    with open(config.REPORTS_DIR / "eda_summary.json", "w") as f:
        json.dump(S, f, indent=2, default=str)

    # ---------- Figure 1: target + label errors
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
    ax[0].hist(tr.posted_rate, bins=120, color=ACCENT); ax[0].set_yscale("log")
    _style(ax[0], "Posted rate: right-skewed, tail to $25.5k"); ax[0].set_xlabel("posted_rate ($)")
    ax[1].scatter(tr.distance[~flag], tr.posted_rate[~flag], s=1, alpha=0.15, color=ACCENT, label="normal")
    ax[1].scatter(tr.distance[flag], tr.posted_rate[flag], s=5, alpha=0.8, color=WARN, label="flagged label errors")
    ax[1].set_yscale("log"); ax[1].set_xlabel("distance (mi)"); ax[1].set_ylabel("rate ($, log)")
    ax[1].legend(frameon=False, fontsize=8, markerscale=3); _style(ax[1], "Rate vs distance: two off-manifold bands")
    ax[2].hist(res.clip(-2.2, 2.2), bins=110, color=ACCENT); ax[2].set_yscale("log")
    for x in (-0.5, 0.5): ax[2].axvline(x, color=WARN, ls="--", lw=1)
    ax[2].set_xlabel("log(rate / robust expectation)"); _style(ax[2], f"Bimodal residual: {flag.sum()} labels ({flag.mean()*100:.1f}%) beyond ±0.5")
    fig.tight_layout(); fig.savefig(config.FIGURES_DIR / "eda_target_label_errors.png", dpi=150); plt.close(fig)

    # ---------- Figure 2: time structure
    d = c.groupby("date").agg(r=("res", "median"), mi=("market_index", "mean")).reset_index()
    vd = va.groupby("date").market_index.mean()
    fig, ax = plt.subplots(2, 1, figsize=(14, 6.2), sharex=True)
    ax[0].plot(d.date, d.mi, color=ACCENT, lw=1.2, label="train (labelled)")
    ax[0].plot(vd.index, vd.values, color=ACCENT2, lw=1.2, label="validation inputs (Nov-Dec)")
    ax[0].set_ylabel("daily mean market_index"); ax[0].legend(frameon=False, fontsize=8)
    _style(ax[0], "Market index: strong weekly cycle + seasonal swell; known for Nov-Dec from validation inputs")
    # rate level net of lane/distance/equipment: lane-adjusted residual before date-demeaning
    y = np.log(tr.posted_rate.to_numpy()); ld = np.log(tr.distance.to_numpy())
    X = np.column_stack([np.ones(len(tr)), ld, ld ** 2, (tr.equipment == "Flatbed"), (tr.equipment == "Reefer")]).astype(float)
    k = ~flag.to_numpy(); b, *_ = np.linalg.lstsq(X[k], y[k], rcond=None)
    r0 = pd.Series(y - X @ b, index=tr.index)[~flag]; lane = (tr.pickup + ">" + tr.delivery)[~flag]
    r0 = r0 - r0.groupby(lane).transform("median")
    dl = r0.groupby(tr.date[~flag]).median()
    mi = tr[~flag].groupby("date").market_index.mean()
    beta = np.polyfit(mi.loc[dl.index], dl, 1)[0]
    net = dl - beta * mi.loc[dl.index]
    ax[1].plot(dl.index, dl.values * 100, color="#B0BEC2", lw=1, label="daily rate level")
    ax[1].plot(net.index, (net - net.mean()).values * 100, color=INK, lw=1.4, label=f"net of market index (slope {beta:.2f} log/unit)")
    for q in ["2025-03-31", "2025-06-30", "2025-09-30"]:
        ax[1].axvline(pd.Timestamp(q), color=WARN, ls=":", lw=1)
    ax[1].set_ylabel("% vs average"); ax[1].legend(frameon=False, fontsize=8, loc="upper left")
    _style(ax[1], "Rate level (lane/distance/equipment-adjusted): upward trend + ramp into each quarter-end (dotted)")
    fig.tight_layout(); fig.savefig(config.FIGURES_DIR / "eda_time_structure.png", dpi=150); plt.close(fig)
    S["market_slope_daily"] = float(beta)

    # ---------- Figure 3: inputs quality (weight sign, quote_signal, coverage)
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.0))
    ax[0].hist(tr.weight.dropna(), bins=100, color=ACCENT); _style(ax[0], f"weight: {S['negative_weight'][0]} negative values mirror the positive range")
    ax[0].set_xlabel("weight (lb)")
    qb = pd.qcut(c.quote_signal, 20); g = c.groupby(qb, observed=True).res.median() * 100
    ax[1].plot(range(20), g.values, marker="o", color=ACCENT); ax[1].axhline(0, color=INK, lw=0.8)
    ax[1].set_ylim(-3, 3); ax[1].set_xlabel("quote_signal (ventile)"); ax[1].set_ylabel("median residual (%)")
    _style(ax[1], f"quote_signal: negligible price signal (r = {S['corr_residual_quote_signal']:.3f})")
    cw = tr[~flag].assign(r=r0)
    gw = cw.groupby(pd.cut(cw.weight.abs(), [0, 10e3, 20e3, 25e3, 30e3, 35e3, 40e3, 45e3, 50e3]), observed=True).r.median() * 100
    ax[2].bar(range(len(gw)), gw.values, color=ACCENT)
    ax[2].set_xticks(range(len(gw))); ax[2].set_xticklabels(["<10k", "10-20k", "20-25k", "25-30k", "30-35k", "35-40k", "40-45k", "45k+"], rotation=30, fontsize=8)
    ax[2].set_ylabel("median rate effect (%)"); _style(ax[2], "Weight effect after |weight| fix: ~7% spread")
    fig.tight_layout(); fig.savefig(config.FIGURES_DIR / "eda_inputs.png", dpi=150); plt.close(fig)

    with open(config.REPORTS_DIR / "eda_summary.json", "w") as f:
        json.dump(S, f, indent=2, default=str)
    print(json.dumps(S, indent=1, default=str))


if __name__ == "__main__":
    main()
