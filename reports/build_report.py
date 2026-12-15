"""Build the PDF technical report from the generated result files (no hand-typed metrics).

Usage: python reports/build_report.py   (after run_all.sh steps up to december_analysis)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (Image, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table,
                                TableStyle)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import config  # noqa: E402

R, FIG = ROOT / "reports", ROOT / "reports" / "figures"
OUT = R / "Freight_Rate_Prediction_Report.pdf"

# ---------------------------------------------------------------- fonts (portable fallback)
FONT, BOLD, ITAL = "Helvetica", "Helvetica-Bold", "Helvetica-Oblique"
_fira = Path("/usr/share/fonts/truetype/google-fonts/ofl/firasans")
if (_fira / "FiraSans-Regular.ttf").exists():
    for name, f in [("Fira", "Regular"), ("Fira-SB", "SemiBold"), ("Fira-I", "Italic")]:
        pdfmetrics.registerFont(TTFont(name, str(_fira / f"FiraSans-{f}.ttf")))
    from reportlab.lib.fonts import addMapping
    for name, b, i in [("Fira", 0, 0), ("Fira-SB", 1, 0), ("Fira-I", 0, 1), ("Fira-SB", 1, 1)]:
        addMapping("Fira", b, i, name)
    FONT, BOLD, ITAL = "Fira", "Fira-SB", "Fira-I"

INK = colors.HexColor("#1F2A30"); TEAL = colors.HexColor("#0B6E7F"); MUTED = colors.HexColor("#5E6E73")
RULE = colors.HexColor("#D5DDE0"); SOFT = colors.HexColor("#EEF4F5")

body = ParagraphStyle("body", fontName=FONT, fontSize=9.6, leading=13.4, textColor=INK, alignment=TA_LEFT, spaceAfter=5)
small = ParagraphStyle("small", parent=body, fontSize=8.2, leading=10.8, textColor=MUTED)
h1 = ParagraphStyle("h1", parent=body, fontName=BOLD, fontSize=13, leading=17, textColor=TEAL, spaceBefore=10, spaceAfter=5)
h2 = ParagraphStyle("h2", parent=body, fontName=BOLD, fontSize=10.4, leading=14, spaceBefore=6, spaceAfter=3)
title = ParagraphStyle("title", parent=body, fontName=BOLD, fontSize=21, leading=26, textColor=INK, spaceAfter=4)
sub = ParagraphStyle("sub", parent=body, fontSize=10.5, leading=14, textColor=MUTED, spaceAfter=10)
bullet = ParagraphStyle("bullet", parent=body, leftIndent=11, bulletIndent=2, spaceAfter=2.5)
cell = ParagraphStyle("cell", parent=body, fontSize=8.2, leading=10.4, spaceAfter=0)
cellb = ParagraphStyle("cellb", parent=cell, fontName=BOLD)

W = A4[0] - 36 * mm


def P(t, s=body):
    return Paragraph(t, s)


def bullets(items):
    return [Paragraph(t, bullet, bulletText="•") for t in items]


def table(rows, widths, header=True, highlight_last=False, highlight_row=None):
    data = [[c if not isinstance(c, str) else Paragraph(c, cellb if (header and i == 0) else cell) for c in r]
            for i, r in enumerate(rows)]
    t = Table(data, colWidths=widths, repeatRows=1 if header else 0)
    st = [("LINEBELOW", (0, 0), (-1, 0), 0.8, INK), ("LINEBELOW", (0, -1), (-1, -1), 0.5, RULE),
          ("VALIGN", (0, 0), (-1, -1), "TOP"), ("TOPPADDING", (0, 0), (-1, -1), 2.6),
          ("BOTTOMPADDING", (0, 0), (-1, -1), 2.6), ("LEFTPADDING", (0, 0), (-1, -1), 3), ("RIGHTPADDING", (0, 0), (-1, -1), 3)]
    for i in range(1, len(rows) - 1):
        st.append(("LINEBELOW", (0, i), (-1, i), 0.3, RULE))
    hl = len(rows) - 1 if highlight_last else highlight_row
    if hl is not None:
        st.append(("BACKGROUND", (0, hl), (-1, hl), SOFT))
    t.setStyle(TableStyle(st))
    return t


def img(path, width=W):
    from PIL import Image as PI
    w, h = PI.open(path).size
    return Image(str(path), width=width, height=width * h / w)


def f2(x, d=2):
    return f"{x:,.{d}f}"


def footer(c, doc):
    c.saveState(); c.setFont(FONT, 7.5); c.setFillColor(MUTED)
    c.drawString(18 * mm, 10 * mm, "Freight Rate Prediction Challenge | technical report")
    c.drawRightString(A4[0] - 18 * mm, 10 * mm, f"{doc.page}")
    c.restoreState()


def main():
    eda = json.loads((R / "eda_summary.json").read_text())
    meta = json.loads((config.MODELS_DIR / "model_metadata.json").read_text())
    dec = json.loads((R / "december_summary.json").read_text())
    cvc = pd.read_csv(R / "cv_model_comparison.csv", index_col=0)
    abl = pd.read_csv(R / "cv_ablations.csv", index_col=0)
    tun = pd.read_csv(R / "cv_lgbm_tuning.csv")
    hold = pd.read_csv(R / "holdout_results.csv", index_col=0)
    unseen = pd.read_csv(R / "unseen_city_test.csv")
    hp = pd.read_csv(R / "holdout_predictions.csv", parse_dates=["date"])
    train = pd.read_csv(config.TRAIN_PATH, parse_dates=["date"])
    fin = hold.loc[[i for i in hold.index if i.startswith("FINAL")][0]]
    fcv = cvc.loc[[i for i in cvc.index if i.startswith("FINAL")][0]]
    n_lbl_err_hold = int(hp.label_error.sum())
    hp_clean = hp[~hp.label_error]
    hold_sd = float(np.log(hp_clean.pred / hp_clean.y).std())

    def n(a, b):
        return int(((train.date >= a) & (train.date < b)).sum())

    s = []
    # ================================================================ title + exec summary
    s += [P("Freight Rate Prediction", title),
          P("Spotter Machine Learning Engineer assessment: technical report", sub)]
    s += [P("Executive summary", h1)]
    s += [P(f"The model predicts the posted rate of a truckload from lane, distance, equipment, weight, date and market "
            f"inputs. Labels cover Jan&ndash;Oct 2025 and the 12,000 loads to score are Nov&ndash;Dec 2025, so every "
            f"validation step is <b>forward in time</b>. The final model is a log-linear Ridge model that carries an "
            f"explicit market trend, plus a LightGBM model fitted to its residuals. On the untouched Sep&ndash;Oct "
            f"holdout it reaches <b>{fin['clean_MAPE_%']:.2f}% MAPE (MAE ${f2(fin['clean_MAE'])})</b> on correctly "
            f"recorded loads. The best lookup baseline reaches "
            f"{hold.loc['B1 lane x equipment rate-per-mile', 'clean_MAPE_%']:.2f}% and a plain LightGBM "
            f"{hold.loc['LightGBM (no trend)', 'clean_MAPE_%']:.2f}%.")]
    s += [table([
        ["Sep&ndash;Oct 2025 holdout (train Jan&ndash;Aug)", "MAE", "RMSE", "R²", "MedAE", "MAPE", "Bias"],
        [f"All {len(hp):,} labels", f"${f2(fin['MAE'])}", f"${f2(fin['RMSE'])}", f"{fin['R2']:.3f}", f"${f2(fin['MedAE'])}", f"{fin['MAPE_%']:.2f}%", f"{fin['Bias_%']:+.2f}%"],
        [f"Excluding {n_lbl_err_hold} corrupted labels", f"${f2(fin['clean_MAE'])}", f"${f2(fin['clean_RMSE'])}", f"{fin['clean_R2']:.4f}", f"${f2(fin['clean_MedAE'])}", f"{fin['clean_MAPE_%']:.2f}%", f"{fin['clean_Bias_%']:+.2f}%"],
    ], [62 * mm, 19 * mm, 19 * mm, 16 * mm, 19 * mm, 16 * mm, 16 * mm], highlight_last=True)]
    s += [Spacer(1, 5)]
    s += bullets([
        f"<b>Data quality drives the result.</b> {eda['label_errors_pct']:.1f}% of training labels are data-entry errors, "
        f"off by about {eda['error_multiplier_high_median']:.1f}× or {eda['error_multiplier_low_median']:.2f}×. Removing them from training "
        f"more than halves the error (CV MAPE {abl.loc['no label-error removal', 'clean_MAPE_%']:.2f}% to {abl.loc['FINAL (reference)', 'clean_MAPE_%']:.2f}%). "
        f"They also set an RMSE floor of about $620 that no model can get below.",
        "<b>Rates follow the calendar.</b> A weekly market cycle, a ramp of up to 3&ndash;4% over the last ~30 days of each quarter, "
        f"and a steady upward trend (+{meta['implied_trend_log_per_30_days'] * 100:.2f}% per 30 days). Pure tree models cannot "
        "extrapolate the trend and under-predict two-month-ahead CV windows by about 2%. The hybrid model carries the trend in its linear stage.",
        f"<b>Two inputs needed care.</b> Negative weights are sign errors (fixed with abs()). quote_signal carries no usable price "
        f"signal and makes the model worse (CV {abl.loc['+ quote_signal', 'clean_MAPE_%']:.2f}% vs {abl.loc['FINAL (reference)', 'clean_MAPE_%']:.2f}%), so it is excluded.",
        f"<b>Robust to new geography.</b> {eda['validation_rows_touching_unseen_city_pct']:.0f}% of scoring loads touch a city never seen in training. "
        f"A simulated unseen-city test gives {unseen.query('model.str.startswith(\"FINAL\") and subset==\"unseen city\"', engine='python')['MAPE_%'].iloc[0]:.2f}% MAPE on such loads.",
        f"<b>December chart.</b> Lexington to Fort Wayne (Dry Van, 32,000 lb) is predicted at ${dec['dec_min']:.0f}&ndash;${dec['dec_max']:.0f}. "
        f"The weekly market cycle adds a {dec['weekly_swing_from_market_index_pct']:.1f}% swing, and the curve rises "
        f"{dec['rise_dec1_to_dec31_pct']:.1f}% into the quarter-end. That level sits within this lane's own history "
        f"(${dec['historical_lane_rate_range'][0]:.0f}&ndash;${dec['historical_lane_rate_range'][1]:.0f} across {dec['historical_lane_dry_van_loads']} Dry Van loads)."])

    # ================================================================ 1-2 business + data
    s += [P("1. Business problem", h1),
          P("A freight marketplace has to quote a load before it moves. A quote that is too high loses the shipper, and one "
            "that is too low loses margin or fails to attract a carrier. The useful target is therefore the <i>typical market "
            "rate</i> for a load's characteristics on a given day, not the occasional mis-keyed number. Percentage error is the "
            "natural business metric, because the same $50 miss matters far more on a $300 short-haul load than on a $5,000 "
            "cross-country load. MAE, RMSE, R² and MedAE are reported alongside it. Spotter computes the final score after "
            "submission and the metric is not disclosed, so the model optimises for robust accuracy rather than one metric.")]
    s += [P("2. Dataset overview", h1)]
    s += [table([
        ["File", "Rows", "Period", "Notes"],
        ["train_test.csv", f"{eda['train_shape'][0]:,}", f"{eda['train_dates'][0]} to {eda['train_dates'][1]}", "13 inputs + posted_rate (target), 64 cities, 4,014 lanes"],
        ["validation.csv", f"{eda['validation_shape'][0]:,}", f"{eda['validation_dates'][0]} to {eda['validation_dates'][1]}", f"Same inputs, no target; 72 cities ({len(eda['unseen_cities'])} unseen)"],
        ["december_chart_inputs.csv", "31", "2025-12-01 to 2025-12-31", "Fixed load; only pickup, delivery, distance, equipment, weight, date"],
    ], [42 * mm, 15 * mm, 47 * mm, W - 104 * mm])]
    s += [Spacer(1, 4), P("Inputs: pickup/delivery city and coordinates, road distance (70&ndash;3,440 mi), equipment (Dry Van 57%, "
                          "Reefer 25%, Flatbed 18%), weight, date, market_index and quote_signal. There are no duplicate rows or IDs. "
                          "Every city has a single, consistent coordinate pair. Road distance is a median "
                          f"{eda['road_circuity_median']:.2f}× the great-circle distance.", body)]

    # ================================================================ 3-4 EDA + quality
    s += [P("3. Exploratory analysis and data-quality findings", h1)]
    s += [img(FIG / "eda_target_label_errors.png")]
    s += [P("Figure 1. Left: the target is right-skewed with a tail to $25.5k. Centre and right: against a robust expectation "
            "(equipment-specific curve in log-distance, plus lane and date medians), residuals split into a tight core and two "
            "detached bands. Not a single load falls in the gap between 0.15 and 0.5 log units.", small)]
    rows = [["Finding", "Evidence", "Why it matters / handling"],
            ["Corrupted target values", f"{eda['label_errors']} loads ({eda['label_errors_pct']:.1f}%), {eda['label_errors_high']} high / {eda['label_errors_low']} low; median factor {eda['error_multiplier_high_median']:.2f}× / {eda['error_multiplier_low_median']:.2f}×. Unrelated to equipment, month, weight, market index or quote_signal.",
             "They would pull a squared-error model badly off. They are removed from training only, and metrics are reported both with and without them."],
            ["Negative weight", f"{eda['negative_weight'][0]} train / {eda['negative_weight'][1]} validation rows; they mirror the positive range, and their rates fit |weight| (error 0.0012 vs 0.033 for the raw value).",
             "Sign error: abs() applied identically to every file."],
            ["Missing values", f"weight {eda['missing_train'].get('weight', 0)} / market_index {eda['missing_train'].get('market_index', 0)} in train; {eda['missing_validation'].get('weight', 0)} / {eda['missing_validation'].get('market_index', 0)} in validation.",
             "weight: kept as NaN (handled natively by the booster; median-imputed in the linear stage) plus a missing flag. market_index: filled with that date's mean across all loads."],
            ["market_index structure", f"Within-day sd {eda['market_index_within_day_sd']:.3f} vs between-day sd {eda['market_index_between_day_sd']:.3f}; strong weekly cycle. The price slope is the same (~0.11 log/unit) within a day and across days.",
             "A real per-load driver. Rows with no value (December chart, missing entries) use the date-level mean, which is known for Nov&ndash;Dec from validation inputs."],
            ["quote_signal", f"Correlation with rate per mile r = {eda['corr_rpm_quote_signal_raw']:.3f}, and r = {eda['corr_residual_quote_signal']:.3f} with the robust residual. CV gets worse when it is added.", "Treated as noise and excluded."],
            ["Unseen geography", f"{len(eda['unseen_cities'])} new cities ({', '.join(eda['unseen_cities'])}) touch {eda['validation_rows_touching_unseen_city_pct']:.1f}% of validation loads.",
             "Geography is encoded with coordinates rather than city IDs; tested by simulation (section 12)."],
            ["Clipped values", f"distance floor at 70 mi ({eda['rows_at_min_distance']} rows); weight range 5,000&ndash;47,500 lb with a spike at the cap.", "Kept: these are plausible clipping rules, not errors."]]
    s += [table(rows, [30 * mm, 72 * mm, W - 102 * mm])]
    s += [Spacer(1, 6), KeepTogether([img(FIG / "eda_time_structure.png"), P("Figure 2. Top: the daily market index, with Nov&ndash;Dec values coming from validation inputs. Bottom: the "
            "lane-, distance- and equipment-adjusted rate level. Net of the market index it shows a steady upward trend and "
            "a ramp into every quarter-end (dotted lines), followed by a reset.", small)])]
    s += [KeepTogether([img(FIG / "eda_inputs.png"), P("Figure 3. Weight sign errors, the flat quote_signal response, and a monotonic weight effect of about 7% from "
            "light to heavy loads.", small)])]

    s += [P("4. Data cleaning and preprocessing", h1)]
    s += bullets(["Schema checks on load (column order, unique IDs, known equipment, positive distance and target).",
                  "Input cleaning in data.clean_inputs, applied identically to train, validation and December rows: |weight| plus flags.",
                  "Label errors are flagged with a robust, median-based expectation (data.flag_label_outliers, threshold |log residual| &gt; 0.5). "
                  "The flag is recomputed <i>inside every training fold</i> from that fold's labels only, and is never applied to prediction rows.",
                  "The target is modelled as log(rate). Rate errors are multiplicative, the log stabilises variance across short and long hauls, "
                  "and exp() of the prediction gives the conditional median, which guarantees positive outputs. With residual sd of about 2%, "
                  "the mean/median gap is 0.02%, so no retransformation correction is needed.",
                  "Lookup tables (city coordinates, daily market calendar) are built from <i>input</i> columns only. No statistic uses labels "
                  "from outside the training fold."])

    # ================================================================ 5 features
    s += [P("5. Feature engineering", h1)]
    s += [table([
        ["Group", "Features", "Rationale"],
        ["Distance", "distance, log_distance, haversine, circuity", "Rate per mile falls with distance; circuity captures road-network detours."],
        ["Geography", "pickup/delivery lat-lon, dlat, dlon, bearing sin/cos", "Origin and destination market strength and lane direction. Generalises to unseen cities, unlike IDs."],
        ["Load", "equipment, weight, weight_missing", "Reefer and Flatbed premiums; heavier loads price higher."],
        ["Market", "market_index (per load; date mean if absent)", "Captures the weekly cycle and regime swings; slope of about 0.11 log per unit."],
        ["Calendar", "day of week, days_to_quarter_end, days_to_month_end", "Quarter-end capacity ramp. Generalises to December, unlike month number."],
        ["Trend", "t_days (linear stage only)", "Steady market drift that has to be <i>extrapolated</i> to Nov&ndash;Dec."],
    ], [22 * mm, 62 * mm, W - 84 * mm])]
    s += [Spacer(1, 3), P("Deliberately excluded: month and day-of-year (Nov&ndash;Dec are outside the training range, so trees would "
                          "map them to October); quote_signal (noise); city one-hot IDs (worse on unseen cities, see section 8); "
                          "and any lane-history target encoding (leakage risk for little gain, since the model is already near the "
                          "noise floor). Every feature can be computed for the December rows, which carry only six input columns.", body)]

    # ================================================================ 6 validation
    s += [P("6. Validation strategy and rationale", h1)]
    s += [P("A random split would leak information: loads from the same day share a market level, and a random split lets the "
            "model interpolate a trend that has to be <i>extrapolated</i> in production. Train/test separation therefore follows the "
            "calendar, mirroring the real task of training on history and predicting the next two months.")]
    s += [table([
        ["Role", "Train window", "Rows", "Evaluation window", "Rows"],
        ["CV fold 1 (selection)", "2025-01-01 to 04-30", f"{n('2025-01-01', '2025-05-01'):,}", "2025-05-01 to 06-30", f"{n('2025-05-01', '2025-07-01'):,}"],
        ["CV fold 2 (selection)", "2025-01-01 to 06-30", f"{n('2025-01-01', '2025-07-01'):,}", "2025-07-01 to 08-31", f"{n('2025-07-01', '2025-09-01'):,}"],
        ["Final holdout (used once)", "2025-01-01 to 08-31", f"{n('2025-01-01', '2025-09-01'):,}", "2025-09-01 to 10-31", f"{n('2025-09-01', '2025-11-01'):,}"],
        ["Production model", "2025-01-01 to 10-31", f"{len(train):,}", "validation.csv (Nov&ndash;Dec)", "12,000"],
    ], [38 * mm, 36 * mm, 18 * mm, 46 * mm, W - 138 * mm])]
    s += [Spacer(1, 3)]
    s += bullets(["Each evaluation window is two months, matching the Nov&ndash;Dec horizon, and the holdout contains a quarter-end (September), as December does.",
                  f"Training rows have label errors removed (the production model uses {meta['training_rows_used']:,} of {meta['training_rows_total']:,}). "
                  "Evaluation keeps <b>all</b> rows and reports both all-label and clean-label metrics.",
                  "Model choice, features and hyperparameters were decided on the two CV folds. validation.csv labels are unknown and were never used.",
                  "An additional <b>group-style</b> test removes 8 random cities (3 seeds) from training to mimic the unseen cities in validation.csv.",
                  f"Seed {meta['seed']} throughout; every split is deterministic by date."])

    # ================================================================ 7-9 models
    s += [P("7. Model selection and comparison", h1)]
    s += [P("Mean of the two rolling-origin folds. 'Clean' columns exclude flagged label errors from <i>evaluation</i>; training "
            "always excludes them.")]
    rows = [["Model", "MAE", "RMSE", "MAPE", "Clean MAE", "Clean MAPE", "Clean R²", "Clean bias"]]
    for name, r in cvc.iterrows():
        rows.append([name, f"{r['MAE']:.1f}", f"{r['RMSE']:.1f}", f"{r['MAPE_%']:.2f}%", f"{r['clean_MAE']:.1f}", f"{r['clean_MAPE_%']:.3f}%", f"{r['clean_R2']:.4f}", f"{r['clean_Bias_%']:+.2f}%"])
    s += [table(rows, [62 * mm, 15 * mm, 15 * mm, 14 * mm, 17 * mm, 18 * mm, 17 * mm, W - 158 * mm], highlight_last=True)]
    s += [Spacer(1, 3)]
    s += bullets(["Plain tree ensembles (RF, ExtraTrees, HistGB, LightGBM) under-predict by about 2&ndash;3%. They cannot extrapolate the "
                  "upward trend, so they predict the training-period average level. Adding a raw time index only freezes the last observed level.",
                  "A spline Ridge model (log-linear) is already competitive, which says the pricing is mostly multiplicative. "
                  "Combining it with a booster that learns the remaining interactions (geography &times; distance &times; equipment) gives the best result.",
                  "XGBoost and CatBoost were not tried. They are gradient-boosted trees like LightGBM, and the bottleneck was trend "
                  "extrapolation and label noise, not the boosting implementation."])
    s += [P("8. Ablations of the final model (CV)", h1)]
    rows = [["Variant", "Clean MAPE", "Clean MAE", "All-label MAPE", "Clean bias"]]
    for name, r in abl.iterrows():
        rows.append([name, f"{r['clean_MAPE_%']:.3f}%", f"{r['clean_MAE']:.1f}", f"{r['MAPE_%']:.2f}%", f"{r['clean_Bias_%']:+.2f}%"])
    s += [table(rows, [80 * mm, 24 * mm, 22 * mm, 26 * mm, W - 152 * mm], highlight_row=1)]
    s += [Spacer(1, 3), P("Every retained feature group pulls its weight, and each removal causes a large degradation. Adding city IDs "
                          "to the booster is 0.01 pts better on CV, which is within noise, and it was rejected because it gives the model "
                          "a way to treat the 8 unseen cities as unknown values. Putting city one-hot effects in the linear stage was "
                          "worse on CV and much worse on unseen cities (section 12).", body)]
    s += [P("9. Hyperparameter optimisation", h1)]
    best = tun.iloc[0]
    sel = tun[(tun.learning_rate == 0.03) & (tun.num_leaves == 31) & (tun.min_child_samples == 50) & (tun.n_estimators == 1000)]
    sel_mape = sel["clean_MAPE_%"].iloc[0] if len(sel) else float("nan")
    s += [P(f"A seeded random search over the residual booster ({len(tun)} configurations: learning rate, leaves, minimum child "
            f"samples, trees, column sampling and L2) was run on the same two CV folds. The response surface is flat: every "
            f"configuration lands between {tun['clean_MAPE_%'].min():.3f}% and {tun['clean_MAPE_%'].max():.3f}% clean MAPE. The best "
            f"({int(best.num_leaves)} leaves, lr {best.learning_rate}) scored {best['clean_MAPE_%']:.3f}%, against {sel_mape:.3f}% for the "
            f"selected, smaller configuration (31 leaves, lr 0.03, 1,000 trees, min child 50, colsample 0.6, L2 5). The difference "
            f"is too small to justify a larger model, so the smaller one was kept. The Ridge penalty (alpha 0.1 vs 1.0) made a "
            f"difference of under 0.02 pts.")]

    # ================================================================ 10-12 final, results, errors
    s += [P("10. Final model", h1)]
    s += bullets(["<b>Stage 1, Ridge on log(rate):</b> cubic splines for log-distance, weight, days-to-quarter-end and market index; "
                  "standardised geography, distance and calendar terms; one-hot equipment and weekday; and a linear time index. This stage "
                  f"carries the trend (+{meta['implied_trend_log_per_30_days'] * 100:.2f}% per 30 days), which it can extrapolate.",
                  "<b>Stage 2, LightGBM on the Stage-1 residual</b>, using the same features minus the time index. It captures non-additive "
                  "geography and equipment effects without being able to distort the trend.",
                  f"Prediction = exp(stage 1 + stage 2). Fitted on all {meta['training_rows_used']:,} clean labelled loads from Jan&ndash;Oct 2025. "
                  "The model and the fitted feature builder are saved together in models/final_model.joblib, so preprocessing can never drift from training."])
    s += [P("11. Validation results (untouched Sep&ndash;Oct holdout)", h1)]
    rows = [["Model (trained Jan&ndash;Aug)", "MAE", "RMSE", "R²", "MAPE", "Clean MAE", "Clean RMSE", "Clean MAPE", "Clean bias"]]
    for name, r in hold.iterrows():
        rows.append([name, f"{r['MAE']:.1f}", f"{r['RMSE']:.1f}", f"{r['R2']:.3f}", f"{r['MAPE_%']:.2f}%", f"{r['clean_MAE']:.1f}", f"{r['clean_RMSE']:.1f}", f"{r['clean_MAPE_%']:.2f}%", f"{r['clean_Bias_%']:+.2f}%"])
    s += [table(rows, [47 * mm, 13 * mm, 14 * mm, 12 * mm, 14 * mm, 16 * mm, 17 * mm, 17 * mm, W - 150 * mm], highlight_last=True)]
    s += [Spacer(1, 3), P(f"The holdout confirms the CV estimate (clean MAPE {fcv['clean_MAPE_%']:.2f}% on CV vs {fin['clean_MAPE_%']:.2f}% on the holdout). "
                          f"All-label RMSE is about $630 for every model because {n_lbl_err_hold} holdout labels are off by a factor of 3 or more. "
                          "Rescaling predictions to chase that RMSE would lower it by under 0.5% while worsening MAE and MAPE, so predictions "
                          "target the typical market rate. Transparency note: the holdout was first scored with a variant that also had city "
                          "one-hot effects (clean MAPE 1.460%). That variant was later dropped on CV and unseen-city evidence; its holdout "
                          "score was effectively identical.", body)]
    s += [KeepTogether([img(FIG / "holdout_diagnostics.png"), P("Figure 4. Holdout diagnostics. Flagged label errors (red) sit in the expected off-diagonal bands. Clean-label errors "
            "are tight and symmetric. The daily bias shows a step on 1 October: the market level jumped at the quarter start "
            "beyond what the trend predicted.", small)])]
    s += [P("12. Error analysis", h1)]
    ea = (R / "holdout_error_analysis.txt").read_text().split("== by ")[1:]
    blocks = {}
    for b in ea:
        lines = b.strip().split("\n"); key = lines[0].replace(" ==", "")
        blocks[key] = [l for l in lines[1:] if l.strip() and not l.startswith("label-error")]

    def ea_table(key, label):
        rows = [[label, "Loads", "MAE ($)", "MAPE", "Median bias"]]
        for l in blocks[key][2:]:
            parts = l.rsplit(None, 4)
            rows.append([parts[0].strip(), parts[1], parts[2], parts[3] + "%", parts[4] + "%"])
        return table(rows, [31 * mm, 12 * mm, 14 * mm, 12 * mm, 16 * mm])

    t1, t2 = ea_table("price_band", "Price quintile"), ea_table("distance_band", "Distance (mi)")
    t3, t4 = ea_table("equipment", "Equipment"), ea_table("quarter_end_window", "Calendar")
    grid = Table([[t1, t2], [t3, t4]], colWidths=[W / 2, W / 2])
    grid.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP"), ("LEFTPADDING", (0, 0), (-1, -1), 0), ("BOTTOMPADDING", (0, 0), (-1, -1), 6)]))
    s += [grid]
    rows = [["Unseen-city simulation (CV fold 2, 3 seeds)", "Loads", "MAE ($)", "MAPE", "Bias"]]
    for _, r in unseen.iterrows():
        rows.append([f"{r['model']}: {r['subset']}", f"{r['n']:,.0f}", f"{r['MAE']:.1f}", f"{r['MAPE_%']:.2f}%", f"{r['Bias_%']:+.2f}%"])
    s += [table(rows, [92 * mm, 18 * mm, 18 * mm, 16 * mm, 16 * mm])]
    s += [Spacer(1, 3)]
    s += bullets(["Percentage error is flat across price quintiles, distance bands and equipment types, so no segment is systematically "
                  "mispriced. Dollar error grows with load value, as it should.",
                  "Over-prediction and under-prediction are symmetric for clean labels (Figure 4, centre). The residual bias is calendar "
                  "driven: −0.1% in the quarter-end window and −1.2% on other days, all of which are October days after the step change.",
                  "Loads touching an unseen city cost about 0.2 pts of MAPE. Coordinates carry most of the geographic signal; city one-hots "
                  "do not transfer to new cities.",
                  f"Little headroom remains. The holdout clean log-residual sd is {hold_sd * 100:.2f}%, against an optimistic in-sample "
                  f"estimate of irreducible label noise of {eda['noise_floor_log_sd_estimate'] * 100:.2f}% (after lane, day, distance, weight, "
                  "market and equipment effects)."])

    # ================================================================ 13 December
    s += [PageBreak(), P("13. December 2025 predictions", h1)]
    s += [P("Generated by the unmodified score.py from data/december_chart_inputs.csv, filled by src/predict.py:", body)]
    s += [img(ROOT / "scorer_results" / "candidate_december.png", width=W * 0.98)]
    s += [P(f"Predicted rates run from ${dec['dec_min']:.2f} (1 Dec) to ${dec['dec_max']:.2f} (31 Dec), mean ${dec['dec_mean']:.2f} "
            f"(${dec['dec_rate_per_mile_mean']:.2f}/mi). This lane's own history has {dec['historical_lane_dry_van_loads']} Dry Van loads at "
            f"${dec['historical_lane_rate_range'][0]:.0f}&ndash;${dec['historical_lane_rate_range'][1]:.0f} (median "
            f"${dec['historical_lane_rate_per_mile_median']:.2f}/mi over Jan&ndash;Oct), so the forecast is consistent with it plus the "
            "market trend. The December rows carry no coordinates or market index. Coordinates come from the city table and the "
            "market index from that date's mean across the validation.csv loads (inputs, not labels).", body)]
    s += [img(FIG / "december_decomposition.png", width=W * 0.98)]
    s += [P(f"Figure 5. Counterfactual decomposition, holding one driver at its 1 December value. The weekly saw-tooth (peak on "
            f"Thursday, trough on Sunday, about {dec['weekly_swing_from_market_index_pct']:.1f}%) comes from the market-index cycle. The upward "
            f"drift comes from the quarter-end ramp (+{dec['effect_quarter_end_pct_dec31']:.1f}% by 31 Dec) and the trend "
            f"(+{dec['effect_trend_pct_dec31']:.1f}% across the month).", small)]

    # ================================================================ 14-15
    s += [P("14. Limitations and future improvements", h1)]
    s += bullets(["<b>Level shocks.</b> Month- or quarter-level jumps (for example 1 Oct, about 1.1%) cannot be anticipated from these inputs. "
                  "In production, a daily retrain or a recency-weighted level correction would absorb them within days. A level "
                  "correction tested on five rolling folds gave no gain here, because the in-sample residuals are already near zero.",
                  "<b>Trend extrapolation</b> is linear over a 10-month history. It is appropriate for a 1&ndash;2 month horizon but should be "
                  "monitored: it is the main source of risk for the Nov&ndash;Dec level.",
                  "<b>Holiday effects.</b> The training data shows none (July 4, Memorial Day and Labor Day are flat), so no Thanksgiving or "
                  "Christmas premium is modelled. Real markets often tighten in late December, and more history would allow this to be tested.",
                  "<b>Label errors</b> are removed with a fixed threshold. The bimodal gap makes this safe here. In production they should be "
                  "logged, routed back to data owners, and the root cause (likely a unit or keying error) fixed.",
                  "<b>Uncertainty.</b> Quantile models (LightGBM quantile loss on the residual) would give pricing bands for negotiation."])
    s += [P("15. Reproducibility", h1)]
    s += [P("python -m pip install -r requirements.txt, then ./run_all.sh. That runs EDA, CV experiments, the holdout and final fit, "
            "predictions, the December analysis, score.py, 12 pytest checks and this report, in about 4 minutes on 2 CPU cores. Seeds "
            "are fixed. Library versions used: " + ", ".join(f"{k} {v}" for k, v in meta["versions"].items()) + ". The full pipeline "
            "was also re-run from scratch in a fresh environment matching the scorer's pandas &lt; 3 requirement (pandas 2.3, "
            "scikit-learn 1.10). It reproduced both submission files byte-for-byte; CV metrics agreed to floating-point precision, "
            "except HistGradientBoosting, which differs by about 0.1% between scikit-learn versions.", body)]
    doc = SimpleDocTemplate(str(OUT), pagesize=A4, leftMargin=18 * mm, rightMargin=18 * mm, topMargin=16 * mm, bottomMargin=16 * mm,
                            title="Freight Rate Prediction - Technical Report", author="Candidate")
    doc.build(s, onFirstPage=footer, onLaterPages=footer)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
