# Loom script: 2–3 minutes, camera on

About 390 spoken words, so roughly 2:40 at a relaxed pace. Have these open in tabs before recording:
the report PDF, `src/models.py`, `src/features.py`, and `scorer_results/candidate_december.png`.

---

**0:00–0:15 | Intro (camera + report title page)**
"Hi, I'm Menasri. This is my Freight Rate Prediction submission. The goal is to price a truckload
from its lane, distance, equipment, weight and date. I treated it as a two-month-ahead forecast,
because the labels run January to October and the loads to score are November and December."

**0:15–0:55 | Key findings + data quality (report Figure 1, then Figure 2)**
"Three findings shaped everything. First, about 1.4% of the labels are data-entry errors, around
three times too high or a quarter of the true rate. You can see the residuals split cleanly, with
nothing in the gap. I drop those rows from training only, and that alone more than halves the error.
Second, negative weights are sign errors, so I take the absolute value. Third, rates follow the
calendar: a weekly market cycle, a ramp into every quarter-end, and a steady upward trend of about
0.6% a month. I also tested quote_signal. It's noise and made the model worse, so it's out."

**0:55–1:25 | Split + validation (report section 6 table)**
"Because of that trend, a random split would be misleading. Everything is split by date: two
rolling folds for model selection, then September–October as an untouched holdout, used once.
Twelve percent of the scoring loads also touch cities that never appear in training, so I simulated
that by removing eight cities and scoring them separately."

**1:25–1:55 | Model choice (report section 7 table → `src/models.py`, `LinearPlusGBM`)**
"Plain tree models can't extrapolate a trend, so they under-predict the future by about 2%. My final
model has two stages. A Ridge model on log-rate carries the trend and the multiplicative structure,
and LightGBM learns the remaining interactions from its residuals. It beat every tree ensemble and
both baselines, and it holds up on unseen cities."

**1:55–2:20 | Code walkthrough (`src/features.py` → `src/predict.py`)**
"In the code, `FeatureBuilder` makes sure train, validation and December rows get identical
features. The December rows have no coordinates or market index, so those come from lookup tables
built from inputs only, never labels. `predict.py` joins on load_id and keeps the template order,
and pytest checks the schema, leakage guards and both output files."

**2:20–2:45 | Results + December chart (`candidate_december.png`)**
"On the holdout, the model gets 1.46% MAPE, about $35 per load, on correctly recorded loads. The
best baseline gets 3.8%. For December, Lexington to Fort Wayne comes out at $831 to $880: a weekly
market cycle peaking midweek, rising into the quarter-end, and consistent with this lane's history.
Thanks for watching."

---

**Recording tips:** keep the camera bubble in a corner that doesn't cover the tables. Zoom the PDF to
about 125%. If you run long, shorten the code section first.
