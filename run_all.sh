#!/usr/bin/env bash
# End-to-end reproduction: EDA -> CV experiments -> holdout + final fit -> predictions -> scorer -> tests -> report
set -euo pipefail
cd "$(dirname "$0")"
python -m src.eda
python -m src.experiments            # ~3 min on 2 CPU cores (model comparison, ablations, tuning, unseen-city test)
python -m src.train                  # Sep-Oct holdout evaluation, then refit on all labelled data
python -m src.predict                # validation_predictions.csv + data/december_chart_inputs.csv
python -m src.december_analysis
python score.py --predictions validation_predictions.csv --december-predictions data/december_chart_inputs.csv
python -m pytest -q
python reports/build_report.py
