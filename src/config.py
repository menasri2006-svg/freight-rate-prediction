"""Central configuration: paths, seeds, split boundaries, cleaning thresholds."""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

TRAIN_PATH = DATA_DIR / "train_test.csv"
VALIDATION_PATH = DATA_DIR / "validation.csv"
TEMPLATE_PATH = DATA_DIR / "validation_predictions_template.csv"
DECEMBER_PATH = DATA_DIR / "december_chart_inputs.csv"
PREDICTIONS_PATH = ROOT / "validation_predictions.csv"
MODEL_PATH = MODELS_DIR / "final_model.joblib"

SEED = 42
TARGET = "posted_rate"
ID_COL = "load_id"

# Labelled data spans 2025-01-01 .. 2025-10-31; the scoring set is Nov-Dec 2025.
# All validation is forward-in-time to mirror that.
CV_FOLDS = [  # (train_end_exclusive, valid_start, valid_end_exclusive) -> rolling-origin folds
    ("2025-05-01", "2025-05-01", "2025-07-01"),
    ("2025-07-01", "2025-07-01", "2025-09-01"),
]
HOLDOUT_START = "2025-09-01"  # untouched final holdout: Sep + Oct 2025
HOLDOUT_END = "2025-11-01"

# A label is treated as a data-entry error when |log(rate / robust expectation)| exceeds this.
# The residual distribution is bimodal: ~98.6% of loads sit within +/-0.15 log units and the
# corrupted labels sit beyond +/-0.55 with an almost empty gap in between (see EDA).
LABEL_OUTLIER_LOG_THRESHOLD = 0.5

ROAD_CIRCUITY = 1.18  # median road-miles / great-circle-miles in the training data
