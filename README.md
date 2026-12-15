# Freight Rate Prediction | Machine Learning

**An End-to-End Machine Learning Solution for Freight Rate Prediction**

A machine learning project focused on predicting freight transportation rates using data exploration, feature engineering, regression modeling, validation strategies, and reproducible prediction pipelines.

---

## Overview

Freight pricing is influenced by multiple factors, including transportation distance, shipment weight, equipment type, pickup and delivery locations, and time-related patterns.

This project develops a data-driven machine learning pipeline to predict freight rates from historical shipment information.

The solution focuses on building a reliable predictive model through systematic data analysis, preprocessing, feature engineering, model evaluation, and final inference.

## Objectives

- Analyze historical freight shipment data.
- Identify important factors influencing freight rates.
- Perform data cleaning and preprocessing.
- Engineer meaningful predictive features.
- Develop and compare regression models.
- Implement a reliable training and validation strategy.
- Generate predictions for unseen freight shipments.
- Produce daily freight rate predictions for December 2025.
- Ensure reproducibility and prediction quality.

## Technology Stack

| Category | Technologies |
|---|---|
| Programming | Python |
| Data Processing | Pandas, NumPy |
| Machine Learning | Scikit-learn |
| Visualization | Matplotlib |
| Model Evaluation | MAE, RMSE, R² |
| Development | Jupyter Notebook, VS Code |
| Version Control | Git, GitHub |

Additional ML libraries are included only where required by the final implementation.

## Project Architecture

```text
freight-rate-prediction/
│
├── data/
│   ├── train_test.csv
│   ├── validation.csv
│   ├── validation_predictions_template.csv
│   └── december_chart_inputs.csv
│
├── notebooks/
│   └── exploratory_analysis.ipynb
│
├── src/
│   ├── preprocessing.py
│   ├── feature_engineering.py
│   ├── train.py
│   ├── evaluate.py
│   └── predict.py
│
├── models/
│
├── reports/
│
├── scorer_results/
│
├── tests/
│
├── validation_predictions.csv
├── score.py
├── requirements.txt
└── README.md
```

*The structure reflects the intended organization; update filenames to match the final repository.*

## Machine Learning Workflow

### 1. Exploratory Data Analysis

- Dataset structure and statistical analysis.
- Missing-value investigation.
- Duplicate identification.
- Numerical and categorical feature analysis.
- Target distribution analysis.
- Outlier investigation.
- Feature relationships and visualization.

### 2. Data Preprocessing

- Missing-value handling.
- Categorical encoding.
- Numerical feature preparation.
- Data consistency checks.
- Prevention of data leakage.

### 3. Feature Engineering

Investigate useful predictive information from available shipment attributes, including:

- Pickup and delivery locations.
- Transportation distance.
- Shipment weight.
- Equipment category.
- Date-based features.
- Route-related interactions.

Features are selected based on their availability at prediction time and their contribution to generalization.

### 4. Model Development

Establish a baseline and evaluate suitable regression algorithms.

Potential candidates include:

- Linear Regression.
- Random Forest Regressor.
- Extra Trees Regressor.
- Gradient Boosting.
- LightGBM.
- XGBoost or CatBoost, where appropriate.

The final model is selected based on measured validation performance, generalization, and computational efficiency.

### 5. Model Evaluation

Evaluate the model using appropriate regression metrics:

| Metric | Purpose |
|---|---|
| MAE | Average absolute prediction error |
| RMSE | Penalizes larger prediction errors |
| R² | Measures explained variance |
| Median Absolute Error | Measures typical absolute error |

Use a held-out development-data split that reflects the prediction problem.

The supplied validation dataset is reserved for final inference.

### 6. Final Prediction

Generate freight rate predictions for all 12,000 unseen shipment records.

**Required output:**

`validation_predictions.csv`

```csv
load_id,predicted_rate
TE-000001,<predicted_value>
TE-000002,<predicted_value>
```

The final file must contain exactly two columns and 12,000 valid, positive predictions.

### 7. December 2025 Forecast

Generate daily predictions for December 1–31, 2025, using the following fixed shipment configuration:

| Parameter | Value |
|---|---|
| Pickup | Lexington |
| Delivery | Fort Wayne |
| Distance | 360 miles |
| Equipment | Dry Van |
| Weight | 32,000 lb |
| Prediction Period | December 1–31, 2025 |

Only the shipment date changes across the 31 predictions.

The resulting visualization is generated using the provided assessment scoring script.

## Installation

Clone the repository:

```bash
git clone https://github.com/YOUR_USERNAME/freight-rate-prediction-ml.git

cd freight-rate-prediction-ml
```

Create a virtual environment:

```bash
python -m venv venv
```

Activate the environment.

Windows:

```bash
venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Execution

Follow the project scripts and notebook instructions to:

1. Explore and preprocess the dataset.
2. Train and validate candidate models.
3. Select the final model.
4. Generate validation predictions.
5. Generate December predictions.

## Validate Submission

Run the provided assessment scoring script:

```bash
python score.py \
  --predictions validation_predictions.csv \
  --december-predictions data/december_chart_inputs.csv
```

Successful validation generates:

```text
scorer_results/
└── candidate_december.png
```

The scoring script verifies the submission structure and December predictions.

## Key Engineering Considerations

- Leakage-aware model validation.
- Reproducible preprocessing and inference.
- Consistent feature transformations.
- Accurate load ID mapping.
- Positive and finite predictions.
- Automated output validation.
- Modular and maintainable Python code.

## Results

Final experimental results will be documented after model execution.

| Evaluation | Result |
|---|---|
| Selected Model | To be updated |
| Validation MAE | To be updated |
| Validation RMSE | To be updated |
| Validation R² | To be updated |
| Validation Predictions | 12,000 |
| December Predictions | 31 |
| Scorer Validation | To be updated |

Only verified experimental results should be reported.

## Deliverables

- Complete source code.
- Data preprocessing and feature engineering pipeline.
- Model training and evaluation scripts.
- Final validation predictions.
- December 2025 prediction chart.
- Technical documentation.
- Reproducible execution instructions.

## Author

**Menasri V**

Machine Learning | Data Science | Python | Predictive Analytics

GitHub: [@menasri2006-svg](https://github.com/menasri2006-svg)

---

*Developed as part of a Machine Learning Engineer technical assessment.*

**Focus: Reliable predictions. Rigorous validation. Reproducible machine learning.**
