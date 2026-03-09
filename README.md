# Diabetes Classification with Logistic Regression and XGBoost

This repository contains a notebook-based machine learning project for binary diabetes classification on tabular health data. It starts with data validation and exploratory analysis, builds reproducible preprocessing pipelines, compares a linear baseline to a nonlinear tree-based model, tunes the stronger model with Optuna, and selects a recall-oriented decision threshold using out-of-fold predictions.

## Project goal

The goal is to predict whether a patient belongs to the positive diabetes class from structured clinical and demographic variables. The notebook is written with a screening-style use case in mind, so model selection is not based on accuracy alone. Instead, the project focuses on ROC-AUC, PR-AUC, recall, precision, and threshold selection.

## Dataset

Expected file name:

`diabetes_prediction_dataset.csv`

Expected location:

- either in the repository root, or
- in the same working directory from which the notebook is run.

The dataset used in the notebook contains the following fields:

- `gender`
- `age`
- `hypertension`
- `heart_disease`
- `smoking_history`
- `bmi`
- `HbA1c_level`
- `blood_glucose_level`
- `diabetes`

## What the notebook does

1. Loads the raw dataset and checks its structure.
2. Verifies missing values and duplicate rows.
3. Performs exploratory data analysis for distributions, target imbalance, and feature behavior.
4. Uses one-hot encoding only for EDA correlation inspection.
5. Builds reusable preprocessing pipelines for modeling.
6. Applies a cleaning function that merges `former`, `not current`, and `ever` smoking-history labels into a shared `ever` category.
7. Trains a scaled Logistic Regression baseline.
8. Trains an XGBoost baseline without scaling.
9. Tunes XGBoost with Optuna using cross-validated ROC-AUC.
10. Chooses a recall-oriented threshold from out-of-fold training predictions instead of tuning the threshold on the test set.
11. Interprets the final XGBoost model through feature importance.

## Main results from the notebook

After duplicate removal, the dataset contains 96,146 rows and remains imbalanced, with the positive class making up about 8.8% of observations.

The notebook reports the following test-set performance for the tuned XGBoost model with an out-of-fold threshold chosen to target recall >= 0.85:

- ROC-AUC: about **0.980**
- PR-AUC: about **0.895**
- Recall: about **0.859**
- Precision: about **0.635**
- F1: about **0.730**

This operating point reflects the screening-oriented framing of the project: the threshold is chosen to preserve high recall while maintaining as much precision as possible under that recall constraint.

## What the notebook shows

This notebook demonstrates:

- clear problem framing
- explicit handling of class imbalance in evaluation
- separation of model fitting and threshold choice
- pipeline-based preprocessing
- comparison of linear and nonlinear baselines
- cross-validated hyperparameter tuning
- basic model interpretation

## Repository structure

```text
.
├── notebooks/
│   └── diabetes_classification.ipynb
├── README.md
├── requirements.txt
└── .gitignore
```

## Environment setup

Create and activate a Python environment, then install dependencies:

```bash
pip install -r requirements.txt
```

## How to run

1. Download the dataset and place `diabetes_prediction_dataset.csv` in the repository root.
2. Open `notebooks/diabetes_classification.ipynb` in Jupyter Notebook, JupyterLab, or VS Code.
3. Run the notebook from top to bottom.

## Key methodological choices

### Why Logistic Regression is scaled

Logistic Regression is sensitive to feature scale because its optimization and regularization depend on the relative magnitude of numeric variables. Standardization is therefore applied to numeric columns in the Logistic Regression pipeline.

### Why XGBoost is not scaled

Tree-based models split on thresholds rather than relying on distance or gradient geometry in the same way as linear models, so scaling is not necessary for XGBoost.

### Why recall matters here

The notebook treats the task as a screening-oriented classification problem. In that setting, missing true diabetic cases is generally more costly than producing some false positives, so recall is treated as an important operating constraint.

### Why the threshold is chosen from out-of-fold predictions

The project avoids selecting the decision threshold directly on the test set. Instead, out-of-fold predictions on the training set are used to choose a threshold that reaches a target recall. This makes the final test evaluation more defensible.

## Notes

This repository contains a notebook implementation rather than a packaged Python module. The emphasis is on clarity, reproducibility, and methodological reasoning.
