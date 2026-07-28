# Codveda Machine Learning Internship

Two portfolio tracks across all three internship levels:

- **House Price Regression** (Level 1) — raw Boston Housing data, cleaned and modeled.
- **Customer Churn Classification** (Levels 2 & 3) — the same fixed train/test
  split (`churnbigml80` / `churnbigml20`) attacked with four different model
  families, so results are directly comparable across techniques.

## Structure

```
data/                              raw source CSVs (untouched)
level1_preprocessing_regression/
    preprocessing.py               Task 1: cleaning, encoding, scaling, split
    linear_regression.py           Task 2: OLS regression on house prices
level2_churn_classification/
    churn_preprocessing.py         shared preprocessing for churn data
    logistic_regression.py         Task 1: binary classifier + ROC curve
    kmeans_clustering.py           Task 3: unsupervised customer segmentation
level3_churn_advanced/
    churn_preprocessing.py         (copy, for standalone runnability)
    random_forest.py               Task 1: tuned RF + feature importance
    svm_classifier.py              Task 2: linear vs RBF kernel comparison
```

Each level folder is self-contained and writes its results to its own
`outputs/` subfolder (models, metrics, plots) — not committed to git, see
`.gitignore`.

## Setup

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

## Running

```bash
# Level 1
cd level1_preprocessing_regression
python preprocessing.py
python linear_regression.py

# Level 2
cd ../level2_churn_classification
python logistic_regression.py
python kmeans_clustering.py

# Level 3
cd ../level3_churn_advanced
python random_forest.py
python svm_classifier.py
```

## Results Summary

| Task | Model | Key Metric | Score |
|---|---|---|---|
| L1 | Linear Regression | Test R² | 0.66 |
| L2 | Logistic Regression | ROC-AUC | 0.83 |
| L2 | K-Means (k=4) | — | segmentation, not accuracy-scored |
| L3 | Random Forest (tuned) | Test F1 | 0.86 |
| L3 | SVM (RBF kernel) | ROC-AUC | 0.92 |

Data leakage guardrails used throughout: all scalers/imputers/encoders are
fit on the training split only, then applied (not re-fit) to test data. The
churn tasks reuse the dataset's own pre-defined 80/20 split rather than
re-splitting, so results are comparable across Levels 2 and 3.

## Internship Info

Codveda Technology — [support@codveda.com](mailto:support@codveda.com) — [www.codveda.com](https://www.codveda.com)
