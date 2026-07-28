"""
Level 2 - Task 1: Logistic Regression for Binary Classification
Dataset: Customer Churn (churnbigml80 = train, churnbigml20 = test)
"""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, roc_auc_score, roc_curve,
)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import joblib

from churn_preprocessing import load_and_preprocess

OUT_DIR = Path(__file__).resolve().parent / "outputs"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def train_and_evaluate() -> None:
    data = load_and_preprocess()

    model = LogisticRegression(max_iter=1000, class_weight="balanced")
    model.fit(data.X_train, data.y_train)

    y_pred = model.predict(data.X_test)
    y_proba = model.predict_proba(data.X_test)[:, 1]

    acc = accuracy_score(data.y_test, y_pred)
    prec = precision_score(data.y_test, y_pred)
    rec = recall_score(data.y_test, y_pred)
    auc = roc_auc_score(data.y_test, y_proba)

    print(f"Accuracy:  {acc:.3f}")
    print(f"Precision: {prec:.3f}")
    print(f"Recall:    {rec:.3f}")
    print(f"ROC-AUC:   {auc:.3f}")

    # Odds ratios = exp(coefficient)
    odds_ratios = pd.DataFrame({
        "feature": data.X_train.columns,
        "coefficient": model.coef_[0],
        "odds_ratio": np.exp(model.coef_[0]),
    }).sort_values("odds_ratio", ascending=False)
    print("\nTop features by odds ratio:")
    print(odds_ratios.head(10).to_string(index=False))
    odds_ratios.to_csv(OUT_DIR / "logreg_odds_ratios.csv", index=False)

    fpr, tpr, _ = roc_curve(data.y_test, y_proba)
    plt.figure(figsize=(6, 5))
    plt.plot(fpr, tpr, label=f"AUC = {auc:.3f}")
    plt.plot([0, 1], [0, 1], linestyle="--", color="gray")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("Logistic Regression ROC Curve - Churn Prediction")
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUT_DIR / "logreg_roc_curve.png", dpi=150)
    print(f"\nROC curve saved to: {OUT_DIR / 'logreg_roc_curve.png'}")

    joblib.dump(model, OUT_DIR / "logistic_regression_model.joblib")


if __name__ == "__main__":
    train_and_evaluate()
