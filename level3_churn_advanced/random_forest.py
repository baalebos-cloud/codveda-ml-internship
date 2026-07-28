"""
Level 3 - Task 1: Build a Random Forest Classifier
Dataset: Customer Churn (churnbigml80 = train, churnbigml20 = test)
"""

from __future__ import annotations

from pathlib import Path
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.metrics import classification_report, f1_score
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import joblib

from churn_preprocessing import load_and_preprocess

OUT_DIR = Path(__file__).resolve().parent / "outputs"
OUT_DIR.mkdir(parents=True, exist_ok=True)

PARAM_GRID = {
    "n_estimators": [100, 200, 400],
    "max_depth": [None, 8, 16],
    "min_samples_leaf": [1, 2, 4],
}


def train_and_evaluate() -> None:
    data = load_and_preprocess()

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    grid = GridSearchCV(
        RandomForestClassifier(random_state=42, class_weight="balanced"),
        PARAM_GRID,
        scoring="f1",
        cv=cv,
        n_jobs=-1,
    )
    grid.fit(data.X_train, data.y_train)

    print(f"Best params: {grid.best_params_}")
    print(f"Best CV F1: {grid.best_score_:.3f}")

    best_model = grid.best_estimator_
    y_pred = best_model.predict(data.X_test)

    print("\nHeld-out test set performance:")
    print(classification_report(data.y_test, y_pred, digits=3))
    print(f"Test F1: {f1_score(data.y_test, y_pred):.3f}")

    importances = pd.DataFrame({
        "feature": data.X_train.columns,
        "importance": best_model.feature_importances_,
    }).sort_values("importance", ascending=False)

    print("\nTop 10 features by importance:")
    print(importances.head(10).to_string(index=False))
    importances.to_csv(OUT_DIR / "rf_feature_importance.csv", index=False)

    plt.figure(figsize=(8, 6))
    top15 = importances.head(15)
    plt.barh(top15["feature"][::-1], top15["importance"][::-1])
    plt.xlabel("Importance")
    plt.title("Random Forest - Top 15 Feature Importances")
    plt.tight_layout()
    plt.savefig(OUT_DIR / "rf_feature_importance.png", dpi=150)

    joblib.dump(best_model, OUT_DIR / "random_forest_model.joblib")
    print(f"\nModel and artifacts saved to: {OUT_DIR}")


if __name__ == "__main__":
    train_and_evaluate()
