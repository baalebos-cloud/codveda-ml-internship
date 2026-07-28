"""
Level 1 - Task 2: Build a Simple Linear Regression Model
Dataset: Boston Housing (house price prediction)

Reuses the exact fitted preprocessing pipeline from Task 1 (no re-fitting,
no leakage) to train and evaluate an OLS linear regression model.
"""

from __future__ import annotations

from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
import joblib

from preprocessing import run_preprocessing, TARGET, OUT_DIR


def train_and_evaluate() -> None:
    data = run_preprocessing()  # reuses Task 1 pipeline, fit on train only

    model = LinearRegression()
    model.fit(data.X_train, data.y_train)

    y_pred = model.predict(data.X_test)
    rmse = np.sqrt(mean_squared_error(data.y_test, y_pred))
    r2 = r2_score(data.y_test, y_pred)

    print(f"\nTest RMSE: {rmse:.3f}")
    print(f"Test R^2:  {r2:.3f}")

    coef_table = pd.DataFrame({
        "feature": data.X_train.columns,
        "coefficient": model.coef_,
    }).sort_values("coefficient", key=abs, ascending=False)

    print("\nCoefficients (sorted by magnitude):")
    print(coef_table.to_string(index=False))

    coef_table.to_csv(OUT_DIR / "linear_regression_coefficients.csv", index=False)
    joblib.dump(model, OUT_DIR / "linear_regression_model.joblib")
    print(f"\nModel and coefficient table saved to: {OUT_DIR}")


if __name__ == "__main__":
    train_and_evaluate()
