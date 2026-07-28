"""
Level 1 - Task 1: Data Preprocessing for Machine Learning
Dataset: Boston Housing (house price prediction)

Pipeline:
  1. Load raw whitespace-delimited data (no header) and assign column names
  2. Handle missing values (median imputation for numeric features)
  3. Encode categorical variables (CHAS is a binary categorical flag; RAD is
     treated as categorical since it indexes highway-access zones rather than
     representing a continuous quantity)
  4. Split into train/test BEFORE scaling, to avoid data leakage
  5. Standardize numeric features (scaler fit on train only, applied to both)
"""

from __future__ import annotations

import pandas as pd
from pathlib import Path
from dataclasses import dataclass

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
import joblib

BASE_DIR = Path(__file__).resolve().parent
RAW_PATH = BASE_DIR.parent / "data" / "house_raw.csv"
OUT_DIR = BASE_DIR / "outputs"
OUT_DIR.mkdir(parents=True, exist_ok=True)

COLUMN_NAMES = [
    "CRIM", "ZN", "INDUS", "CHAS", "NOX", "RM", "AGE",
    "DIS", "RAD", "TAX", "PTRATIO", "B", "LSTAT", "MEDV",
]
TARGET = "MEDV"
CATEGORICAL_COLS = ["CHAS", "RAD"]
NUMERIC_COLS = [c for c in COLUMN_NAMES if c not in CATEGORICAL_COLS + [TARGET]]


@dataclass
class PreprocessedData:
    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series
    pipeline: Pipeline


def load_raw_data(path: Path = RAW_PATH) -> pd.DataFrame:
    return pd.read_csv(path, sep=r"\s+", header=None, names=COLUMN_NAMES)


def build_preprocessing_pipeline() -> ColumnTransformer:
    numeric_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", drop="if_binary")),
    ])
    return ColumnTransformer(transformers=[
        ("num", numeric_transformer, NUMERIC_COLS),
        ("cat", categorical_transformer, CATEGORICAL_COLS),
    ])


def run_preprocessing(test_size: float = 0.2, random_state: int = 42) -> PreprocessedData:
    df = load_raw_data()

    missing_report = df.isnull().sum()
    n_missing = int(missing_report.sum())
    print(f"Missing values found: {n_missing}")
    if n_missing > 0:
        print(missing_report[missing_report > 0])

    X = df.drop(columns=[TARGET])
    y = df[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )

    preprocessor = build_preprocessing_pipeline()
    preprocessor.fit(X_train)

    X_train_processed = preprocessor.transform(X_train)
    X_test_processed = preprocessor.transform(X_test)

    feature_names = preprocessor.get_feature_names_out()
    X_train_df = pd.DataFrame(X_train_processed, columns=feature_names, index=X_train.index)
    X_test_df = pd.DataFrame(X_test_processed, columns=feature_names, index=X_test.index)

    X_train_df.assign(**{TARGET: y_train}).to_csv(OUT_DIR / "train_processed.csv", index=False)
    X_test_df.assign(**{TARGET: y_test}).to_csv(OUT_DIR / "test_processed.csv", index=False)
    joblib.dump(preprocessor, OUT_DIR / "preprocessing_pipeline.joblib")

    print(f"\nTrain shape: {X_train_df.shape}, Test shape: {X_test_df.shape}")
    print(f"Artifacts written to: {OUT_DIR}")

    return PreprocessedData(X_train_df, X_test_df, y_train, y_test, preprocessor)


if __name__ == "__main__":
    run_preprocessing()
