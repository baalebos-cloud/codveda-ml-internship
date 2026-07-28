"""
Shared preprocessing for the Churn dataset (churnbigml80 = train, churnbigml20 = test).
Used by Level 2 (logistic regression, k-means) and Level 3 (random forest, SVM) tasks.

Design choices:
- Uses the dataset's OWN pre-defined train/test split rather than re-splitting,
  since churnbigml80/20 are provided as a fixed split -> avoids leakage across
  the split boundary and keeps results comparable across all downstream models.
- All fitting (imputation stats, scaling stats, encoding categories) happens on
  the train set only.
- 'State' is dropped as a high-cardinality identifier-like field with weak
  standalone predictive value relative to the encoding cost; 'Area code' is
  also dropped for the same reason (redundant with State, low cardinality but
  not meaningfully ordinal or informative here).
"""

from __future__ import annotations

from pathlib import Path
from dataclasses import dataclass
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR.parent / "data"
TARGET = "Churn"

DROP_COLS = ["State", "Area code"]
BINARY_COLS = ["International plan", "Voice mail plan"]
NUMERIC_COLS = [
    "Account length", "Number vmail messages", "Total day minutes",
    "Total day calls", "Total day charge", "Total eve minutes",
    "Total eve calls", "Total eve charge", "Total night minutes",
    "Total night calls", "Total night charge", "Total intl minutes",
    "Total intl calls", "Total intl charge", "Customer service calls",
]


@dataclass
class ChurnData:
    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series
    pipeline: ColumnTransformer


def load_raw() -> tuple[pd.DataFrame, pd.DataFrame]:
    train_df = pd.read_csv(DATA_DIR / "churn_train.csv")
    test_df = pd.read_csv(DATA_DIR / "churn_test.csv")
    return train_df, test_df


def build_pipeline() -> ColumnTransformer:
    numeric_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    binary_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(drop="if_binary", handle_unknown="ignore")),
    ])
    return ColumnTransformer(transformers=[
        ("num", numeric_transformer, NUMERIC_COLS),
        ("bin", binary_transformer, BINARY_COLS),
    ])


def load_and_preprocess() -> ChurnData:
    train_df, test_df = load_raw()
    train_df = train_df.drop(columns=DROP_COLS)
    test_df = test_df.drop(columns=DROP_COLS)

    y_train = train_df[TARGET].astype(int)
    y_test = test_df[TARGET].astype(int)
    X_train_raw = train_df.drop(columns=[TARGET])
    X_test_raw = test_df.drop(columns=[TARGET])

    pipeline = build_pipeline()
    pipeline.fit(X_train_raw)  # fit on train only

    X_train = pd.DataFrame(
        pipeline.transform(X_train_raw),
        columns=pipeline.get_feature_names_out(),
        index=X_train_raw.index,
    )
    X_test = pd.DataFrame(
        pipeline.transform(X_test_raw),
        columns=pipeline.get_feature_names_out(),
        index=X_test_raw.index,
    )

    return ChurnData(X_train, X_test, y_train, y_test, pipeline)
