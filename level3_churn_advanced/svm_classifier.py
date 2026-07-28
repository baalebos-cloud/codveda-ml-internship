"""
Level 3 - Task 2: Support Vector Machine (SVM) for Classification
Dataset: Customer Churn (churnbigml80 = train, churnbigml20 = test)

Compares a linear kernel vs an RBF kernel on the identical train/test split
used by the Random Forest task, so results are directly comparable.
Decision boundary is visualized on a 2D PCA projection for illustration only
(the models themselves are trained on the full feature space).
"""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.svm import SVC
from sklearn.decomposition import PCA
from sklearn.metrics import accuracy_score, precision_score, recall_score, roc_auc_score
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import joblib

from churn_preprocessing import load_and_preprocess

OUT_DIR = Path(__file__).resolve().parent / "outputs"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def evaluate_kernel(kernel: str, data) -> dict:
    model = SVC(kernel=kernel, probability=True, class_weight="balanced", random_state=42)
    model.fit(data.X_train, data.y_train)

    y_pred = model.predict(data.X_test)
    y_proba = model.predict_proba(data.X_test)[:, 1]

    metrics = {
        "kernel": kernel,
        "accuracy": accuracy_score(data.y_test, y_pred),
        "precision": precision_score(data.y_test, y_pred),
        "recall": recall_score(data.y_test, y_pred),
        "auc": roc_auc_score(data.y_test, y_proba),
    }
    return metrics, model


def plot_decision_boundary(model_kernel: str, data, out_path: Path) -> None:
    """Illustrative-only 2D decision boundary via PCA projection + a fresh SVM
    refit in that 2D space (the primary model above is trained on full features)."""
    pca = PCA(n_components=2, random_state=42)
    X_train_2d = pca.fit_transform(data.X_train)

    svm_2d = SVC(kernel=model_kernel, class_weight="balanced", random_state=42)
    svm_2d.fit(X_train_2d, data.y_train)

    x_min, x_max = X_train_2d[:, 0].min() - 1, X_train_2d[:, 0].max() + 1
    y_min, y_max = X_train_2d[:, 1].min() - 1, X_train_2d[:, 1].max() + 1
    xx, yy = np.meshgrid(np.linspace(x_min, x_max, 200), np.linspace(y_min, y_max, 200))
    Z = svm_2d.predict(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)

    plt.figure(figsize=(7, 6))
    plt.contourf(xx, yy, Z, alpha=0.25, cmap="coolwarm")
    plt.scatter(X_train_2d[:, 0], X_train_2d[:, 1], c=data.y_train, cmap="coolwarm",
                edgecolor="k", s=15, alpha=0.7)
    plt.xlabel("PC1")
    plt.ylabel("PC2")
    plt.title(f"SVM Decision Boundary ({model_kernel} kernel, PCA-2D illustration)")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)


def train_and_evaluate() -> None:
    data = load_and_preprocess()

    results = []
    for kernel in ["linear", "rbf"]:
        metrics, model = evaluate_kernel(kernel, data)
        results.append(metrics)
        joblib.dump(model, OUT_DIR / f"svm_{kernel}_model.joblib")
        plot_decision_boundary(kernel, data, OUT_DIR / f"svm_{kernel}_decision_boundary.png")

    results_df = pd.DataFrame(results)
    print("\nKernel comparison:")
    print(results_df.to_string(index=False))
    results_df.to_csv(OUT_DIR / "svm_kernel_comparison.csv", index=False)
    print(f"\nArtifacts saved to: {OUT_DIR}")


if __name__ == "__main__":
    train_and_evaluate()
