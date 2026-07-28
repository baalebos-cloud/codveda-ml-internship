"""
Level 2 - Task 3: K-Means Clustering
Dataset: Customer Churn features (unsupervised - Churn label excluded from
the clustering itself; used only afterward to sanity-check cluster meaning)
"""

from __future__ import annotations

from pathlib import Path
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from churn_preprocessing import load_and_preprocess

OUT_DIR = Path(__file__).resolve().parent / "outputs"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def elbow_method(X: pd.DataFrame, k_range=range(2, 11)) -> list[float]:
    inertias = []
    for k in k_range:
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        km.fit(X)
        inertias.append(km.inertia_)
    return inertias


def run_clustering(k: int = 4) -> None:
    data = load_and_preprocess()
    X = data.X_train  # cluster on scaled, encoded feature space only

    k_range = range(2, 11)
    inertias = elbow_method(X, k_range)

    plt.figure(figsize=(6, 5))
    plt.plot(list(k_range), inertias, marker="o")
    plt.xlabel("Number of clusters (k)")
    plt.ylabel("Inertia")
    plt.title("Elbow Method - Optimal k")
    plt.tight_layout()
    plt.savefig(OUT_DIR / "kmeans_elbow.png", dpi=150)
    print(f"Elbow plot saved to: {OUT_DIR / 'kmeans_elbow.png'}")

    # Final model at chosen k
    model = KMeans(n_clusters=k, random_state=42, n_init=10)
    cluster_labels = model.fit_predict(X)

    # 2D projection for visualization only (clustering itself uses full feature space)
    pca = PCA(n_components=2, random_state=42)
    coords = pca.fit_transform(X)
    plot_df = pd.DataFrame(coords, columns=["PC1", "PC2"])
    plot_df["cluster"] = cluster_labels

    plt.figure(figsize=(7, 6))
    sns.scatterplot(data=plot_df, x="PC1", y="PC2", hue="cluster", palette="tab10")
    plt.title(f"K-Means Clusters (k={k}), PCA projection")
    plt.tight_layout()
    plt.savefig(OUT_DIR / "kmeans_clusters_scatter.png", dpi=150)
    print(f"Cluster scatter plot saved to: {OUT_DIR / 'kmeans_clusters_scatter.png'}")

    # Interpretation aid: churn rate per cluster (label used only for interpretation)
    interp = pd.DataFrame({"cluster": cluster_labels, "churn": data.y_train.values})
    churn_by_cluster = interp.groupby("cluster")["churn"].agg(["mean", "count"])
    churn_by_cluster.columns = ["churn_rate", "n_customers"]
    print("\nChurn rate by cluster (for interpretation only, not used in fitting):")
    print(churn_by_cluster)
    churn_by_cluster.to_csv(OUT_DIR / "kmeans_cluster_churn_rates.csv")

    joblib.dump(model, OUT_DIR / "kmeans_model.joblib")


if __name__ == "__main__":
    run_clustering(k=4)
