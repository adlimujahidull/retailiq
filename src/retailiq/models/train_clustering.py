"""
Training script for RFM Customer Segmentation via K-Means Clustering.
"""

from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from retailiq.config import FIGURES_DIR, MODELS_DIR, PROCESSED_DATA_DIR, SEED


def load_rfm_dataset(processed_dir: Path = PROCESSED_DATA_DIR) -> pd.DataFrame:
    """Loads engineered RFM customer parquet dataset."""
    filepath = processed_dir / "rfm_features.parquet"
    if not filepath.exists():
        raise FileNotFoundError(f"RFM dataset not found at {filepath}. Run build_dataset.py first.")
    return pd.read_parquet(filepath)


def train_and_evaluate_clustering(k: int = 4):
    print("=== Training RFM Customer Segmentation (K-Means) ===")
    df = load_rfm_dataset()

    rfm_cols = ["recency", "frequency", "monetary"]
    X = df[rfm_cols].copy()

    # Log transformation for right-skewed RFM distributions
    X_log = np.log1p(X)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_log)

    print(f"Customer dataset shape: {X.shape}")

    # Evaluate k from 2 to 6
    k_eval = {}
    for k_cand in range(2, 7):
        kmeans_cand = KMeans(n_clusters=k_cand, random_state=SEED, n_init=10)
        labels = kmeans_cand.fit_predict(X_scaled)
        sil = silhouette_score(X_scaled, labels, sample_size=5000)
        k_eval[k_cand] = {"inertia": kmeans_cand.inertia_, "silhouette": sil}
        print(f"K={k_cand}: Silhouette Score={sil:.4f}, Inertia={kmeans_cand.inertia_:.2f}")

    # Fit final model with chosen k (default 4 clusters)
    kmeans = KMeans(n_clusters=k, random_state=SEED, n_init=10)
    cluster_labels = kmeans.fit_predict(X_scaled)
    df["cluster"] = cluster_labels

    # Map cluster numbers to business persona labels based on mean RFM values
    profile = df.groupby("cluster")[rfm_cols].mean().reset_index()

    # Sort by monetary / recency to assign meaningful segment names
    # Segments: Champions, Loyal Customers, At Risk, Recent New/Low Value
    persona_map = {}
    for cluster_id in range(k):
        r_mean = profile.loc[profile["cluster"] == cluster_id, "recency"].values[0]
        m_mean = profile.loc[profile["cluster"] == cluster_id, "monetary"].values[0]
        f_mean = profile.loc[profile["cluster"] == cluster_id, "frequency"].values[0]

        if r_mean < profile["recency"].median() and m_mean > profile["monetary"].median():
            persona_map[cluster_id] = "High-Value Champions"
        elif r_mean < profile["recency"].median() and m_mean <= profile["monetary"].median():
            persona_map[cluster_id] = "Recent Active Low-Spend"
        elif r_mean >= profile["recency"].median() and m_mean > profile["monetary"].median():
            persona_map[cluster_id] = "At-Risk High Spenders"
        else:
            persona_map[cluster_id] = "Dormant / Churned"

    df["segment_name"] = df["cluster"].map(persona_map)

    print("\nCustomer Segment Summary:")
    segment_summary = (
        df.groupby("segment_name")
        .agg(
            customer_count=("customer_unique_id", "count"),
            avg_recency_days=("recency", "mean"),
            avg_frequency=("frequency", "mean"),
            avg_monetary=("monetary", "mean"),
        )
        .round(2)
    )
    print(segment_summary)

    # Plot RFM profiles
    plt.figure(figsize=(10, 6))
    sns.barplot(data=profile.melt(id_vars="cluster"), x="cluster", y="value", hue="variable")
    plt.title("RFM Cluster Profiles (Mean Values)")
    plt.tight_layout()

    plot_path = FIGURES_DIR / "cluster_rfm_profiles.png"
    plt.savefig(plot_path, dpi=300)
    plt.close()
    print(f"Saved cluster profile figure to: {plot_path}")

    # Package clustering model artifact with scaler and persona map
    artifact = {
        "scaler": scaler,
        "kmeans": kmeans,
        "persona_map": persona_map,
        "rfm_cols": rfm_cols,
    }

    model_output_path = MODELS_DIR / "customer_segmentation_model.joblib"
    joblib.dump(artifact, model_output_path)
    print(f"Saved clustering artifact to: {model_output_path}")

    return artifact, segment_summary


if __name__ == "__main__":
    train_and_evaluate_clustering()
