import os
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # Prevents macOS GUI backend blocking
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.decomposition import PCA

# Reproducibility
RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)

FEATURES = [
    "avg_balance",
    "monthly_deposits",
    "monthly_withdrawals",
    "upi_transactions",
    "atm_visits",
]

ARTIFACT_DIR = "artifacts"
os.makedirs(ARTIFACT_DIR, exist_ok=True)


def generate_data() -> pd.DataFrame:
    """
    Generate 500 simulated savings accounts:
    - 490 regular accounts across 3 hidden behavioural groups
    - 10 deliberately odd accounts (planted outliers)
    """
    # Group 1: Salaried Savers (high balance, regular low deposits, low withdrawals)
    n1 = 165
    salaried = pd.DataFrame({
        "avg_balance": np.clip(np.random.normal(190000, 45000, n1), 60000, 360000),
        "monthly_deposits": np.clip(np.random.normal(4, 1.5, n1), 1, 10),
        "monthly_withdrawals": np.clip(np.random.normal(3, 1.5, n1), 0, 8),
        "upi_transactions": np.clip(np.random.normal(22, 8, n1), 5, 45),
        "atm_visits": np.clip(np.random.normal(1.5, 1.0, n1), 0, 4),
        "true_group": "Salaried Savers",
        "is_planted_outlier": False,
    })

    # Group 2: Daily-Spend Users (small balance, frequent UPI, frequent withdrawals)
    n2 = 165
    daily_spend = pd.DataFrame({
        "avg_balance": np.clip(np.random.normal(24000, 11000, n2), 1000, 60000),
        "monthly_deposits": np.clip(np.random.normal(14, 4, n2), 6, 26),
        "monthly_withdrawals": np.clip(np.random.normal(22, 5, n2), 10, 36),
        "upi_transactions": np.clip(np.random.normal(76, 11, n2), 48, 100),
        "atm_visits": np.clip(np.random.normal(2, 1.0, n2), 0, 5),
        "true_group": "Daily-Spend Users",
        "is_planted_outlier": False,
    })

    # Group 3: Cash-Heavy Users (mid balance, low UPI, high ATM visits)
    n3 = 160
    cash_heavy = pd.DataFrame({
        "avg_balance": np.clip(np.random.normal(75000, 22000, n3), 15000, 145000),
        "monthly_deposits": np.clip(np.random.normal(8, 2.5, n3), 2, 15),
        "monthly_withdrawals": np.clip(np.random.normal(14, 3.5, n3), 6, 24),
        "upi_transactions": np.clip(np.random.normal(10, 5, n3), 0, 25),
        "atm_visits": np.clip(np.random.normal(11, 1.8, n3), 7, 15),
        "true_group": "Cash-Heavy Users",
        "is_planted_outlier": False,
    })

    # 10 Deliberately Odd Accounts (strictly within valid input bounds)
    outliers_data = [
        [495000, 0, 0, 0, 0],      # Dormant very high balance
        [480000, 1, 0, 1, 0],      # Near-dormant very high balance
        [465000, 0, 1, 0, 0],      # Dormant high balance, single withdrawal
        [490000, 29, 39, 98, 15],  # Extreme activity across every metric + max balance
        [455000, 26, 36, 95, 14],  # High balance + heavy digital + heavy cash
        [1200, 30, 40, 100, 15],   # Tiny balance + max churn + max ATM + max UPI
        [390000, 30, 0, 0, 15],    # Max deposits, zero withdrawals, max ATM visits
        [430000, 0, 40, 4, 15],    # High balance, zero deposits, max withdrawals/ATM
        [475000, 0, 0, 99, 14],    # High balance + max UPI + max ATM, no ledger deposits
        [4500, 29, 38, 97, 15],    # Low balance + extreme cash and digital velocity
    ]
    outliers = pd.DataFrame(outliers_data, columns=FEATURES)
    outliers["true_group"] = "Planted Outlier"
    outliers["is_planted_outlier"] = True

    df = pd.concat([salaried, daily_spend, cash_heavy, outliers], ignore_index=True)

    # Round counts to integers and balance to nearest rupee
    df["avg_balance"] = df["avg_balance"].round(0).astype(int)
    for col in ["monthly_deposits", "monthly_withdrawals", "upi_transactions", "atm_visits"]:
        df[col] = df[col].round(0).astype(int)

    # Shuffle rows
    df = df.sample(frac=1, random_state=RANDOM_STATE).reset_index(drop=True)
    return df


def assign_readable_names(kmeans: KMeans, scaler: StandardScaler) -> dict:
    """
    Dynamically map numeric cluster IDs (0, 1, 2) to business names
    using unscaled centroid characteristics.
    """
    centroids = pd.DataFrame(
        scaler.inverse_transform(kmeans.cluster_centers_),
        columns=FEATURES,
    )
    salaried_id = int(centroids["avg_balance"].idxmax())
    remaining = [i for i in range(len(centroids)) if i != salaried_id]
    daily_id = int(centroids.loc[remaining, "upi_transactions"].idxmax())
    cash_id = [i for i in remaining if i != daily_id][0]

    return {
        salaried_id: "Salaried Savers",
        daily_id: "Daily-Spend Users",
        cash_id: "Cash-Heavy Users",
    }


def evaluate_k_range(X_scaled: np.ndarray, k_values=range(2, 9)):
    """Compute inertia and silhouette scores across k values and save plot."""
    inertias = []
    silhouettes = []

    for k in k_values:
        km = KMeans(n_clusters=k, n_init=20, random_state=RANDOM_STATE)
        labels = km.fit_predict(X_scaled)
        inertias.append(km.inertia_)
        silhouettes.append(silhouette_score(X_scaled, labels))

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    axes[0].plot(list(k_values), inertias, marker="o", linewidth=2, color="#1f77b4")
    axes[0].set_title("Elbow Method (Inertia vs k)")
    axes[0].set_xlabel("Number of Clusters (k)")
    axes[0].set_ylabel("Inertia")
    axes[0].grid(True, linestyle="--", alpha=0.5)

    axes[1].plot(list(k_values), silhouettes, marker="s", linewidth=2, color="#2ca02c")
    axes[1].set_title("Silhouette Score vs k")
    axes[1].set_xlabel("Number of Clusters (k)")
    axes[1].set_ylabel("Silhouette Score")
    axes[1].grid(True, linestyle="--", alpha=0.5)

    plt.tight_layout()
    plt.savefig(os.path.join(ARTIFACT_DIR, "elbow_silhouette.png"), dpi=150)
    plt.close()

    return dict(zip(k_values, zip(inertias, silhouettes)))


def plot_pca_clusters(X_scaled: np.ndarray, df: pd.DataFrame, kmeans: KMeans, cluster_names: dict):
    """Project scaled accounts to 2D via PCA and highlight unusual accounts."""
    pca = PCA(n_components=2, random_state=RANDOM_STATE)
    coords = pca.fit_transform(X_scaled)
    centroid_coords = pca.transform(kmeans.cluster_centers_)

    plt.figure(figsize=(9, 6))
    colors = ["#1f77b4", "#2ca02c", "#ff7f0e"]

    for cluster_id, color in zip(sorted(cluster_names.keys()), colors):
        mask = (df["cluster"] == cluster_id) & (~df["is_unusual"])
        plt.scatter(
            coords[mask, 0],
            coords[mask, 1],
            c=color,
            label=cluster_names[cluster_id],
            alpha=0.65,
            s=40,
        )

    # Mark flagged unusual accounts
    unusual_mask = df["is_unusual"]
    plt.scatter(
        coords[unusual_mask, 0],
        coords[unusual_mask, 1],
        facecolors="none",
        edgecolors="red",
        linewidths=2,
        s=130,
        label="Unusual (Top 2% Distance)",
    )

    # Mark centroids
    plt.scatter(
        centroid_coords[:, 0],
        centroid_coords[:, 1],
        c="black",
        marker="X",
        s=180,
        label="Cluster Centres",
    )

    var_exp = pca.explained_variance_ratio_ * 100
    plt.title("Savings-Account Behaviour Groups (PCA Projection)")
    plt.xlabel(f"PC1 ({var_exp[0]:.1f}% variance)")
    plt.ylabel(f"PC2 ({var_exp[1]:.1f}% variance)")
    plt.legend()
    plt.grid(True, linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.savefig(os.path.join(ARTIFACT_DIR, "pca_clusters.png"), dpi=150)
    plt.close()


def main():
    df = generate_data()
    X = df[FEATURES].values

    # 1. Scale features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # 2. Evaluate k with Elbow & Silhouette
    k_metrics = evaluate_k_range(X_scaled, k_values=range(2, 9))
    print("\n--- Elbow & Silhouette Comparison (including Stretch k=2 and k=6) ---")
    for k in [2, 3, 4, 5, 6]:
        inertia, sil = k_metrics[k]
        print(f"k = {k} | Inertia: {inertia:8.2f} | Silhouette: {sil:.4f}")

    # 3. Fit K-Means with chosen k = 3
    best_k = 3
    kmeans = KMeans(n_clusters=best_k, n_init=20, random_state=RANDOM_STATE)
    df["cluster"] = kmeans.fit_predict(X_scaled)
    cluster_names = assign_readable_names(kmeans, scaler)
    df["group_name"] = df["cluster"].map(cluster_names)

    # 4. Compute Euclidean distance to assigned cluster centre
    assigned_centroids = kmeans.cluster_centers_[df["cluster"]]
    distances = np.linalg.norm(X_scaled - assigned_centroids, axis=1)
    df["distance_to_centre"] = distances

    # 5. Flag top 2% largest distances as "unusual"
    threshold = float(np.percentile(distances, 98))
    df["is_unusual"] = df["distance_to_centre"] > threshold

    # 6. Metrics report
    inertia_k3 = kmeans.inertia_
    sil_k3 = silhouette_score(X_scaled, df["cluster"])
    total_flagged = int(df["is_unusual"].sum())
    planted_caught = int((df["is_unusual"] & df["is_planted_outlier"]).sum())
    total_planted = int(df["is_planted_outlier"].sum())

    print("\n--- Final Model Metrics (k = 3) ---")
    print(f"Inertia:                     {inertia_k3:.2f}")
    print(f"Silhouette Score:            {sil_k3:.4f}")
    print(f"Distance Threshold (98th %): {threshold:.4f}")
    print(f"Unusual Accounts Flagged:    {total_flagged} / {len(df)}")
    print(f"Planted Outliers Caught:     {planted_caught} / {total_planted}")

    print("\n--- Cluster Profiles (Mean Values) ---")
    print(df.groupby("group_name")[FEATURES].mean().round(1))

    # 7. PCA visualization
    plot_pca_clusters(X_scaled, df, kmeans, cluster_names)

    # 8. Save model bundle for the Streamlit app
    bundle = {
        "scaler": scaler,
        "kmeans": kmeans,
        "cluster_names": cluster_names,
        "distance_threshold": threshold,
        "features": FEATURES,
    }
    joblib.dump(bundle, os.path.join(ARTIFACT_DIR, "model_bundle.joblib"))
    df.to_csv(os.path.join(ARTIFACT_DIR, "simulated_accounts_scored.csv"), index=False)
    print(f"\nSaved model, scored dataset, and plots to ./{ARTIFACT_DIR}/")


if __name__ == "__main__":
    main()
