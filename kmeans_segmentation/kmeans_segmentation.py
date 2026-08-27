"""
Product / Demand Segmentation using K-Means Clustering
--------------------------------------------------------
Extends the "Real-Time Price & Stock Tracking - Quick Commerce" project.

Goal: Take the multi-source pricing dataset (price, stock, offer %, delivery
charge, platform) collected from the automated Blinkit/BigBasket scraper and
segment products into meaningful groups - e.g. "deep-discount high-demand",
"premium low-availability", "stable everyday" - using unsupervised K-Means
clustering. This mirrors audience/segmentation techniques used in marketing
and acquisition analytics.

HOW TO USE WITH YOUR REAL DATA:
  Replace the `generate_sample_data()` call below with:
      df = pd.read_csv("your_scraped_pricing_data.csv")
  as long as it has numeric columns similar to the ones used here
  (price, discount_pct, stock_qty, delivery_charge, daily_orders_proxy).

This script:
  1. Loads/generates the dataset
  2. Scales features (K-Means is distance-based, so scaling matters)
  3. Uses the Elbow Method + Silhouette Score to choose the number of clusters (k)
  4. Fits K-Means and profiles each resulting segment
  5. Saves a 2D visualization (via PCA) and a segment-profile summary table

All outputs are saved into the same folder as this script.
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.decomposition import PCA

RANDOM_STATE = 42

# Save all outputs next to this script, regardless of where it's run from
OUTPUT_DIR = os.path.dirname(os.path.abspath(__file__))


def generate_sample_data(n=600):
    """
    Simulates the kind of dataset your Blinkit/BigBasket scraper produces.
    Swap this out for pd.read_csv(...) once you have real scraped data saved.
    """
    rng = np.random.default_rng(RANDOM_STATE)

    # Segment A: everyday low-cost staples, high stock, low discount
    a = pd.DataFrame({
        "price": rng.normal(80, 15, n // 3).clip(20),
        "discount_pct": rng.normal(5, 3, n // 3).clip(0),
        "stock_qty": rng.normal(200, 40, n // 3).clip(0),
        "delivery_charge": rng.normal(10, 5, n // 3).clip(0),
        "daily_orders_proxy": rng.normal(150, 30, n // 3).clip(0),
    })

    # Segment B: deep-discount, high-demand, fast-moving items
    b = pd.DataFrame({
        "price": rng.normal(250, 40, n // 3).clip(20),
        "discount_pct": rng.normal(35, 8, n // 3).clip(0),
        "stock_qty": rng.normal(60, 20, n // 3).clip(0),
        "delivery_charge": rng.normal(0, 2, n // 3).clip(0),
        "daily_orders_proxy": rng.normal(400, 60, n // 3).clip(0),
    })

    # Segment C: premium / low-availability items
    c = pd.DataFrame({
        "price": rng.normal(600, 90, n - 2 * (n // 3)).clip(20),
        "discount_pct": rng.normal(3, 2, n - 2 * (n // 3)).clip(0),
        "stock_qty": rng.normal(15, 8, n - 2 * (n // 3)).clip(0),
        "delivery_charge": rng.normal(40, 10, n - 2 * (n // 3)).clip(0),
        "daily_orders_proxy": rng.normal(20, 8, n - 2 * (n // 3)).clip(0),
    })

    df = pd.concat([a, b, c], ignore_index=True)
    return df.sample(frac=1, random_state=RANDOM_STATE).reset_index(drop=True)


def choose_k(X_scaled, k_range=range(2, 8)):
    """Elbow method (inertia) + silhouette score to justify choice of k."""
    inertias, sil_scores = [], []
    for k in k_range:
        km = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=10)
        labels = km.fit_predict(X_scaled)
        inertias.append(km.inertia_)
        sil_scores.append(silhouette_score(X_scaled, labels))

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot(list(k_range), inertias, marker="o")
    axes[0].set_title("Elbow Method")
    axes[0].set_xlabel("k")
    axes[0].set_ylabel("Inertia")

    axes[1].plot(list(k_range), sil_scores, marker="o", color="darkorange")
    axes[1].set_title("Silhouette Score by k")
    axes[1].set_xlabel("k")
    axes[1].set_ylabel("Silhouette Score")

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "k_selection.png"), dpi=140)
    plt.close()

    best_k = list(k_range)[int(np.argmax(sil_scores))]
    return best_k, dict(zip(k_range, sil_scores))


def main():
    df = generate_sample_data()
    features = ["price", "discount_pct", "stock_qty", "delivery_charge", "daily_orders_proxy"]
    X = df[features]

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    best_k, sil_scores = choose_k(X_scaled)
    print(f"Silhouette scores by k: {sil_scores}")
    print(f"Selected k = {best_k} (highest silhouette score)")

    kmeans = KMeans(n_clusters=best_k, random_state=RANDOM_STATE, n_init=10)
    df["segment"] = kmeans.fit_predict(X_scaled)

    # Profile each segment (mean feature values) - this is what you'd present
    # to a marketing/business stakeholder as the "segment definitions"
    profile = df.groupby("segment")[features].mean().round(1)
    profile["num_products"] = df["segment"].value_counts().sort_index()
    print("\nSegment profile:\n", profile)
    profile.to_csv(os.path.join(OUTPUT_DIR, "segment_profile.csv"))

    # 2D visualization via PCA for a stakeholder-friendly plot
    pca = PCA(n_components=2, random_state=RANDOM_STATE)
    coords = pca.fit_transform(X_scaled)
    plt.figure(figsize=(6, 5))
    scatter = plt.scatter(coords[:, 0], coords[:, 1], c=df["segment"], cmap="tab10", alpha=0.7)
    plt.title(f"Product Segments (K-Means, k={best_k}) - PCA projection")
    plt.xlabel("PCA 1")
    plt.ylabel("PCA 2")
    plt.legend(*scatter.legend_elements(), title="Segment")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "segments_pca.png"), dpi=140)
    plt.close()

    df.to_csv(os.path.join(OUTPUT_DIR, "segmented_products.csv"), index=False)
    print("\nSaved: k_selection.png, segments_pca.png, segment_profile.csv, segmented_products.csv")


if __name__ == "__main__":
    main()