# Product Segmentation using K-Means Clustering

Extends the existing "Quick Commerce Price & Stock Tracking" project.

## What it does
Takes product-level pricing signals (price, discount %, stock level, delivery
charge, proxy for daily order volume) and groups products into behaviorally
distinct segments using K-Means clustering — e.g. "deep-discount high-demand",
"premium low-availability", and "stable everyday" items.

## How to run
```bash
pip install pandas numpy scikit-learn matplotlib
python kmeans_segmentation.py
```

Replace `generate_sample_data()` with `pd.read_csv("your_file.csv")` once you
plug in your real scraped Blinkit/BigBasket dataset — the rest of the pipeline
works unchanged as long as similar numeric columns exist.

## Method
1. Scale features with `StandardScaler` (K-Means is distance-based)
2. Choose the number of clusters `k` using the **Elbow Method** (inertia) and
   **Silhouette Score** — don't just guess k
3. Fit K-Means, then profile each segment by its average feature values
4. Visualize clusters in 2D using PCA for a stakeholder-friendly chart

## Outputs
- `k_selection.png` – elbow + silhouette plots used to justify choice of k
- `segments_pca.png` – 2D visualization of the resulting segments
- `segment_profile.csv` – mean feature values per segment (the "segment definitions")
- `segmented_products.csv` – full dataset with assigned segment labels

## Talking points for interviews
- Why silhouette score, not just inertia, to pick k (avoids always picking the largest k)
- Why features were scaled before clustering
- How you would validate segments make business sense (profile table)
