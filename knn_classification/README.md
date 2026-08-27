# Experience-Level Classification using K-Nearest Neighbors (KNN)

Extends the existing "AI Job Salary Predictor" project — reuses the same kind
of job-postings data, but classifies experience level (Entry/Mid/Senior)
instead of predicting salary.

## How to run
```bash
pip install pandas numpy scikit-learn matplotlib seaborn
python knn_experience_classifier.py
```

Swap `generate_sample_data()` for your real salary-predictor dataset — keep a
categorical target column (e.g. `experience_level`) and a few numeric
predictor columns.

## Method
1. Scale features with `StandardScaler` (KNN is distance-based, unscaled
   features with different ranges will distort neighbor distances)
2. Select `k` (number of neighbors) using **5-fold cross-validation accuracy**
   rather than an arbitrary default
3. Evaluate the final model on a held-out test set: accuracy, per-class
   precision/recall/F1, and a confusion matrix

## Outputs
- `k_selection.png` – cross-validated accuracy across candidate k values
- `confusion_matrix.png` – where the model gets confused between classes

## Talking points for interviews
- Why scaling matters specifically for KNN (distance-based algorithm)
- Why you tuned k with cross-validation instead of picking k=5 by default
- Trade-off of KNN vs. tree-based models (XGBoost/Random Forest) you've also used —
  KNN is simple and interpretable but slower at prediction time on large datasets
