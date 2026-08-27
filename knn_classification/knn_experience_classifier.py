"""
Experience-Level Classification using K-Nearest Neighbors (KNN)
------------------------------------------------------------------
Extends the "AI Job Salary Predictor" project. Instead of predicting a
continuous salary, this uses KNN to CLASSIFY a job posting's experience
level (Entry / Mid / Senior) from its features - salary, remote ratio,
company size, and required-skills count.

Shows: feature scaling (critical for distance-based KNN), choosing k via
cross-validation, and evaluating with accuracy / confusion matrix / classification
report - the kind of "build & evaluate a classifier" workflow referenced in
analyst roles that mention KNN alongside XGBoost.

HOW TO USE WITH YOUR REAL DATA:
  Replace generate_sample_data() with your actual salary-predictor dataset,
  as long as it has a categorical target column like `experience_level`
  and numeric predictor columns.

All outputs are saved into the same folder as this script.
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

RANDOM_STATE = 42

# Save all outputs next to this script, regardless of where it's run from
OUTPUT_DIR = os.path.dirname(os.path.abspath(__file__))


def generate_sample_data(n=1200):
    """Simulates a simplified version of the AI job postings dataset."""
    rng = np.random.default_rng(RANDOM_STATE)
    levels = rng.choice(["Entry", "Mid", "Senior"], size=n, p=[0.4, 0.4, 0.2])

    base_salary = {"Entry": 45000, "Mid": 85000, "Senior": 140000}
    salary = np.array([base_salary[l] for l in levels]) + rng.normal(0, 12000, n)

    base_skills = {"Entry": 4, "Mid": 7, "Senior": 10}
    skills_count = np.array([base_skills[l] for l in levels]) + rng.normal(0, 1.5, n)

    company_size = rng.choice(["S", "M", "L"], size=n, p=[0.3, 0.4, 0.3])
    company_size_num = pd.Series(company_size).map({"S": 1, "M": 2, "L": 3}).values

    remote_ratio = rng.choice([0, 50, 100], size=n)

    df = pd.DataFrame({
        "salary": salary.clip(20000),
        "skills_count": skills_count.clip(1),
        "company_size_num": company_size_num,
        "remote_ratio": remote_ratio,
        "experience_level": levels,
    })
    return df


def main():
    df = generate_sample_data()

    X = df[["salary", "skills_count", "company_size_num", "remote_ratio"]]
    y = LabelEncoder().fit_transform(df["experience_level"])
    class_names = sorted(df["experience_level"].unique(), key=lambda l: {"Entry": 0, "Mid": 1, "Senior": 2}[l])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Choose k via 5-fold cross-validation on the training set
    k_values = range(1, 21)
    cv_scores = []
    for k in k_values:
        knn = KNeighborsClassifier(n_neighbors=k)
        scores = cross_val_score(knn, X_train_scaled, y_train, cv=5, scoring="accuracy")
        cv_scores.append(scores.mean())

    best_k = list(k_values)[int(np.argmax(cv_scores))]
    print(f"Best k from 5-fold CV: {best_k} (CV accuracy = {max(cv_scores):.3f})")

    plt.figure(figsize=(6, 4))
    plt.plot(list(k_values), cv_scores, marker="o")
    plt.axvline(best_k, color="red", linestyle="--", label=f"best k = {best_k}")
    plt.title("KNN: Cross-Validated Accuracy vs. k")
    plt.xlabel("k (number of neighbors)")
    plt.ylabel("CV Accuracy")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "k_selection.png"), dpi=140)
    plt.close()

    # Final model
    knn = KNeighborsClassifier(n_neighbors=best_k)
    knn.fit(X_train_scaled, y_train)
    y_pred = knn.predict(X_test_scaled)

    acc = accuracy_score(y_test, y_pred)
    print(f"\nTest Accuracy: {acc:.3f}")
    print("\nClassification Report:\n", classification_report(y_test, y_pred, target_names=class_names))

    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=class_names, yticklabels=class_names)
    plt.title(f"Confusion Matrix (k={best_k}, accuracy={acc:.2f})")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "confusion_matrix.png"), dpi=140)
    plt.close()

    print("\nSaved: k_selection.png, confusion_matrix.png")


if __name__ == "__main__":
    main()