"""
CardioFed - Dataset Preparation & Non-IID Partitioning
======================================================
Downloads the UCI/Kaggle Combined Heart Disease Dataset (918 records, 11 features),
applies preprocessing, and partitions data across K=5 simulated hospital nodes
with Dirichlet-based Non-IID splits.
"""

import os
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
import joblib
import json

SEED = 42
np.random.seed(SEED)

DATA_DIR = os.path.dirname(os.path.abspath(__file__))
RAW_CSV = os.path.join(DATA_DIR, "heart.csv")

# ── Feature schema ──────────────────────────────────────────────────────────
NUMERIC_FEATURES = ["Age", "RestingBP", "Cholesterol", "MaxHR", "Oldpeak"]
CATEGORICAL_FEATURES = ["Sex", "ChestPainType", "FastingBS", "RestingECG",
                        "ExerciseAngina", "ST_Slope"]
TARGET = "HeartDisease"


def load_and_preprocess(csv_path: str = RAW_CSV):
    """Load CSV and apply full preprocessing pipeline."""
    df = pd.read_csv(csv_path)
    print(f"[INFO] Loaded dataset: {df.shape[0]} records, {df.shape[1]} columns")

    # Handle zero-value anomalies in Cholesterol and RestingBP
    for col in ["Cholesterol", "RestingBP"]:
        median_val = df.loc[df[col] > 0, col].median()
        df[col] = df[col].replace(0, median_val)
        print(f"[INFO] Imputed {col} zeros with median={median_val:.1f}")

    # Encode categorical features
    label_encoders = {}
    for col in CATEGORICAL_FEATURES:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col].astype(str))
        label_encoders[col] = le

    # Scale numeric features
    scaler = StandardScaler()
    df[NUMERIC_FEATURES] = scaler.fit_transform(df[NUMERIC_FEATURES])

    # Save preprocessing artifacts
    joblib.dump(scaler, os.path.join(DATA_DIR, "scaler.pkl"))
    joblib.dump(label_encoders, os.path.join(DATA_DIR, "label_encoders.pkl"))
    print("[INFO] Saved scaler.pkl and label_encoders.pkl")

    return df


def dirichlet_partition(labels: np.ndarray, n_clients: int = 5,
                        alpha: float = 0.5) -> list:
    """
    Partition dataset indices into Non-IID splits using Dirichlet distribution.
    Lower alpha → more heterogeneous splits across clients.
    """
    n_classes = len(np.unique(labels))
    client_indices = [[] for _ in range(n_clients)]

    for c in range(n_classes):
        class_idx = np.where(labels == c)[0]
        np.random.shuffle(class_idx)
        proportions = np.random.dirichlet([alpha] * n_clients)
        proportions = (proportions * len(class_idx)).astype(int)
        # Fix rounding
        proportions[-1] = len(class_idx) - proportions[:-1].sum()
        splits = np.split(class_idx, np.cumsum(proportions)[:-1])
        for i in range(n_clients):
            client_indices[i].extend(splits[i].tolist())

    return client_indices


def prepare_all(alpha: float = 0.5, n_clients: int = 5):
    """Full pipeline: preprocess → split → partition → save."""
    df = load_and_preprocess()

    feature_cols = NUMERIC_FEATURES + CATEGORICAL_FEATURES
    X = df[feature_cols].values.astype(np.float32)
    y = df[TARGET].values.astype(np.float32)

    # Global train/test split (80/20)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=SEED, stratify=y
    )
    print(f"[INFO] Train: {len(X_train)}, Test: {len(X_test)}")

    # Save global test set
    np.savez(os.path.join(DATA_DIR, "test_set.npz"), X=X_test, y=y_test)

    # Non-IID partition of training data across K clients
    client_indices = dirichlet_partition(y_train, n_clients=n_clients, alpha=alpha)

    partition_stats = {}
    for i, indices in enumerate(client_indices):
        cx = X_train[indices]
        cy = y_train[indices]
        np.savez(os.path.join(DATA_DIR, f"client_{i}.npz"), X=cx, y=cy)
        pos = int(cy.sum())
        neg = len(cy) - pos
        partition_stats[f"client_{i}"] = {
            "total": len(cy), "positive": pos, "negative": neg,
            "pos_ratio": round(pos / len(cy), 3)
        }
        print(f"[INFO] Client {i}: {len(cy)} samples "
              f"(pos={pos}, neg={neg}, ratio={pos/len(cy):.3f})")

    # Save partition metadata
    meta = {
        "n_clients": n_clients,
        "alpha": alpha,
        "n_features": X.shape[1],
        "feature_names": feature_cols,
        "total_train": len(X_train),
        "total_test": len(X_test),
        "partitions": partition_stats
    }
    with open(os.path.join(DATA_DIR, "partition_meta.json"), "w") as f:
        json.dump(meta, f, indent=2)

    print(f"\n[DONE] Dataset prepared with Dirichlet α={alpha}, K={n_clients} clients")
    return meta


if __name__ == "__main__":
    prepare_all(alpha=0.5, n_clients=5)
