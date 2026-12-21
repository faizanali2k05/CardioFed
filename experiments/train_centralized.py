"""
CardioFed - Centralized Training Baseline
==========================================
Trains the Tabular Attention-ResNet on the full (non-federated) training set
as a performance upper-bound comparison for federated experiments.
"""

import os
import sys
import json
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score, confusion_matrix)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from models.attention_resnet import get_model

SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")
RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")
CKPT_DIR = os.path.join(os.path.dirname(__file__), "..", "checkpoints")


def load_centralized_data(data_dir: str):
    """Load all client partitions merged + test set."""
    X_parts, y_parts = [], []
    for i in range(5):
        d = np.load(os.path.join(data_dir, f"client_{i}.npz"))
        X_parts.append(d["X"])
        y_parts.append(d["y"])
    X_train = np.concatenate(X_parts)
    y_train = np.concatenate(y_parts)

    test = np.load(os.path.join(data_dir, "test_set.npz"))
    return X_train, y_train, test["X"], test["y"]


def train_centralized(lr: float = 1e-3, batch_size: int = 32, epochs: int = 100,
                      weight_decay: float = 1e-4):
    """Train centralized model and save results."""
    os.makedirs(os.path.join(RESULTS_DIR, "plots"), exist_ok=True)
    os.makedirs(os.path.join(RESULTS_DIR, "tables"), exist_ok=True)
    os.makedirs(CKPT_DIR, exist_ok=True)

    X_train, y_train, X_test, y_test = load_centralized_data(DATA_DIR)

    # Split training into train/val (85/15)
    n_val = int(len(X_train) * 0.15)
    indices = np.random.permutation(len(X_train))
    val_idx, train_idx = indices[:n_val], indices[n_val:]

    X_val, y_val = X_train[val_idx], y_train[val_idx]
    X_tr, y_tr = X_train[train_idx], y_train[train_idx]

    train_ds = TensorDataset(torch.tensor(X_tr), torch.tensor(y_tr))
    val_ds = TensorDataset(torch.tensor(X_val), torch.tensor(y_val))
    test_ds = TensorDataset(torch.tensor(X_test), torch.tensor(y_test))

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size)
    test_loader = DataLoader(test_ds, batch_size=batch_size)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = get_model(n_features=X_train.shape[1]).to(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr,
                                  weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    history = {"train_loss": [], "val_loss": [], "val_acc": []}
    best_val_loss = float("inf")

    for epoch in range(1, epochs + 1):
        # ── Train ──
        model.train()
        running_loss = 0.0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            logits = model(xb).squeeze(-1)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * len(xb)
        train_loss = running_loss / len(X_tr)

        # ── Validate ──
        model.eval()
        val_loss_sum = 0.0
        val_preds, val_labels = [], []
        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(device), yb.to(device)
                logits = model(xb).squeeze(-1)
                val_loss_sum += criterion(logits, yb).item() * len(xb)
                val_preds.extend(torch.sigmoid(logits).cpu().numpy())
                val_labels.extend(yb.cpu().numpy())
        val_loss = val_loss_sum / len(X_val)
        val_acc = accuracy_score(val_labels, [1 if p > 0.5 else 0 for p in val_preds])

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)
        scheduler.step()

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(),
                       os.path.join(CKPT_DIR, "centralized_best.pt"))

        if epoch % 10 == 0 or epoch == 1:
            print(f"Epoch {epoch:3d}/{epochs} | "
                  f"Train Loss: {train_loss:.4f} | "
                  f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.4f}")

    # ── Test evaluation ──
    model.load_state_dict(torch.load(os.path.join(CKPT_DIR, "centralized_best.pt"),
                                     weights_only=True))
    model.eval()
    test_probs, test_labels = [], []
    with torch.no_grad():
        for xb, yb in test_loader:
            xb = xb.to(device)
            logits = model(xb).squeeze(-1)
            test_probs.extend(torch.sigmoid(logits).cpu().numpy())
            test_labels.extend(yb.numpy())

    test_preds = [1 if p > 0.5 else 0 for p in test_probs]
    metrics = {
        "accuracy": round(accuracy_score(test_labels, test_preds), 4),
        "precision": round(precision_score(test_labels, test_preds), 4),
        "recall": round(recall_score(test_labels, test_preds), 4),
        "f1_score": round(f1_score(test_labels, test_preds), 4),
        "roc_auc": round(roc_auc_score(test_labels, test_probs), 4),
        "confusion_matrix": confusion_matrix(test_labels, test_preds).tolist(),
    }

    print(f"\n{'='*50}")
    print(f"CENTRALIZED TEST RESULTS")
    print(f"{'='*50}")
    for k, v in metrics.items():
        if k != "confusion_matrix":
            print(f"  {k}: {v}")
    print(f"  Confusion Matrix:\n{np.array(metrics['confusion_matrix'])}")

    # ── Save artifacts ──
    with open(os.path.join(RESULTS_DIR, "tables", "centralized_metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)

    # Loss curves
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    ax1.plot(history["train_loss"], label="Train Loss")
    ax1.plot(history["val_loss"], label="Val Loss")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("BCE Loss")
    ax1.set_title("Centralized: Training & Validation Loss")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    ax2.plot(history["val_acc"], label="Val Accuracy", color="green")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy")
    ax2.set_title("Centralized: Validation Accuracy")
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "plots", "centralized_loss_curves.png"),
                dpi=150)
    plt.close()

    # Confusion matrix heatmap
    fig, ax = plt.subplots(figsize=(5, 4))
    cm = np.array(metrics["confusion_matrix"])
    im = ax.imshow(cm, cmap="Blues")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    fontsize=16, fontweight="bold")
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["No Disease", "Disease"])
    ax.set_yticklabels(["No Disease", "Disease"])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title("Centralized: Confusion Matrix")
    plt.colorbar(im)
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "plots", "centralized_confusion_matrix.png"),
                dpi=150)
    plt.close()

    with open(os.path.join(RESULTS_DIR, "tables", "centralized_history.json"), "w") as f:
        json.dump(history, f)

    print(f"\n[DONE] Centralized training complete. Results saved to {RESULTS_DIR}")
    return metrics, history


if __name__ == "__main__":
    train_centralized()
