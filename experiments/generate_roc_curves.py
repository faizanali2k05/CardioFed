"""Generate ROC curve comparison plot for all strategies."""

import os
import sys
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, auc

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from models.attention_resnet import get_model

BASE_DIR = os.path.join(os.path.dirname(__file__), "..")
DATA_DIR = os.path.join(BASE_DIR, "data")
CKPT_DIR = os.path.join(BASE_DIR, "checkpoints")
RESULTS_DIR = os.path.join(BASE_DIR, "results", "plots")


def generate_roc_curves():
    test = np.load(os.path.join(DATA_DIR, "test_set.npz"))
    X_test = torch.tensor(test["X"])
    y_test = test["y"]

    device = torch.device("cpu")
    n_features = X_test.shape[1]

    fig, ax = plt.subplots(figsize=(8, 6))
    strategies = [
        ("centralized_best.pt", "Centralized", "blue"),
        ("fedavg_global.pt", "FedAvg", "green"),
        ("fedprox_global.pt", "FedProx (μ=0.01)", "orange"),
    ]

    for ckpt_name, label, color in strategies:
        ckpt_path = os.path.join(CKPT_DIR, ckpt_name)
        if not os.path.exists(ckpt_path):
            continue

        model = get_model(n_features=n_features).to(device)
        model.load_state_dict(torch.load(ckpt_path, map_location=device,
                                         weights_only=True))
        model.eval()

        with torch.no_grad():
            logits = model(X_test).squeeze(-1)
            probs = torch.sigmoid(logits).numpy()

        fpr, tpr, _ = roc_curve(y_test, probs)
        roc_auc = auc(fpr, tpr)
        ax.plot(fpr, tpr, color=color, lw=2,
                label=f"{label} (AUC = {roc_auc:.4f})")

    ax.plot([0, 1], [0, 1], "k--", lw=1, alpha=0.5, label="Random")
    ax.set_xlabel("False Positive Rate", fontsize=12)
    ax.set_ylabel("True Positive Rate", fontsize=12)
    ax.set_title("CardioFed: ROC Curve Comparison", fontsize=14)
    ax.legend(loc="lower right", fontsize=10)
    ax.grid(True, alpha=0.3)
    ax.set_xlim([0, 1])
    ax.set_ylim([0, 1.02])
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "roc_curve_comparison.png"), dpi=150)
    plt.close()
    print("[DONE] ROC curve comparison saved.")


if __name__ == "__main__":
    generate_roc_curves()
