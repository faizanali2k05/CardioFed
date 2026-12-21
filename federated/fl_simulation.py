"""
CardioFed - Federated Learning Simulation
==========================================
Manual FL simulation with K=5 hospital clients, supporting FedAvg and FedProx.
Implements the federated averaging protocol without requiring Ray.
"""

import os
import sys
import json
import copy
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from collections import OrderedDict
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


def load_client_data(client_id: int, val_fraction: float = 0.15):
    """Load a client's data and split into train/val."""
    d = np.load(os.path.join(DATA_DIR, f"client_{client_id}.npz"))
    X, y = d["X"], d["y"]
    n_val = max(1, int(len(X) * val_fraction))
    idx = np.random.permutation(len(X))
    val_idx, train_idx = idx[:n_val], idx[n_val:]
    return (X[train_idx], y[train_idx]), (X[val_idx], y[val_idx])


def local_train(model, train_loader, local_epochs, lr, weight_decay,
                mu, global_params, device):
    """
    Train a local model on one client's data.
    mu > 0 enables FedProx proximal regularization.
    """
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr,
                                  weight_decay=weight_decay)
    model.train()

    for epoch in range(local_epochs):
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            logits = model(xb).squeeze(-1)
            loss = criterion(logits, yb)

            # FedProx: proximal regularization
            if mu > 0 and global_params is not None:
                prox = 0.0
                for lp, gp in zip(model.parameters(), global_params):
                    prox += ((lp - gp.to(device)) ** 2).sum()
                loss += (mu / 2) * prox

            loss.backward()
            optimizer.step()

    return model


def evaluate_model(model, data_loader, device):
    """Evaluate a model and return loss + accuracy."""
    criterion = nn.BCEWithLogitsLoss()
    model.eval()
    total_loss = 0
    correct = 0
    total = 0

    with torch.no_grad():
        for xb, yb in data_loader:
            xb, yb = xb.to(device), yb.to(device)
            logits = model(xb).squeeze(-1)
            total_loss += criterion(logits, yb).item() * len(xb)
            preds = (torch.sigmoid(logits) > 0.5).float()
            correct += (preds == yb).sum().item()
            total += len(yb)

    return total_loss / total, correct / total


def federated_average(global_model, client_models, client_sizes):
    """Weighted averaging of client model parameters (FedAvg)."""
    total_size = sum(client_sizes)
    global_dict = global_model.state_dict()

    for key in global_dict:
        global_dict[key] = torch.zeros_like(global_dict[key], dtype=torch.float32)
        for i, cm in enumerate(client_models):
            weight = client_sizes[i] / total_size
            global_dict[key] += cm.state_dict()[key].float() * weight

    global_model.load_state_dict(global_dict)
    return global_model


def run_federated(strategy_name: str = "fedavg", n_rounds: int = 30,
                  n_clients: int = 5, local_epochs: int = 3,
                  lr: float = 1e-3, weight_decay: float = 1e-4,
                  mu: float = 0.0, batch_size: int = 32):
    """
    Run a full federated simulation.

    Args:
        strategy_name: "fedavg" or "fedprox"
        n_rounds: Communication rounds
        n_clients: Number of simulated hospital clients
        local_epochs: Local training epochs per round
        lr: Learning rate
        weight_decay: AdamW weight decay
        mu: FedProx proximal regularization (0 = FedAvg)
        batch_size: Training batch size
    """
    if strategy_name == "fedprox" and mu == 0:
        mu = 0.01

    print(f"\n{'='*60}")
    print(f"Running {strategy_name.upper()} | rounds={n_rounds} | "
          f"clients={n_clients} | local_epochs={local_epochs} | lr={lr} | mu={mu}")
    print(f"{'='*60}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Load metadata
    with open(os.path.join(DATA_DIR, "partition_meta.json")) as f:
        meta = json.load(f)
    n_features = meta["n_features"]

    # Load client data
    client_data = []
    client_sizes = []
    for i in range(n_clients):
        train_data, val_data = load_client_data(i)
        train_loader = DataLoader(
            TensorDataset(torch.tensor(train_data[0]), torch.tensor(train_data[1])),
            batch_size=batch_size, shuffle=True
        )
        val_loader = DataLoader(
            TensorDataset(torch.tensor(val_data[0]), torch.tensor(val_data[1])),
            batch_size=batch_size
        )
        client_data.append((train_loader, val_loader))
        client_sizes.append(len(train_data[0]))

    # Initialize global model
    global_model = get_model(n_features=n_features).to(device)

    # Training loop
    round_metrics = []
    for rnd in range(1, n_rounds + 1):
        # Store global parameters for FedProx
        global_params = [p.clone().detach() for p in global_model.parameters()]

        client_models = []
        client_losses = []
        client_accs = []

        for i in range(n_clients):
            # Clone global model for local training
            local_model = copy.deepcopy(global_model)
            train_loader, val_loader = client_data[i]

            # Local training
            local_model = local_train(
                local_model, train_loader, local_epochs, lr,
                weight_decay, mu, global_params, device
            )
            client_models.append(local_model)

            # Local evaluation
            val_loss, val_acc = evaluate_model(local_model, val_loader, device)
            client_losses.append(val_loss)
            client_accs.append(val_acc)

        # Federated averaging
        global_model = federated_average(global_model, client_models, client_sizes)

        avg_loss = np.mean(client_losses)
        avg_acc = np.mean(client_accs)
        round_metrics.append({
            "round": rnd,
            "loss": round(avg_loss, 4),
            "avg_accuracy": round(avg_acc, 4),
        })

        if rnd % 5 == 0 or rnd == 1:
            print(f"  Round {rnd:3d}/{n_rounds} | "
                  f"Avg Loss: {avg_loss:.4f} | Avg Acc: {avg_acc:.4f}")

    # Save global model
    os.makedirs(CKPT_DIR, exist_ok=True)
    ckpt_path = os.path.join(CKPT_DIR, f"{strategy_name}_global.pt")
    torch.save(global_model.state_dict(), ckpt_path)
    print(f"\n[INFO] Saved global model to {ckpt_path}")

    # Test evaluation
    test = np.load(os.path.join(DATA_DIR, "test_set.npz"))
    X_test = torch.tensor(test["X"]).to(device)
    y_test = test["y"]

    global_model.eval()
    with torch.no_grad():
        logits = global_model(X_test).squeeze(-1)
        probs = torch.sigmoid(logits).cpu().numpy()

    preds = (probs > 0.5).astype(int)
    metrics = {
        "accuracy": round(accuracy_score(y_test, preds), 4),
        "precision": round(precision_score(y_test, preds), 4),
        "recall": round(recall_score(y_test, preds), 4),
        "f1_score": round(f1_score(y_test, preds), 4),
        "roc_auc": round(roc_auc_score(y_test, probs), 4),
        "confusion_matrix": confusion_matrix(y_test, preds).tolist(),
    }

    print(f"\n{strategy_name.upper()} TEST RESULTS:")
    for k, v in metrics.items():
        if k != "confusion_matrix":
            print(f"  {k}: {v}")
    print(f"  Confusion Matrix:\n{np.array(metrics['confusion_matrix'])}")

    # Save results
    os.makedirs(os.path.join(RESULTS_DIR, "plots"), exist_ok=True)
    os.makedirs(os.path.join(RESULTS_DIR, "tables"), exist_ok=True)

    result_data = {
        "strategy": strategy_name,
        "config": {"n_rounds": n_rounds, "n_clients": n_clients,
                   "local_epochs": local_epochs, "lr": lr, "mu": mu,
                   "batch_size": batch_size, "weight_decay": weight_decay},
        "test_metrics": metrics,
        "round_metrics": round_metrics,
    }
    with open(os.path.join(RESULTS_DIR, "tables",
                           f"{strategy_name}_results.json"), "w") as f:
        json.dump(result_data, f, indent=2)

    # ── Plot round-wise metrics ──
    rounds = [m["round"] for m in round_metrics]
    losses = [m["loss"] for m in round_metrics]
    accs = [m["avg_accuracy"] for m in round_metrics]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    ax1.plot(rounds, losses, marker="o", markersize=3)
    ax1.set_xlabel("Communication Round")
    ax1.set_ylabel("Avg Client Loss")
    ax1.set_title(f"{strategy_name.upper()}: Loss per Round")
    ax1.grid(True, alpha=0.3)

    ax2.plot(rounds, accs, marker="o", markersize=3, color="green")
    ax2.set_xlabel("Communication Round")
    ax2.set_ylabel("Avg Client Accuracy")
    ax2.set_title(f"{strategy_name.upper()}: Accuracy per Round")
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "plots",
                             f"{strategy_name}_round_curves.png"), dpi=150)
    plt.close()

    # Confusion matrix
    cm = np.array(metrics["confusion_matrix"])
    fig, ax = plt.subplots(figsize=(5, 4))
    cmap = "Oranges" if strategy_name == "fedprox" else "Greens"
    im = ax.imshow(cm, cmap=cmap)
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
    ax.set_title(f"{strategy_name.upper()}: Confusion Matrix")
    plt.colorbar(im)
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "plots",
                             f"{strategy_name}_confusion_matrix.png"), dpi=150)
    plt.close()

    print(f"\n[DONE] {strategy_name.upper()} complete. Results saved.")
    return metrics, round_metrics


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--strategy", default="fedavg", choices=["fedavg", "fedprox"])
    parser.add_argument("--rounds", type=int, default=30)
    parser.add_argument("--local-epochs", type=int, default=3)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--mu", type=float, default=0.01)
    args = parser.parse_args()

    run_federated(
        strategy_name=args.strategy,
        n_rounds=args.rounds,
        local_epochs=args.local_epochs,
        lr=args.lr,
        mu=args.mu,
    )
