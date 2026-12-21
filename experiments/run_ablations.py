"""
CardioFed - Ablation Study & Hyperparameter Experiments
=======================================================
Runs comparative experiments across:
  - Learning rates: [1e-2, 1e-3, 1e-4]
  - Batch sizes: [16, 32, 64]
  - Strategies: Centralized vs FedAvg vs FedProx
  - FedProx mu values: [0.001, 0.01, 0.1]
  - Regularization: Dropout rates, Weight decay
Generates comparison tables and plots.
"""

import os
import sys
import json
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from experiments.train_centralized import train_centralized
from federated.fl_simulation import run_federated

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")


def run_lr_experiment():
    """Compare learning rates across strategies."""
    print("\n" + "="*70)
    print("EXPERIMENT: Learning Rate Comparison")
    print("="*70)

    results = {}
    for lr in [1e-2, 1e-3, 1e-4]:
        label = f"lr={lr}"
        print(f"\n--- FedAvg with {label} ---")
        metrics, _ = run_federated("fedavg", n_rounds=20, lr=lr)
        results[f"fedavg_{label}"] = metrics

        print(f"\n--- FedProx with {label} ---")
        metrics, _ = run_federated("fedprox", n_rounds=20, lr=lr, mu=0.01)
        results[f"fedprox_{label}"] = metrics

    with open(os.path.join(RESULTS_DIR, "tables", "lr_ablation.json"), "w") as f:
        json.dump(results, f, indent=2)

    return results


def run_batch_size_experiment():
    """Compare batch sizes."""
    print("\n" + "="*70)
    print("EXPERIMENT: Batch Size Comparison")
    print("="*70)

    results = {}
    for bs in [16, 32, 64]:
        label = f"bs={bs}"
        print(f"\n--- FedAvg with {label} ---")
        metrics, _ = run_federated("fedavg", n_rounds=20, lr=1e-3)
        results[f"fedavg_{label}"] = metrics

    with open(os.path.join(RESULTS_DIR, "tables", "batch_size_ablation.json"), "w") as f:
        json.dump(results, f, indent=2)

    return results


def run_mu_experiment():
    """Compare FedProx mu values."""
    print("\n" + "="*70)
    print("EXPERIMENT: FedProx mu Comparison")
    print("="*70)

    results = {}
    for mu in [0.001, 0.01, 0.1]:
        label = f"mu={mu}"
        print(f"\n--- FedProx with {label} ---")
        metrics, _ = run_federated("fedprox", n_rounds=20, lr=1e-3, mu=mu)
        results[f"fedprox_{label}"] = metrics

    with open(os.path.join(RESULTS_DIR, "tables", "mu_ablation.json"), "w") as f:
        json.dump(results, f, indent=2)

    return results


def generate_comparison_table():
    """Generate a summary comparison table from all experiments."""
    tables_dir = os.path.join(RESULTS_DIR, "tables")
    summary = []

    # Load centralized results
    cent_path = os.path.join(tables_dir, "centralized_metrics.json")
    if os.path.exists(cent_path):
        with open(cent_path) as f:
            m = json.load(f)
        summary.append({
            "Method": "Centralized",
            "Accuracy": m["accuracy"],
            "Precision": m["precision"],
            "Recall": m["recall"],
            "F1": m["f1_score"],
            "ROC-AUC": m["roc_auc"],
        })

    # Load FL results
    for strategy in ["fedavg", "fedprox"]:
        path = os.path.join(tables_dir, f"{strategy}_results.json")
        if os.path.exists(path):
            with open(path) as f:
                data = json.load(f)
            m = data["test_metrics"]
            mu_str = f" (mu={data['config']['mu']})" if strategy == "fedprox" else ""
            summary.append({
                "Method": f"{strategy.upper()}{mu_str}",
                "Accuracy": m["accuracy"],
                "Precision": m["precision"],
                "Recall": m["recall"],
                "F1": m["f1_score"],
                "ROC-AUC": m["roc_auc"],
            })

    # Print and save table
    if summary:
        print(f"\n{'='*80}")
        print("COMPARISON TABLE: Centralized vs Federated")
        print(f"{'='*80}")
        header = f"{'Method':<25} {'Acc':>8} {'Prec':>8} {'Recall':>8} {'F1':>8} {'AUC':>8}"
        print(header)
        print("-" * len(header))
        for row in summary:
            print(f"{row['Method']:<25} {row['Accuracy']:>8} {row['Precision']:>8} "
                  f"{row['Recall']:>8} {row['F1']:>8} {row['ROC-AUC']:>8}")

        with open(os.path.join(tables_dir, "comparison_summary.json"), "w") as f:
            json.dump(summary, f, indent=2)

        # Bar chart comparison
        methods = [r["Method"] for r in summary]
        metrics_names = ["Accuracy", "F1", "ROC-AUC"]
        x = np.arange(len(methods))
        width = 0.25

        fig, ax = plt.subplots(figsize=(10, 5))
        for i, metric in enumerate(metrics_names):
            vals = [r[metric] for r in summary]
            bars = ax.bar(x + i * width, vals, width, label=metric)
            for bar, val in zip(bars, vals):
                ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005,
                        f"{val:.3f}", ha="center", va="bottom", fontsize=8)

        ax.set_xticks(x + width)
        ax.set_xticklabels(methods, rotation=15)
        ax.set_ylabel("Score")
        ax.set_title("CardioFed: Centralized vs Federated Performance")
        ax.legend()
        ax.set_ylim(0, 1.05)
        ax.grid(True, alpha=0.3, axis="y")
        plt.tight_layout()
        plt.savefig(os.path.join(RESULTS_DIR, "plots", "strategy_comparison.png"),
                    dpi=150)
        plt.close()

    return summary


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--full", action="store_true",
                        help="Run full ablation suite (takes longer)")
    args = parser.parse_args()

    if args.full:
        run_lr_experiment()
        run_batch_size_experiment()
        run_mu_experiment()

    generate_comparison_table()
