"""
CardioFed - Full Pipeline Runner
=================================
Executes the complete deep learning lifecycle:
  1. Dataset preparation & Non-IID partitioning
  2. Centralized baseline training
  3. Federated training (FedAvg + FedProx)
  4. Comparison table & ablation results
"""

import os
import sys

sys.path.insert(0, os.path.dirname(__file__))

from data.prepare_dataset import prepare_all
from experiments.train_centralized import train_centralized
from federated.fl_simulation import run_federated
from experiments.run_ablations import generate_comparison_table


def main():
    print("=" * 70)
    print("CARDIOFED - Full Training Pipeline")
    print("=" * 70)

    # Step 1: Prepare dataset
    print("\n[STEP 1] Preparing dataset with Non-IID partitioning...")
    prepare_all(alpha=0.5, n_clients=5)

    # Step 2: Centralized baseline
    print("\n[STEP 2] Training centralized baseline...")
    cent_metrics, _ = train_centralized(lr=1e-3, batch_size=32, epochs=80)

    # Step 3: FedAvg
    print("\n[STEP 3] Running FedAvg simulation...")
    fedavg_metrics, _ = run_federated(
        strategy_name="fedavg", n_rounds=30,
        n_clients=5, local_epochs=3, lr=1e-3
    )

    # Step 4: FedProx
    print("\n[STEP 4] Running FedProx simulation...")
    fedprox_metrics, _ = run_federated(
        strategy_name="fedprox", n_rounds=30,
        n_clients=5, local_epochs=3, lr=1e-3, mu=0.01
    )

    # Step 5: Generate comparison
    print("\n[STEP 5] Generating comparison table...")
    generate_comparison_table()

    print("\n" + "=" * 70)
    print("PIPELINE COMPLETE")
    print("=" * 70)
    print(f"\nResults saved to: results/")
    print(f"Checkpoints saved to: checkpoints/")
    print(f"\nTo launch the API:  uvicorn deployment.api:app --reload")
    print(f"To launch Streamlit: streamlit run deployment/streamlit_app.py")


if __name__ == "__main__":
    main()
