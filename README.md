# CardioFed: Privacy-Preserving Federated Heart Disease Prediction

A federated deep learning system for cardiovascular disease (CVD) risk assessment using a custom **Tabular Attention-ResNet** architecture trained across simulated hospital nodes via **Federated Learning** (FedAvg & FedProx), with **SHAP-style explainability** and a deployed **Streamlit + FastAPI** healthcare assistant.

## Project Structure

```
CardioFed/
├── data/
│   ├── heart.csv                    # Combined UCI Heart Disease Dataset (917 records)
│   ├── prepare_dataset.py           # Preprocessing & Dirichlet Non-IID partitioning
│   ├── client_0..4.npz              # Per-hospital client data partitions
│   ├── test_set.npz                 # Held-out test set
│   ├── scaler.pkl                   # StandardScaler for numeric features
│   ├── label_encoders.pkl           # LabelEncoders for categorical features
│   └── partition_meta.json          # Partition metadata and statistics
├── models/
│   ├── __init__.py
│   └── attention_resnet.py          # Tabular Attention-ResNet architecture
├── federated/
│   ├── __init__.py
│   ├── flower_client.py             # Flower-compatible FL client
│   └── fl_simulation.py             # Manual FL simulation (FedAvg + FedProx)
├── experiments/
│   ├── train_centralized.py         # Centralized baseline training
│   ├── run_ablations.py             # Hyperparameter ablation experiments
│   └── generate_roc_curves.py       # ROC curve comparison plots
├── deployment/
│   ├── api.py                       # FastAPI REST inference endpoint
│   └── streamlit_app.py             # Streamlit healthcare assistant UI
├── checkpoints/
│   ├── centralized_best.pt          # Best centralized model weights
│   ├── fedavg_global.pt             # FedAvg global model weights
│   └── fedprox_global.pt            # FedProx global model weights
├── results/
│   ├── plots/                       # Training curves, confusion matrices, ROC curves
│   └── tables/                      # JSON metrics and comparison tables
├── run_pipeline.py                  # Full end-to-end pipeline runner
├── requirements.txt                 # Python dependencies
└── README.md
```

## Model Architecture

**Tabular Attention-ResNet** — a custom architecture for clinical tabular data:

1. **Linear Projection** (11 → 128 dims) with BatchNorm + Dropout (p=0.2)
2. **Self-Attention Gating** — dynamically weights critical biomarkers (e.g., ST depression, chest pain type)
3. **Residual Dense Block 1** (128 → 128, GELU activation)
4. **Residual Dense Block 2** (128 → 64, GELU activation)
5. **Classifier Head** (64 → 32 → 1, sigmoid output)

## Federated Learning Protocol

- **K = 5 simulated hospital nodes** with Dirichlet-based Non-IID splits (α = 0.5)
- **R = 30 communication rounds**, 3 local epochs per round
- **FedAvg**: Standard federated averaging of model weights
- **FedProx**: FedAvg + proximal regularization term (μ/2)||w − w_t||² to prevent client drift
- **Optimizer**: AdamW (lr = 1e-3, weight_decay = 1e-4)
- **Loss**: Binary Cross-Entropy with Logits

## Results

| Method             | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
|--------------------|----------|-----------|--------|----------|---------|
| Centralized        | 0.9076   | 0.9029    | 0.9300 | 0.9163   | 0.9682  |
| FedAvg             | 0.8641   | 0.8151    | 0.9700 | 0.8858   | 0.9461  |
| FedProx (μ=0.01)   | 0.8587   | 0.8190    | 0.9500 | 0.8796   | 0.9395  |

## Setup & Installation

```bash
# Install dependencies
pip install -r requirements.txt

# Run the full pipeline (data prep → training → evaluation)
python run_pipeline.py
```

## Deployment

### FastAPI (REST API)

```bash
cd CardioFed
uvicorn deployment.api:app --host 0.0.0.0 --port 8000 --reload
```

API endpoints:
- `POST /predict` — Submit patient features, get risk score + feature attributions + recommendations
- `GET /health` — Health check
- `GET /feature-info` — Expected input schema

### Streamlit (Interactive UI)

```bash
cd CardioFed
streamlit run deployment/streamlit_app.py --server.port 8501
```

## Dataset

Combined UCI / Kaggle Heart Disease Dataset (Cleveland, Hungarian, Switzerland, Long Beach VA, and Statlog cohorts): 917 unique patient records, 11 clinical features, binary target (HeartDisease).

**Features**: Age, Sex, ChestPainType, RestingBP, Cholesterol, FastingBS, RestingECG, MaxHR, ExerciseAngina, Oldpeak, ST_Slope

## Course

CS455 Deep Learning — Fall 2026
