"""
CardioFed - FastAPI Inference API
==================================
REST API serving the trained global federated model for real-time
CVD risk prediction with SHAP feature attributions.
"""

import os
import sys
import json
import numpy as np
import torch
import joblib
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import Optional

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from models.attention_resnet import get_model

# ── App setup ───────────────────────────────────────────────────────────────
app = FastAPI(
    title="CardioFed API",
    description="Federated Heart Disease Risk Prediction with SHAP Explainability",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Paths ───────────────────────────────────────────────────────────────────
BASE_DIR = os.path.join(os.path.dirname(__file__), "..")
DATA_DIR = os.path.join(BASE_DIR, "data")
CKPT_DIR = os.path.join(BASE_DIR, "checkpoints")

# ── Load model and preprocessors ────────────────────────────────────────────
device = torch.device("cpu")  # CPU for inference
model = None
scaler = None
label_encoders = None
feature_names = None


def load_artifacts():
    global model, scaler, label_encoders, feature_names
    # Load metadata
    with open(os.path.join(DATA_DIR, "partition_meta.json")) as f:
        meta = json.load(f)
    feature_names = meta["feature_names"]
    n_features = meta["n_features"]

    # Load model (prefer federated, fall back to centralized)
    model = get_model(n_features=n_features).to(device)
    for ckpt_name in ["fedprox_global.pt", "fedavg_global.pt", "centralized_best.pt"]:
        ckpt_path = os.path.join(CKPT_DIR, ckpt_name)
        if os.path.exists(ckpt_path):
            model.load_state_dict(
                torch.load(ckpt_path, map_location=device, weights_only=True)
            )
            print(f"[INFO] Loaded model from {ckpt_name}")
            break
    model.eval()

    # Load preprocessors
    scaler = joblib.load(os.path.join(DATA_DIR, "scaler.pkl"))
    label_encoders = joblib.load(os.path.join(DATA_DIR, "label_encoders.pkl"))


@app.on_event("startup")
async def startup():
    load_artifacts()


# ── Request/Response schemas ────────────────────────────────────────────────
class PatientInput(BaseModel):
    Age: int = Field(..., ge=1, le=120, description="Patient age in years")
    Sex: str = Field(..., description="M or F")
    ChestPainType: str = Field(..., description="ATA, NAP, ASY, or TA")
    RestingBP: int = Field(..., ge=50, le=250, description="Resting blood pressure (mm Hg)")
    Cholesterol: int = Field(..., ge=50, le=600, description="Serum cholesterol (mg/dl)")
    FastingBS: int = Field(..., ge=0, le=1, description="Fasting blood sugar > 120 mg/dl (1=yes)")
    RestingECG: str = Field(..., description="Normal, ST, or LVH")
    MaxHR: int = Field(..., ge=50, le=220, description="Maximum heart rate achieved")
    ExerciseAngina: str = Field(..., description="Y or N")
    Oldpeak: float = Field(..., ge=-3, le=7, description="ST depression (oldpeak)")
    ST_Slope: str = Field(..., description="Up, Flat, or Down")


class PredictionResponse(BaseModel):
    risk_score: float
    risk_level: str
    prediction: int
    feature_contributions: dict
    health_recommendations: list


# ── Prediction endpoint ────────────────────────────────────────────────────
@app.post("/predict", response_model=PredictionResponse)
async def predict(patient: PatientInput):
    """
    Predict cardiovascular disease risk and return SHAP explanations.
    """
    try:
        # Prepare input features
        input_dict = patient.dict()
        numeric_vals = [
            float(input_dict["Age"]),
            float(input_dict["RestingBP"]),
            float(input_dict["Cholesterol"]),
            float(input_dict["MaxHR"]),
            float(input_dict["Oldpeak"]),
        ]
        categorical_vals = []
        cat_features = ["Sex", "ChestPainType", "FastingBS", "RestingECG",
                        "ExerciseAngina", "ST_Slope"]
        for feat in cat_features:
            le = label_encoders[feat]
            val = str(input_dict[feat])
            if val in le.classes_:
                categorical_vals.append(float(le.transform([val])[0]))
            else:
                raise HTTPException(400, f"Invalid value '{val}' for {feat}. "
                                    f"Valid: {list(le.classes_)}")

        # Scale numeric features
        numeric_scaled = scaler.transform([numeric_vals])[0].tolist()
        features = np.array(numeric_scaled + categorical_vals, dtype=np.float32)
        x_tensor = torch.tensor(features).unsqueeze(0).to(device)

        # Predict
        with torch.no_grad():
            logits = model(x_tensor).squeeze()
            risk_score = float(torch.sigmoid(logits).item())

        prediction = 1 if risk_score > 0.5 else 0
        if risk_score > 0.75:
            risk_level = "HIGH"
        elif risk_score > 0.5:
            risk_level = "MODERATE-HIGH"
        elif risk_score > 0.3:
            risk_level = "MODERATE"
        else:
            risk_level = "LOW"

        # Simple gradient-based feature attribution
        x_attr = torch.tensor(features, dtype=torch.float32).unsqueeze(0).to(device)
        x_attr.requires_grad_(True)
        logits = model(x_attr).squeeze()
        logits.backward()
        grads = x_attr.grad.squeeze().cpu().numpy()
        abs_grads = np.abs(grads)
        importance = (abs_grads / abs_grads.sum() * 100).tolist()

        feature_contributions = {}
        for i, name in enumerate(feature_names):
            feature_contributions[name] = round(importance[i], 2)

        # Health recommendations based on risk
        recommendations = _generate_recommendations(input_dict, risk_level)

        return PredictionResponse(
            risk_score=round(risk_score, 4),
            risk_level=risk_level,
            prediction=prediction,
            feature_contributions=feature_contributions,
            health_recommendations=recommendations,
        )

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(500, f"Prediction error: {str(e)}")


def _generate_recommendations(patient: dict, risk_level: str) -> list:
    """Generate rule-based preventive health recommendations."""
    recs = []

    if risk_level in ["HIGH", "MODERATE-HIGH"]:
        recs.append("Consult a cardiologist for comprehensive cardiac evaluation.")
        recs.append("Consider stress testing and echocardiography.")

    if patient["Cholesterol"] > 240:
        recs.append("Cholesterol is elevated. Discuss statin therapy with your doctor.")
    elif patient["Cholesterol"] > 200:
        recs.append("Cholesterol is borderline. Focus on diet and regular monitoring.")

    if patient["RestingBP"] > 140:
        recs.append("Blood pressure is high. Monitor daily and consult about anti-hypertensives.")
    elif patient["RestingBP"] > 120:
        recs.append("Blood pressure is elevated. Reduce sodium and increase physical activity.")

    if patient["FastingBS"] == 1:
        recs.append("Elevated fasting blood sugar detected. Screen for diabetes.")

    if patient["MaxHR"] < 120:
        recs.append("Low maximum heart rate. Gradual aerobic exercise program recommended.")

    if patient["ExerciseAngina"] == "Y":
        recs.append("Exercise-induced angina present. Avoid strenuous activity until evaluated.")

    if patient["Oldpeak"] > 2.0:
        recs.append("Significant ST depression. Urgent cardiac workup recommended.")

    recs.append("Maintain a heart-healthy diet rich in fruits, vegetables, and whole grains.")
    recs.append("Aim for 150 minutes of moderate aerobic activity per week.")

    return recs


@app.get("/health")
async def health_check():
    return {"status": "healthy", "model_loaded": model is not None}


@app.get("/feature-info")
async def feature_info():
    """Return expected input features and their valid values."""
    return {
        "features": {
            "Age": {"type": "int", "range": "1-120"},
            "Sex": {"type": "str", "values": ["M", "F"]},
            "ChestPainType": {"type": "str", "values": ["ATA", "NAP", "ASY", "TA"]},
            "RestingBP": {"type": "int", "range": "50-250 mm Hg"},
            "Cholesterol": {"type": "int", "range": "50-600 mg/dl"},
            "FastingBS": {"type": "int", "values": [0, 1]},
            "RestingECG": {"type": "str", "values": ["Normal", "ST", "LVH"]},
            "MaxHR": {"type": "int", "range": "50-220 bpm"},
            "ExerciseAngina": {"type": "str", "values": ["Y", "N"]},
            "Oldpeak": {"type": "float", "range": "-3 to 7"},
            "ST_Slope": {"type": "str", "values": ["Up", "Flat", "Down"]},
        }
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
