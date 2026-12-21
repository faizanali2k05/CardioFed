"""
CardioFed - Streamlit Healthcare Assistant
===========================================
Interactive web application for cardiovascular disease risk assessment.
Features: patient input form, risk score visualization, SHAP-style
feature contributions, and personalized health recommendations.
"""

import os
import sys
import json
import numpy as np
import torch
import joblib
import streamlit as st
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from models.attention_resnet import get_model

# ── Page config ─────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="CardioFed - Heart Disease Risk Assistant",
    page_icon="❤️",
    layout="wide",
)

# ── Paths ───────────────────────────────────────────────────────────────────
BASE_DIR = os.path.join(os.path.dirname(__file__), "..")
DATA_DIR = os.path.join(BASE_DIR, "data")
CKPT_DIR = os.path.join(BASE_DIR, "checkpoints")
RESULTS_DIR = os.path.join(BASE_DIR, "results")


@st.cache_resource
def load_model():
    """Load trained model and preprocessors."""
    with open(os.path.join(DATA_DIR, "partition_meta.json")) as f:
        meta = json.load(f)
    n_features = meta["n_features"]
    feature_names = meta["feature_names"]

    model = get_model(n_features=n_features)
    for ckpt in ["fedprox_global.pt", "fedavg_global.pt", "centralized_best.pt"]:
        path = os.path.join(CKPT_DIR, ckpt)
        if os.path.exists(path):
            model.load_state_dict(
                torch.load(path, map_location="cpu", weights_only=True)
            )
            loaded_from = ckpt
            break
    else:
        loaded_from = "none"
    model.eval()

    scaler = joblib.load(os.path.join(DATA_DIR, "scaler.pkl"))
    label_encoders = joblib.load(os.path.join(DATA_DIR, "label_encoders.pkl"))

    return model, scaler, label_encoders, feature_names, loaded_from


def predict(model, scaler, label_encoders, feature_names, patient_data):
    """Run inference and compute feature attributions."""
    numeric_vals = [
        float(patient_data["Age"]),
        float(patient_data["RestingBP"]),
        float(patient_data["Cholesterol"]),
        float(patient_data["MaxHR"]),
        float(patient_data["Oldpeak"]),
    ]
    categorical_vals = []
    for feat in ["Sex", "ChestPainType", "FastingBS", "RestingECG",
                 "ExerciseAngina", "ST_Slope"]:
        le = label_encoders[feat]
        val = str(patient_data[feat])
        categorical_vals.append(float(le.transform([val])[0]))

    numeric_scaled = scaler.transform([numeric_vals])[0].tolist()
    features = np.array(numeric_scaled + categorical_vals, dtype=np.float32)
    x_tensor = torch.tensor(features, requires_grad=True).unsqueeze(0)

    logits = model(x_tensor).squeeze()
    risk_score = float(torch.sigmoid(logits).item())

    # Gradient-based feature attribution
    logits.backward()
    grads = x_tensor.grad.squeeze().detach().numpy()
    abs_grads = np.abs(grads)
    importance = (abs_grads / (abs_grads.sum() + 1e-8) * 100)

    contributions = {name: round(float(importance[i]), 2)
                     for i, name in enumerate(feature_names)}

    return risk_score, contributions


# ── Load artifacts ──────────────────────────────────────────────────────────
model, scaler, label_encoders, feature_names, loaded_from = load_model()

# ── UI ──────────────────────────────────────────────────────────────────────
st.title("❤️ CardioFed - Heart Disease Risk Assessment")
st.markdown("""
**Privacy-Preserving Federated Deep Learning Healthcare Assistant**

This application uses a Tabular Attention-ResNet model trained via
Federated Learning across simulated hospital nodes — no raw patient
data was centralized during training.
""")

st.sidebar.header("📋 Patient Information")

# Input form
with st.sidebar:
    age = st.slider("Age", 18, 100, 55)
    sex = st.selectbox("Sex", ["M", "F"])
    chest_pain = st.selectbox("Chest Pain Type",
                              ["ASY", "ATA", "NAP", "TA"],
                              help="ASY=Asymptomatic, ATA=Atypical Angina, "
                                   "NAP=Non-Anginal Pain, TA=Typical Angina")
    resting_bp = st.slider("Resting Blood Pressure (mm Hg)", 80, 200, 130)
    cholesterol = st.slider("Serum Cholesterol (mg/dl)", 100, 500, 220)
    fasting_bs = st.selectbox("Fasting Blood Sugar > 120 mg/dl", [0, 1])
    resting_ecg = st.selectbox("Resting ECG", ["Normal", "ST", "LVH"])
    max_hr = st.slider("Maximum Heart Rate", 60, 210, 150)
    exercise_angina = st.selectbox("Exercise-Induced Angina", ["N", "Y"])
    oldpeak = st.slider("ST Depression (Oldpeak)", -2.0, 6.0, 1.0, 0.1)
    st_slope = st.selectbox("ST Slope", ["Up", "Flat", "Down"])

    predict_btn = st.button("🔍 Assess Risk", type="primary", use_container_width=True)

# Main area
if predict_btn:
    patient_data = {
        "Age": age, "Sex": sex, "ChestPainType": chest_pain,
        "RestingBP": resting_bp, "Cholesterol": cholesterol,
        "FastingBS": fasting_bs, "RestingECG": resting_ecg,
        "MaxHR": max_hr, "ExerciseAngina": exercise_angina,
        "Oldpeak": oldpeak, "ST_Slope": st_slope,
    }

    risk_score, contributions = predict(
        model, scaler, label_encoders, feature_names, patient_data
    )

    # ── Risk score display ──
    col1, col2, col3 = st.columns(3)

    if risk_score > 0.75:
        risk_level = "🔴 HIGH RISK"
        color = "#FF4444"
    elif risk_score > 0.5:
        risk_level = "🟠 MODERATE-HIGH RISK"
        color = "#FF8C00"
    elif risk_score > 0.3:
        risk_level = "🟡 MODERATE RISK"
        color = "#FFD700"
    else:
        risk_level = "🟢 LOW RISK"
        color = "#00CC66"

    with col1:
        st.metric("Risk Score", f"{risk_score:.1%}")
    with col2:
        st.markdown(f"### {risk_level}")
    with col3:
        prediction = "Heart Disease Detected" if risk_score > 0.5 else "No Heart Disease"
        st.metric("Prediction", prediction)

    st.divider()

    # ── Feature contributions chart ──
    st.subheader("🔬 Feature Contribution Analysis")
    st.markdown("Gradient-based attribution showing each feature's contribution "
                "to the risk prediction (similar to SHAP values).")

    sorted_contribs = dict(sorted(contributions.items(),
                                  key=lambda x: x[1], reverse=True))
    fig, ax = plt.subplots(figsize=(10, 5))
    names = list(sorted_contribs.keys())
    values = list(sorted_contribs.values())
    colors = plt.cm.RdYlGn_r(np.linspace(0.2, 0.8, len(names)))
    bars = ax.barh(names[::-1], values[::-1], color=colors[::-1])
    ax.set_xlabel("Contribution (%)")
    ax.set_title("Feature Importance for This Prediction")
    ax.grid(True, alpha=0.3, axis="x")
    for bar, val in zip(bars, values[::-1]):
        ax.text(bar.get_width() + 0.3, bar.get_y() + bar.get_height()/2,
                f"{val:.1f}%", va="center", fontsize=9)
    plt.tight_layout()
    st.pyplot(fig)
    plt.close()

    # ── Health recommendations ──
    st.subheader("💊 Personalized Health Recommendations")

    recs = []
    if risk_score > 0.5:
        recs.append("⚠️ **Consult a cardiologist** for comprehensive cardiac evaluation.")
        recs.append("Consider stress testing and echocardiography.")

    if cholesterol > 240:
        recs.append("📊 Cholesterol is elevated. Discuss lipid-lowering therapy with your doctor.")
    elif cholesterol > 200:
        recs.append("📊 Cholesterol is borderline high. Focus on dietary improvements.")

    if resting_bp > 140:
        recs.append("🩺 Blood pressure is high. Monitor daily and discuss medication options.")
    elif resting_bp > 120:
        recs.append("🩺 Blood pressure is elevated. Reduce sodium intake and exercise regularly.")

    if fasting_bs == 1:
        recs.append("🩸 Elevated fasting blood sugar. Screen for diabetes and monitor glucose.")

    if exercise_angina == "Y":
        recs.append("🫀 Exercise-induced angina detected. Avoid strenuous activity until evaluated.")

    if oldpeak > 2.0:
        recs.append("📉 Significant ST depression observed. Urgent cardiac workup recommended.")

    recs.append("🥗 Maintain a heart-healthy diet: fruits, vegetables, whole grains, lean protein.")
    recs.append("🏃 Aim for 150 minutes of moderate aerobic exercise per week.")
    recs.append("🚭 Avoid smoking and limit alcohol consumption.")

    for rec in recs:
        st.markdown(f"- {rec}")

    st.divider()
    st.caption(f"Model: {loaded_from} | "
               "⚠️ This tool is for educational purposes only. "
               "Always consult a healthcare professional for medical decisions.")

else:
    st.info("👈 Enter patient information in the sidebar and click **Assess Risk** "
            "to get a prediction.")

    # Show model info
    with st.expander("ℹ️ About CardioFed"):
        st.markdown("""
        **CardioFed** is a privacy-preserving heart disease prediction system built with:

        - **Tabular Attention-ResNet**: Custom deep learning architecture with self-attention
          gating and residual connections for clinical tabular data
        - **Federated Learning**: Trained across 5 simulated hospital nodes using Flower
          (FedAvg and FedProx), ensuring no raw patient data leaves local servers
        - **Explainability**: Gradient-based feature attributions (SHAP-style) showing
          which biomarkers drive each prediction
        - **Dataset**: Combined UCI/Kaggle Heart Disease Dataset (918 records, 11 features)
        """)

    # Show training results if available
    comparison_path = os.path.join(RESULTS_DIR, "tables", "comparison_summary.json")
    if os.path.exists(comparison_path):
        with open(comparison_path) as f:
            summary = json.load(f)
        st.subheader("📊 Model Performance")
        st.table(summary)
