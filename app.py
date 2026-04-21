import streamlit as st
import joblib
import plotly.graph_objects as go
from utils import advanced_smiles_features

st.set_page_config(page_title="Chem Risk Predictor", layout="wide")

st.markdown(
    """
    <h1 style='text-align: center;'>🧪 Chem Risk Predictor</h1>
    <p style='text-align: center; font-size:18px;'>
        Enter a SMILES string to predict pIC50 and visualize the risk level.
    </p>
    """,
    unsafe_allow_html=True
)

@st.cache_resource
def load_models():
    model = joblib.load("lgb_model.pkl")
    x_scaler = joblib.load("x_scaler.pkl")
    y_scaler = joblib.load("y_scaler.pkl")
    return model, x_scaler, y_scaler

model, x_scaler, y_scaler = load_models()

def risk_label(pic50):
    if pic50 < 6.35:
        return "LOW RISK", "green", "Low predicted activity"
    elif pic50 < 7.65:
        return "MEDIUM RISK", "orange", "Moderate predicted activity"
    else:
        return "HIGH RISK", "red", "High predicted activity"

st.sidebar.header("Example SMILES")
example = st.sidebar.selectbox(
    "Choose a test molecule",
    [
        "CCO",
        "c1ccccc1",
        "CCN(CC)C(=O)Nc1ccc(Cl)cc1",
        "CN1C=NC2=C1C(=O)N(C)C(=O)N2C",
        "CC(C)CC1=CC=C(C=C1)C(C)C(=O)O"
    ]
)

smiles = st.text_input("Enter SMILES", example)

col1, col2 = st.columns([1, 1])

if st.button("Predict"):
    try:
        feat = advanced_smiles_features(smiles, 512).reshape(1, -1)
        feat_scaled = x_scaler.transform(feat)
        pred_scaled = model.predict(feat_scaled)
        pic50 = float(y_scaler.inverse_transform(pred_scaled.reshape(-1, 1))[0][0])

        label, color, desc = risk_label(pic50)

        with col1:
            st.subheader("Prediction")
            st.metric("Predicted pIC50", f"{pic50:.2f}")

            if label == "LOW RISK":
                st.success(label)
            elif label == "MEDIUM RISK":
                st.warning(label)
            else:
                st.error(label)

            st.write(desc)
            st.code(smiles, language="text")

        with col2:
            st.subheader("Risk Gauge")
            fig = go.Figure(go.Indicator(
                mode="gauge+number",
                value=pic50,
                title={'text': "pIC50"},
                gauge={
                    'axis': {'range': [0, 12]},
                    'bar': {'color': color},
                    'steps': [
                        {'range': [0, 6.35], 'color': "#b7efc5"},
                        {'range': [6.35, 7.65], 'color': "#ffe08a"},
                        {'range': [7.65, 12], 'color': "#ffadad"}
                    ]
                }
            ))
            fig.update_layout(height=400)
            st.plotly_chart(fig, use_container_width=True)

    except Exception as e:
        st.error(f"Error: {e}")