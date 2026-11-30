"""Streamlit app for anemia screening predictions.

Run:
    streamlit run app.py
"""
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import shap
import streamlit as st

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "anemia_model.joblib"

st.set_page_config(page_title="Anemia Prediction", page_icon="🩸", layout="centered")


@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        st.error("Model not found. Run `python src/train.py` first.")
        st.stop()
    bundle = joblib.load(MODEL_PATH)
    pipe = bundle["pipeline"]
    explainer = shap.TreeExplainer(pipe.named_steps["model"])
    return bundle, explainer


bundle, explainer = load_model()
pipe, features = bundle["pipeline"], bundle["features"]

st.title("Anemia Prediction")
st.caption(f"Model: {bundle['model_name']} trained on 534 unique CBC records. For learning purposes only, not medical advice.")

with st.form("inputs"):
    c1, c2 = st.columns(2)
    gender = c1.selectbox("Gender code (as in dataset)", [0, 1], key="gender", help="Dataset encoding. See README note on gender coding.")
    hb = c2.number_input("Hemoglobin (g/dL)", 4.0, 20.0, 13.0, 0.1, key="hb")
    mch = c1.number_input("MCH (pg)", 10.0, 40.0, 23.0, 0.1, key="mch")
    mchc = c2.number_input("MCHC (g/dL)", 20.0, 40.0, 30.0, 0.1, key="mchc")
    mcv = c1.number_input("MCV (fL)", 50.0, 120.0, 85.0, 0.1, key="mcv")
    submitted = st.form_submit_button("Predict", use_container_width=True)

if submitted:
    row = pd.DataFrame([[gender, hb, mch, mchc, mcv]], columns=features)
    proba = float(pipe.predict_proba(row)[0, 1])
    anemic = proba >= 0.5

    if anemic:
        st.error(f"Likely anemic  ·  probability {proba:.0%}")
    else:
        st.success(f"Likely not anemic  ·  probability of anemia {proba:.0%}")

    cutoff = 13.5 if gender == 1 else 12.0
    st.write(f"Reference: the dataset labels anyone with Gender={gender} as anemic below **{cutoff} g/dL** hemoglobin.")

    st.subheader("Why this prediction")
    scaled = pd.DataFrame(pipe.named_steps["scaler"].transform(row), columns=features)
    sv = explainer(scaled)[0, :, 1]
    sv.data = row.to_numpy()[0]
    fig = plt.figure()
    shap.plots.waterfall(sv, show=False)
    st.pyplot(fig, clear_figure=True)
    st.caption("Red bars push toward anemic, blue bars push away. Values are shown in original units.")
