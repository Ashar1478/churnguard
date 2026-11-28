"""
ChurnGuard - Predictive Customer Retention Analytics
Streamlit web app for real-time churn risk scoring.

Run locally:
    streamlit run app/app.py
"""

import streamlit as st
import pandas as pd
import joblib
import json
import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, "model", "churn_pipeline.pkl")
SCHEMA_PATH = os.path.join(BASE_DIR, "model", "schema.json")
METRICS_PATH = os.path.join(BASE_DIR, "model", "metrics.json")

st.set_page_config(page_title="ChurnGuard", page_icon="📊", layout="centered")


@st.cache_resource
def load_artifacts():
    pipeline = joblib.load(MODEL_PATH)
    with open(SCHEMA_PATH) as f:
        schema = json.load(f)
    with open(METRICS_PATH) as f:
        metrics = json.load(f)
    return pipeline, schema, metrics


pipeline, schema, metrics = load_artifacts()

st.title("📊 ChurnGuard")
st.caption("Predictive Customer Retention Analytics — enter customer details to estimate churn risk.")

with st.sidebar:
    st.header("Model Info")
    best = metrics["best_model"]
    st.write(f"**Active model:** {best}")
    for r in metrics["results"]:
        if r["model"] == best:
            st.metric("Accuracy", r["accuracy"])
            st.metric("F1 Score", r["f1_score"])
            st.metric("ROC-AUC", r["roc_auc"])
    st.markdown("---")
    st.caption("Model trained on the IBM Telco Customer Churn dataset (7,043 customers).")

st.subheader("Customer Details")

col1, col2 = st.columns(2)

with col1:
    gender = st.selectbox("Gender", schema["categorical_options"]["gender"])
    senior = st.selectbox("Senior Citizen", schema["categorical_options"]["SeniorCitizen"])
    partner = st.selectbox("Has Partner", schema["categorical_options"]["Partner"])
    dependents = st.selectbox("Has Dependents", schema["categorical_options"]["Dependents"])
    phone_service = st.selectbox("Phone Service", schema["categorical_options"]["PhoneService"])
    multiple_lines = st.selectbox("Multiple Lines", schema["categorical_options"]["MultipleLines"])
    internet_service = st.selectbox("Internet Service", schema["categorical_options"]["InternetService"])
    online_security = st.selectbox("Online Security", schema["categorical_options"]["OnlineSecurity"])

with col2:
    online_backup = st.selectbox("Online Backup", schema["categorical_options"]["OnlineBackup"])
    device_protection = st.selectbox("Device Protection", schema["categorical_options"]["DeviceProtection"])
    tech_support = st.selectbox("Tech Support", schema["categorical_options"]["TechSupport"])
    streaming_tv = st.selectbox("Streaming TV", schema["categorical_options"]["StreamingTV"])
    streaming_movies = st.selectbox("Streaming Movies", schema["categorical_options"]["StreamingMovies"])
    contract = st.selectbox("Contract Type", schema["categorical_options"]["Contract"])
    paperless = st.selectbox("Paperless Billing", schema["categorical_options"]["PaperlessBilling"])
    payment_method = st.selectbox("Payment Method", schema["categorical_options"]["PaymentMethod"])

st.subheader("Account Details")
c1, c2, c3 = st.columns(3)
with c1:
    tenure = st.slider("Tenure (months)", 0, 72, 12)
with c2:
    monthly_charges = st.number_input("Monthly Charges ($)", min_value=0.0, max_value=200.0, value=70.0, step=1.0)
with c3:
    total_charges = st.number_input("Total Charges ($)", min_value=0.0, max_value=10000.0,
                                     value=float(tenure * monthly_charges), step=1.0)

if st.button("Predict Churn Risk", type="primary", use_container_width=True):
    input_dict = {
        "gender": gender,
        "SeniorCitizen": senior,
        "Partner": partner,
        "Dependents": dependents,
        "tenure": tenure,
        "PhoneService": phone_service,
        "MultipleLines": multiple_lines,
        "InternetService": internet_service,
        "OnlineSecurity": online_security,
        "OnlineBackup": online_backup,
        "DeviceProtection": device_protection,
        "TechSupport": tech_support,
        "StreamingTV": streaming_tv,
        "StreamingMovies": streaming_movies,
        "Contract": contract,
        "PaperlessBilling": paperless,
        "PaymentMethod": payment_method,
        "MonthlyCharges": monthly_charges,
        "TotalCharges": total_charges,
    }

    input_df = pd.DataFrame([input_dict])
    prediction = pipeline.predict(input_df)[0]
    probability = pipeline.predict_proba(input_df)[0][1]

    st.markdown("---")
    if prediction == 1:
        st.error(f"⚠️ High Risk of Churn — Probability: {probability:.1%}")
        st.write("Recommended action: proactive retention outreach (discount, contract upgrade offer, or support check-in).")
    else:
        st.success(f"✅ Low Risk of Churn — Probability: {probability:.1%}")
        st.write("This customer looks stable. No immediate retention action required.")

    st.progress(min(float(probability), 1.0))
