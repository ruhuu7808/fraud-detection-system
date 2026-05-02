import streamlit as st
import numpy as np
from xgboost import XGBClassifier
from sklearn.datasets import make_classification

st.set_page_config(page_title="Fraud Detection", page_icon="🛡️")

@st.cache_resource
def load_model():
    X, y = make_classification(
        n_samples=1000,
        n_features=10,
        random_state=42
    )
    model = XGBClassifier(n_estimators=50)
    model.fit(X, y)
    import joblib
    joblib.dump(model, 'fraud_model.pkl')
    return model

model = load_model()

st.title("🛡️ Fraud Detection System")
st.write("Enter transaction details to check for fraud:")

col1, col2 = st.columns(2)

with col1:
    amount = st.number_input("Transaction Amount ($)", value=100.0)
    loc_score = st.number_input("Location Score", value=0.05)
    history = st.number_input("User History Score", value=0.5)

with col2:
    device = st.number_input("Device Score", value=0.1)
    time = st.number_input("Time of Day", value=12.0)
    limit = st.number_input("Daily Limit Used (%)", value=20.0)

if st.button("Check Transaction"):
    features = np.array([[amount, loc_score, history, device, time, limit, 0, 0, 0, 0]])

    prediction = model.predict(features)
    probability = model.predict_proba(features)[0][1]

    st.divider()

    if prediction[0] == 1:
        st.error("⚠️ ALERT: Fraudulent Transaction Detected!")
        st.write(f"Risk Score: {probability*100:.2f}%")
    else:
        st.success("✅ Safe Transaction")
        st.write(f"Risk Score: {probability*100:.2f}%")

st.info("Prototype model for demonstration.")