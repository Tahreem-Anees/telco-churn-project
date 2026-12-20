# app.py
# A simple Streamlit web app.
# The user enters customer details and the saved model predicts if the customer may leave.

import joblib
import pandas as pd
import streamlit as st

# Page settings. This must be the first Streamlit command.
st.set_page_config(page_title="Churn Predictor", page_icon="📡", layout="wide")

MODEL_PATH = "models/best_pipeline.joblib"  # saved by hyperparameter_search.py


@st.cache_resource
def load_model():
    """Load the saved pipeline once and keep it in memory."""
    return joblib.load(MODEL_PATH)


model = load_model()

st.title("📡 Telecom Customer Churn Predictor")
st.write(
    "Fill in the customer details below and click **Predict**. "
    "The model tells how likely it is that this customer will leave the company."
)
st.divider()

# Answer lists. The words must match the training data exactly.
yes_no = ["No", "Yes"]
internet_extra = ["No", "Yes", "No internet service"]

# Three columns, each inside a bordered box (card)
col1, col2, col3 = st.columns(3)

with col1:
    with st.container(border=True):
        st.subheader("👤 Customer")
        gender = st.selectbox("Gender", ["Female", "Male"])
        senior = st.selectbox("Senior citizen", yes_no)
        partner = st.selectbox("Has a partner", yes_no)
        dependents = st.selectbox("Has dependents", yes_no)
        tenure = st.slider("Tenure (months with the company)", 0, 72, 12)

with col2:
    with st.container(border=True):
        st.subheader("📶 Services")
        phone = st.selectbox("Phone service", yes_no)
        multiple_lines = st.selectbox("Multiple lines", ["No", "Yes", "No phone service"])
        internet = st.selectbox("Internet service", ["DSL", "Fiber optic", "No"])
        online_security = st.selectbox("Online security", internet_extra)
        online_backup = st.selectbox("Online backup", internet_extra)
        device_protection = st.selectbox("Device protection", internet_extra)

with col3:
    with st.container(border=True):
        st.subheader("💳 Billing and extras")
        tech_support = st.selectbox("Tech support", internet_extra)
        streaming_tv = st.selectbox("Streaming TV", internet_extra)
        streaming_movies = st.selectbox("Streaming movies", internet_extra)
        contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
        paperless = st.selectbox("Paperless billing", yes_no)
        payment = st.selectbox(
            "Payment method",
            ["Electronic check", "Mailed check",
             "Bank transfer (automatic)", "Credit card (automatic)"],
        )
        monthly = st.number_input("Monthly charges", 0.0, 200.0, 70.0)

# The user does not know the total, so we estimate it: months x monthly charge
total = tenure * monthly
st.caption(f"Total charges (estimated as tenure x monthly charges): {total:.2f}")

# type="primary" paints the button with the theme color
if st.button("🔮 Predict", type="primary"):
    # One row with the same column names the model was trained on
    row = pd.DataFrame([{
        "gender": gender,
        "SeniorCitizen": 1 if senior == "Yes" else 0,
        "Partner": partner,
        "Dependents": dependents,
        "tenure": tenure,
        "PhoneService": phone,
        "MultipleLines": multiple_lines,
        "InternetService": internet,
        "OnlineSecurity": online_security,
        "OnlineBackup": online_backup,
        "DeviceProtection": device_protection,
        "TechSupport": tech_support,
        "StreamingTV": streaming_tv,
        "StreamingMovies": streaming_movies,
        "Contract": contract,
        "PaperlessBilling": paperless,
        "PaymentMethod": payment,
        "MonthlyCharges": monthly,
        "TotalCharges": total,
    }])

    probability = model.predict_proba(row)[0][1]  # chance of leaving (0 to 1)
    prediction = model.predict(row)[0]            # 1 = leaves, 0 = stays

    st.divider()
    st.subheader("Result")
    st.metric("Chance of leaving", f"{probability:.0%}")
    st.progress(float(probability))  # a bar that fills up with the chance
    if prediction == 1:
        st.error("⚠️ This customer is likely to LEAVE.")
    else:
        st.success("✅ This customer is likely to STAY.")