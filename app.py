import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Telecom Churn Prediction", page_icon="📞", layout="wide")


@st.cache_resource
def load_files():
    return joblib.load("churn_model.pkl")


saved = load_files()
model, scaler, columns = saved["model"], saved["scaler"], saved["columns"]

st.title("📞 Telecom Customer Churn Prediction")
st.write("Enter the customer details and click **Predict**. Model: Logistic Regression.")

yes_no = ["No", "Yes"]
c1, c2, c3 = st.columns(3)

with c1:
    st.subheader("Customer")
    gender = st.selectbox("Gender", ["Female", "Male"])
    senior = st.selectbox("Senior citizen", yes_no)
    partner = st.selectbox("Partner", yes_no)
    dependents = st.selectbox("Dependents", yes_no)
    tenure = st.slider("Tenure (months)", 0, 72, 12)

with c2:
    st.subheader("Services")
    phone = st.selectbox("Phone service", ["Yes", "No"])
    if phone == "Yes":
        lines = st.selectbox("Multiple lines", yes_no)
    else:
        lines = "No phone service"
    internet = st.selectbox("Internet service", ["Fiber optic", "DSL", "No"])
    services = {}
    for key, label in [
        ("OnlineSecurity", "Online security"),
        ("OnlineBackup", "Online backup"),
        ("DeviceProtection", "Device protection"),
        ("TechSupport", "Tech support"),
        ("StreamingTV", "Streaming TV"),
        ("StreamingMovies", "Streaming movies"),
    ]:
        if internet == "No":
            services[key] = "No internet service"
        else:
            services[key] = st.selectbox(label, yes_no)

with c3:
    st.subheader("Account")
    contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
    paperless = st.selectbox("Paperless billing", ["Yes", "No"])
    payment = st.selectbox(
        "Payment method",
        ["Electronic check", "Mailed check",
         "Bank transfer (automatic)", "Credit card (automatic)"],
    )
    monthly = st.number_input("Monthly charges", 0.0, 200.0, 70.0)
    total = st.number_input("Total charges", 0.0, 10000.0, float(monthly * tenure))

if st.button("Predict", type="primary"):
    row = pd.DataFrame([{
        "gender": gender, "SeniorCitizen": 1 if senior == "Yes" else 0,
        "Partner": partner, "Dependents": dependents, "tenure": tenure,
        "PhoneService": phone, "MultipleLines": lines,
        "InternetService": internet, **services,
        "Contract": contract, "PaperlessBilling": paperless,
        "PaymentMethod": payment,
        "MonthlyCharges": monthly, "TotalCharges": total,
    }])

    # Same encoding and scaling as in the notebook
    row = pd.get_dummies(row).reindex(columns=columns, fill_value=0)
    numeric = ["tenure", "MonthlyCharges", "TotalCharges"]
    row[numeric] = scaler.transform(row[numeric])

    churn_index = [i for i, c in enumerate(model.classes_) if c in ("Yes", 1)][0]
    probability = model.predict_proba(row)[0][churn_index]

    if probability >= 0.5:
        st.error("⚠️ This customer is likely to leave (churn).")
    else:
        st.success("✅ This customer is likely to stay.")
    st.metric("Churn probability", f"{probability:.1%}")
    st.progress(float(probability))
