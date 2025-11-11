import streamlit as st
import pandas as pd
import joblib

st.set_page_config(page_title="IBM HR Attrition Prediction", layout="wide")
st.title("💼 IBM HR Attrition Prediction (Important Features Only)")
st.write("Predict whether an employee is likely to leave using key HR indicators.")

# Load model
try:
    bundle = joblib.load("model/best_model_bundle.pkl")
    model = bundle["model"]
    feature_names = bundle["features"]
    st.success("✅ Model loaded successfully!")
except:
    st.error("❌ Model bundle not found! Please ensure 'best_model_bundle.pkl' exists.")
    st.stop()

# User Inputs (Only Top Features)
st.header("🔹 Enter Key Employee Details")

col1, col2 = st.columns(2)

with col1:
    Age = st.number_input("Age", 18, 60, 30)
    MonthlyIncome = st.number_input("Monthly Income", 1000, 20000, 5000)
    TotalWorkingYears = st.number_input("Total Working Years", 0, 40, 10)
    JobLevel = st.slider("Job Level (1–5)", 1, 5, 2)
    OverTime = st.selectbox("OverTime", ["Yes", "No"])

with col2:
    YearsAtCompany = st.number_input("Years at Company", 0, 40, 5)
    JobSatisfaction = st.slider("Job Satisfaction (1–4)", 1, 4, 3)
    EnvironmentSatisfaction = st.slider("Environment Satisfaction (1–4)", 1, 4, 3)
    DistanceFromHome = st.number_input("Distance From Home (km)", 1, 50, 10)
    WorkLifeBalance = st.slider("Work Life Balance (1–4)", 1, 4, 3)

# Prepare Input Data
input_data = pd.DataFrame({
    "Age": [Age],
    "MonthlyIncome": [MonthlyIncome],
    "TotalWorkingYears": [TotalWorkingYears],
    "JobLevel": [JobLevel],
    "OverTime": [1 if OverTime == "Yes" else 0],
    "YearsAtCompany": [YearsAtCompany],
    "JobSatisfaction": [JobSatisfaction],
    "EnvironmentSatisfaction": [EnvironmentSatisfaction],
    "DistanceFromHome": [DistanceFromHome],
    "WorkLifeBalance": [WorkLifeBalance]
})

# Match Features with Training Columns
# Add missing columns
for col in feature_names:
    if col not in input_data.columns:
        input_data[col] = 0

# Reorder columns to match training
input_data = input_data[feature_names]

# Prediction
if st.button("🔍 Predict Attrition"):
    try:
        prediction = model.predict(input_data)[0]
        if prediction == 1:
            st.error("⚠️ The employee is **likely to leave** (Attrition = Yes).")
            st.balloons()
        else:
            st.success("✅ The employee is **likely to stay** (Attrition = No).")
            st.snow()
    except Exception as e:
        st.error(f"Prediction failed: {e}")
