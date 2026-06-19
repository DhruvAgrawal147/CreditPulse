import streamlit as st
import pandas as pd
import joblib

# ================== Page Config ==================
st.set_page_config(
    page_title="CreditPulse : Loan Approval Predictor",
    page_icon="🏦",
    layout="wide"
)

# ================== Load Model ==================
model = joblib.load("model.pkl")
scaler = joblib.load("scaler.pkl")
ohe = joblib.load("ohe.pkl")

# ================== Custom CSS ==================
st.markdown("""
<style>
.main{
    background-color:#f5f7fa;
}

.stButton>button{
    width:100%;
    background-color:#1f77b4;
    color:white;
    border-radius:10px;
    height:3em;
    font-size:18px;
}

h1{
    color:#1f77b4;
}

.block-container{
    padding-top:2rem;
}
</style>
""", unsafe_allow_html=True)

# ================== Header ==================
st.title("🏦 CreditPulse")
st.markdown("### Predict whether a loan application will be approved")

# ================== Sidebar ==================
st.sidebar.header("ℹ About")
st.sidebar.info(
"""
This app predicts loan approval using a Machine Learning model.
Fill in applicant details and click **Predict**.
"""
)

# ================== Applicant Details ==================
st.subheader("👤 Applicant Information")

col1, col2, col3 = st.columns(3)

with col1:
    applicant_income = st.number_input("Applicant Income", min_value=0.0)
    age = st.number_input("Age", min_value=18, max_value=100)
    dependents = st.number_input("Dependents", min_value=0, max_value=10)
    employment_status = st.selectbox(
        "Employment Status",
        ["Salaried", "Self-Employed", "Contract", "Unemployed"]
    )

with col2:
    coapplicant_income = st.number_input("Coapplicant Income", min_value=0.0)
    credit_score = st.number_input("Credit Score", min_value=0.0)
    existing_loans = st.number_input("Existing Loans", min_value=0)
    marital_status = st.selectbox(
        "Marital Status",
        ["Single", "Married"]
    )

with col3:
    savings = st.number_input("Savings", min_value=0.0)
    collateral_value = st.number_input("Collateral Value", min_value=0.0)
    dti_ratio = st.number_input("DTI Ratio", min_value=0.0)
    gender = st.selectbox(
        "Gender",
        ["Male", "Female"]
    )

# ================== Loan Details ==================
st.subheader("💰 Loan Information")

col4, col5, col6 = st.columns(3)

with col4:
    loan_amount = st.number_input("Loan Amount", min_value=0.0)
    loan_term = st.number_input("Loan Term (Months)", min_value=1)

with col5:
    loan_purpose = st.selectbox(
        "Loan Purpose",
        ["Home", "Education", "Personal", "Business"]
    )
    property_area = st.selectbox(
        "Property Area",
        ["Urban", "Semi-Urban", "Rural"]
    )

with col6:
    education_level = st.selectbox(
        "Education Level",
        ["Undergraduate", "Graduate", "Postgraduate"]
    )

    employer_category = st.selectbox(
        "Employer Category",
        ["Government", "MNC", "Private", "Unemployed", "Business"]
    )

education_map = {
    "Graduate": 0,
    "Postgraduate": 1,
    "Undergraduate": 2
}

# ================== Summary ==================
st.subheader("📊 Loan Summary")

c1, c2, c3 = st.columns(3)

with c1:
    st.metric("Loan Amount", f"₹{loan_amount:,.0f}")

with c2:
    st.metric("Income", f"₹{applicant_income:,.0f}")

with c3:
    st.metric("Credit Score", credit_score)

# ================== Prediction Button ==================
if st.button("🔍 Predict Loan Approval"):

    df_input = pd.DataFrame([{
        "Applicant_Income": applicant_income,
        "Coapplicant_Income": coapplicant_income,
        "Employment_Status": employment_status,
        "Age": age,
        "Marital_Status": marital_status,
        "Dependents": dependents,
        "Credit_Score": credit_score,
        "Existing_Loans": existing_loans,
        "DTI_Ratio": dti_ratio,
        "Savings": savings,
        "Collateral_Value": collateral_value,
        "Loan_Amount": loan_amount,
        "Loan_Term": loan_term,
        "Loan_Purpose": loan_purpose,
        "Property_Area": property_area,
        "Education_Level": education_map[education_level],
        "Gender": gender,
        "Employer_Category": employer_category
    }])

    cols = [
        "Employment_Status",
        "Marital_Status",
        "Loan_Purpose",
        "Property_Area",
        "Gender",
        "Employer_Category"
    ]

    encoded = ohe.transform(df_input[cols])

    encoded_df = pd.DataFrame(
        encoded,
        columns=ohe.get_feature_names_out(cols)
    )

    df_final = df_input.drop(columns=cols)

    df_final = pd.concat(
        [df_final.reset_index(drop=True),
         encoded_df.reset_index(drop=True)],
        axis=1
    )

    # Feature Engineering
    df_final["DTI_Ratio_sq"] = df_final["DTI_Ratio"]**2
    df_final["Credit_Score_sq"] = df_final["Credit_Score"]**2

    df_final.drop(
        columns=["Credit_Score", "DTI_Ratio"],
        inplace=True
    )

    X_scaled = scaler.transform(df_final)

    pred = model.predict(X_scaled)

    # Probability
    prob = model.predict_proba(X_scaled)[0]

    st.divider()

    if pred[0] == 1:
        st.success("✅ Loan Approved")
        st.progress(int(prob[1]*100))

        st.balloons()

    else:
        st.error("❌ Loan Rejected")
        st.progress(int(prob[0]*100))
        