
import streamlit as st
import requests

# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="📊",
    layout="wide"
)

API_URL = "http://127.0.0.1:8000"

# ==========================================
# CUSTOM STYLING
# ==========================================

st.markdown("""
<style>
.main-title {
    font-size: 34px;
    font-weight: 700;
    color: #2563EB;
}
.subtitle {
    color: #64748B;
    font-size: 16px;
}
.result-card {
    padding: 20px;
    border-radius: 12px;
    background-color: #E8F1FF;
    margin-top: 15px;
}
</style>
""", unsafe_allow_html=True)

# ==========================================
# HEADER
# ==========================================

st.markdown(
    '<div class="main-title">Customer Churn Prediction</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">Machine Learning & Explainable AI Dashboard</div>',
    unsafe_allow_html=True
)

st.divider()

st.info(
    "Enter customer information below to estimate the likelihood of churn."
)

# ==========================================
# CUSTOMER INPUT FORM
# ==========================================

with st.form("customer_form"):

    st.subheader("1. Customer Information")

    col1, col2, col3 = st.columns(3)

    with col1:
        gender = st.selectbox("Gender", ["Female", "Male"])
        senior_citizen = st.selectbox(
            "Senior Citizen", [0, 1],
            format_func=lambda x: "Yes" if x == 1 else "No"
        )
        partner = st.selectbox("Partner", ["Yes", "No"])
        dependents = st.selectbox("Dependents", ["Yes", "No"])

    with col2:
        tenure = st.number_input(
            "Tenure (months)", min_value=0, max_value=100, value=12
        )
        phone_service = st.selectbox(
            "Phone Service", ["Yes", "No"]
        )
        multiple_lines = st.selectbox(
            "Multiple Lines", ["Yes", "No", "No phone service"]
        )
        internet_service = st.selectbox(
            "Internet Service", ["DSL", "Fiber optic", "No"]
        )

    with col3:
        contract = st.selectbox(
            "Contract",
            ["Month-to-month", "One year", "Two year"]
        )
        paperless_billing = st.selectbox(
            "Paperless Billing", ["Yes", "No"]
        )
        payment_method = st.selectbox(
            "Payment Method",
            [
                "Electronic check",
                "Mailed check",
                "Bank transfer (automatic)",
                "Credit card (automatic)"
            ]
        )

    st.divider()

    st.subheader("2. Internet Services")

    col1, col2, col3 = st.columns(3)

    with col1:
        online_security = st.selectbox(
            "Online Security",
            ["Yes", "No", "No internet service"]
        )
        online_backup = st.selectbox(
            "Online Backup",
            ["Yes", "No", "No internet service"]
        )

    with col2:
        device_protection = st.selectbox(
            "Device Protection",
            ["Yes", "No", "No internet service"]
        )
        tech_support = st.selectbox(
            "Tech Support",
            ["Yes", "No", "No internet service"]
        )

    with col3:
        streaming_tv = st.selectbox(
            "Streaming TV",
            ["Yes", "No", "No internet service"]
        )
        streaming_movies = st.selectbox(
            "Streaming Movies",
            ["Yes", "No", "No internet service"]
        )

    st.divider()

    st.subheader("3. Billing Information")

    col1, col2 = st.columns(2)

    with col1:
        monthly_charges = st.number_input(
            "Monthly Charges",
            min_value=0.0,
            value=70.0,
            step=1.0
        )

    with col2:
        total_charges = st.number_input(
            "Total Charges",
            min_value=0.0,
            value=840.0,
            step=1.0
        )

    submitted = st.form_submit_button(
        "Predict Customer Churn",
        type="primary",
        use_container_width=True
    )

# ==========================================
# SEND DATA TO FASTAPI
# ==========================================

if submitted:

    customer_data = {
        "gender": gender,
        "SeniorCitizen": senior_citizen,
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
        "PaperlessBilling": paperless_billing,
        "PaymentMethod": payment_method,
        "MonthlyCharges": monthly_charges,
        "TotalCharges": total_charges
    }

    try:
        with st.spinner("Analyzing customer information..."):

            response = requests.post(
                f"{API_URL}/predict",
                json=customer_data,
                timeout=15
            )

        if response.status_code == 200:

            result = response.json()

            st.divider()
            st.subheader("Prediction Results")

            col1, col2 = st.columns(2)

            with col1:
                st.metric(
                    "Churn Probability",
                    f"{result['churn_probability'] * 100:.2f}%"
                )

            with col2:
                st.metric(
                    "Decision Threshold",
                    f"{result['threshold'] * 100:.2f}%"
                )

            if result["prediction"] == 1:
                st.error("⚠️ Customer likely to churn")
            else:
                st.success("✅ Customer unlikely to churn")

            st.progress(
                min(max(result["churn_probability"], 0.0), 1.0),
                text="Estimated churn probability"
            )

            st.caption(
                "This is a machine learning estimate, not a certainty."
            )

        else:
            st.error(
                f"API Error {response.status_code}: {response.text}"
            )

    except requests.exceptions.ConnectionError:
        st.error(
            "Cannot connect to FastAPI. Make sure the backend "
            "server is running on port 8000."
        )

    except requests.exceptions.RequestException as error:
        st.error(f"Request failed: {error}")
