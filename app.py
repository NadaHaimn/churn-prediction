from pathlib import Path
import joblib
import pandas as pd
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "churn_bundle.joblib"

st.set_page_config(
    page_title="Telco Customer Churn Predictor",
    page_icon="📊",
    layout="wide",
)


@st.cache_resource
def load_bundle(path: Path) -> dict:
    return joblib.load(path)


st.title("Telco Customer Churn Predictor")
st.write(
    "Enter customer details below to predict whether the customer is likely to churn."
)

if not MODEL_PATH.exists():
    st.error(
        f"Model bundle not found at `{MODEL_PATH}`.\n\n"
        "Run `python train.py` first to train and serialize the model."
    )
    st.stop()

bundle = load_bundle(MODEL_PATH)
model = bundle["model"]
encoders = bundle["encoders"]
target_encoder = bundle["target_encoder"]
feature_columns = bundle["feature_columns"]
total_charges_mean = bundle["total_charges_mean"]


def options_for(col: str) -> list[str]:
    return list(encoders[col].classes_)


with st.form("churn_form"):
    col1, col2, col3 = st.columns(3)

    with col1:
        st.subheader("Customer Profile")
        gender = st.selectbox("Gender", options_for("gender"))
        senior_label = st.selectbox("Senior Citizen", ["No", "Yes"])
        senior_citizen = 1 if senior_label == "Yes" else 0
        partner = st.selectbox("Partner", options_for("Partner"))
        dependents = st.selectbox("Dependents", options_for("Dependents"))
        tenure = st.number_input(
            "Tenure (months)", min_value=0, max_value=120, value=12, step=1
        )

    with col2:
        st.subheader("Subscribed Services")
        phone_service = st.selectbox("Phone Service", options_for("PhoneService"))
        multiple_lines = st.selectbox("Multiple Lines", options_for("MultipleLines"))
        internet_service = st.selectbox(
            "Internet Service", options_for("InternetService")
        )
        online_security = st.selectbox("Online Security", options_for("OnlineSecurity"))
        online_backup = st.selectbox("Online Backup", options_for("OnlineBackup"))
        device_protection = st.selectbox(
            "Device Protection", options_for("DeviceProtection")
        )
        tech_support = st.selectbox("Tech Support", options_for("TechSupport"))
        streaming_tv = st.selectbox("Streaming TV", options_for("StreamingTV"))
        streaming_movies = st.selectbox(
            "Streaming Movies", options_for("StreamingMovies")
        )

    with col3:
        st.subheader("Account & Billing")
        contract = st.selectbox("Contract", options_for("Contract"))
        paperless_billing = st.selectbox(
            "Paperless Billing", options_for("PaperlessBilling")
        )
        payment_method = st.selectbox("Payment Method", options_for("PaymentMethod"))
        monthly_charges = st.number_input(
            "Monthly Charges ($)", min_value=0.0, max_value=500.0, value=70.0, step=0.5
        )
        total_charges = st.number_input(
            "Total Charges ($)",
            min_value=0.0,
            max_value=20000.0,
            value=float(round(tenure * monthly_charges, 2)),
            step=1.0,
            help="Leave as 0 if unknown; falls back to training mean if needed.",
        )

    submitted = st.form_submit_button("Predict Churn", type="primary")

if submitted:
    raw_input = {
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
        "TotalCharges": total_charges if total_charges > 0 else total_charges_mean,
    }

    encoded_row = {}
    for col in feature_columns:
        val = raw_input[col]
        if col in encoders:
            encoded_row[col] = encoders[col].transform([val])[0]
        else:
            encoded_row[col] = val

    input_df = pd.DataFrame([encoded_row], columns=feature_columns)

    pred_idx = model.predict(input_df)[0]
    pred_label = target_encoder.inverse_transform([pred_idx])[0]
    probs = model.predict_proba(input_df)[0]

    yes_idx = list(target_encoder.classes_).index("Yes")
    churn_prob = float(probs[yes_idx])

    st.divider()
    res_col1, res_col2 = st.columns(2)
    with res_col1:
        if pred_label == "Yes":
            st.error(f"Prediction: **Likely to Churn** ({churn_prob:.1%} probability)")
        else:
            st.success(
                f"Prediction: **Unlikely to Churn** ({churn_prob:.1%} churn probability)"
            )
    with res_col2:
        st.metric("Churn Probability", f"{churn_prob:.1%}")
        st.progress(churn_prob)
