import os
import joblib
import numpy as np
import streamlit as st

MODEL_PATH = os.path.join("artifacts", "model_bundle.joblib")

PRODUCT_IDEAS = {
    "Salaried Savers": "Tiered high-yield savings or auto-sweep Fixed Deposit linked to monthly salary credits.",
    "Daily-Spend Users": "Zero-balance digital account with UPI cashback, micro-savings round-ups, and instant budgeting.",
    "Cash-Heavy Users": "Savings account with higher free ATM withdrawal limits and branch-assisted cash deposit perks.",
}

st.set_page_config(page_title="Savings Behaviour Classifier", page_icon="🏦", layout="centered")
st.title("🏦 Cooperative Bank: Savings-Account Behaviour Tool")
st.write("Enter an account's monthly usage metrics to assign it to a behaviour group and check whether it fits the group closely.")

if not os.path.exists(MODEL_PATH):
    st.error("Model not found! Run `python train_model.py` in your terminal first.")
    st.stop()

bundle = joblib.load(MODEL_PATH)
scaler = bundle["scaler"]
kmeans = bundle["kmeans"]
cluster_names = bundle["cluster_names"]
threshold = bundle["distance_threshold"]

with st.form("account_form"):
    col1, col2 = st.columns(2)
    with col1:
        avg_balance = st.number_input("Average Balance (₹)", min_value=1000, max_value=500000, value=75000, step=1000)
        monthly_deposits = st.slider("Monthly Deposits", min_value=0, max_value=30, value=6)
        monthly_withdrawals = st.slider("Monthly Withdrawals", min_value=0, max_value=40, value=10)
    with col2:
        upi_transactions = st.slider("Monthly UPI Transactions", min_value=0, max_value=100, value=25)
        atm_visits = st.slider("Monthly ATM Visits", min_value=0, max_value=15, value=3)

    submitted = st.form_submit_button("Classify Account", type="primary")

if submitted:
    user_input = np.array([[
        avg_balance,
        monthly_deposits,
        monthly_withdrawals,
        upi_transactions,
        atm_visits,
    ]])

    scaled_input = scaler.transform(user_input)
    cluster_id = int(kmeans.predict(scaled_input)[0])
    centroid = kmeans.cluster_centers_[cluster_id]
    distance = float(np.linalg.norm(scaled_input - centroid))

    group_name = cluster_names[cluster_id]
    is_unusual = distance > threshold

    st.divider()
    st.subheader(f"Assigned Group: {group_name}")

    if is_unusual:
        st.warning("**Status: Unusual, review manually**")
        st.caption(f"Distance to group centre: {distance:.2f} (threshold: {threshold:.2f})")
    else:
        st.success("**Status: Looks usual**")
        st.caption(f"Distance to group centre: {distance:.2f} (threshold: {threshold:.2f})")
        st.info(f"**Suggested Product Fit:** {PRODUCT_IDEAS[group_name]}")

st.divider()
st.caption(
    "**Responsible Use Notice:** This model is trained on simulated data. "
    "An 'Unusual' flag means only that the account's usage pattern sits statistically far from the three main groups—"
    "it must **never** be interpreted as suspicious activity or fraud."
)
