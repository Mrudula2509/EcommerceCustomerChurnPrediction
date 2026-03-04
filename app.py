# ============================================================
# app.py — FINAL VERSION (RF + ANN + 20-feature rule engine)
# Includes:
# ✔ Full Safe + Risk signals for all features
# ✔ Hybrid ML + Rule-based overrides
# ✔ Stable SHAP explainability
# ✔ Clean final UI
# ============================================================

import streamlit as st
import pandas as pd
import numpy as np
from pathlib import Path
import joblib
import json
import matplotlib.pyplot as plt
import seaborn as sns
import shap
import os

# Keras Safe Loader
try:
    from tensorflow.keras.models import load_model
except:
    from keras.models import load_model


# =============================================
# PATH SETUP (correct always)
# =============================================
BASE = Path(__file__).resolve().parents[1]
MODEL_DIR = BASE / "models"

PREPROCESSOR_FILE = MODEL_DIR / "preprocessor.joblib"
RF_FILE = MODEL_DIR / "rf_model.joblib"
RF_SHAP_FILE = MODEL_DIR / "rf_shap_model.joblib"
ANN_FILE = MODEL_DIR / "ann_model.h5"
META_FILE = MODEL_DIR / "model_metadata.json"
SHAP_PNG = MODEL_DIR / "shap_summary.png"


# =============================================
# LOAD MODELS SAFELY
# =============================================
try:
    preprocessor = joblib.load(PREPROCESSOR_FILE)
except Exception as e:
    st.error(f"❌ Failed to load preprocessor: {e}")
    st.stop()

try:
    rf_model = joblib.load(RF_FILE)
except:
    rf_model = None
    st.warning("⚠ RF model not found.")

try:
    rf_shap_model = joblib.load(RF_SHAP_FILE)
except:
    rf_shap_model = None
    st.warning("⚠ SHAP RF model not found.")

try:
    ann_model = load_model(str(ANN_FILE))
except:
    ann_model = None
    st.warning("⚠ ANN model not found.")

try:
    with open(META_FILE, "r") as f:
        meta = json.load(f)
except:
    meta = {}



# =============================================
# STREAMLIT UI
# =============================================
st.set_page_config(page_title="Churn Prediction", layout="wide", page_icon="📊")

st.title("🛍️ E-commerce Customer Churn Prediction")
st.caption("RF + ANN Ensemble • Advanced Rule Engine • Explainable AI")

st.sidebar.title("⚙ Controls")
tab = st.sidebar.radio("Navigate", ["Predict", "Insights"])

threshold = st.sidebar.slider("Churn sensitivity", 0.05, 0.9, 0.3, 0.05)
use_rule_override = st.sidebar.checkbox("Enable rule engine", True)
rule_mode = st.sidebar.selectbox("Rule Mode", ["soft_boost", "hard_set"])
rule_force_value = st.sidebar.slider("Hard Override Min (%)", 50, 99, 85)



# =============================================
# Feature Engineering (MUST MATCH TRAINING)
# =============================================
def add_engineered(df):
    df = df.copy()
    df["InactivityScore"] = df["DaySinceLastOrder"] / (df["Tenure"] + 1)
    df["LoyaltyScore"] = df["OrderCount"] / (df["Tenure"] + 1)
    df["DiscountDependence"] = df["CouponUsed"] / (df["OrderCount"] + 1)
    df["Engagement"] = df["HourSpendOnApp"] * df["NumberOfDeviceRegistered"]
    return df



# ============================================================
# PREDICT TAB
# ============================================================
if tab == "Predict":

    st.subheader("📋 Enter Customer Details")

    c1, c2, c3 = st.columns(3)

    # COLUMN 1
    with c1:
        Tenure = st.number_input("Tenure (months)", 0, 360, 12)
        CityTier = st.selectbox("City Tier", [1, 2, 3])
        WarehouseToHome = st.number_input("Distance to Warehouse (km)", 0.0, 500.0, 12.0)
        HourSpendOnApp = st.slider("Hours spent on App", 0.0, 168.0, 5.0)
        NumberOfDeviceRegistered = st.number_input("Devices Registered", 1, 10, 2)

    # COLUMN 2
    with c2:
        SatisfactionScore = st.slider("Satisfaction Score (1–5)", 1, 5, 3)
        OrderAmountHikeFromlastYear = st.number_input("Order Hike (%)", 0.0, 1000.0, 10.0)
        CouponUsed = st.number_input("Coupons Used", 0, 500, 1)
        OrderCount = st.number_input("Orders per Year", 0, 500, 5)
        DaySinceLastOrder = st.number_input("Days Since Last Order", 0, 3650, 10)

    # COLUMN 3
    with c3:
        CashbackAmount = st.number_input("Cashback Amount", 0.0, 100000.0, 150.0)
        PreferredLoginDevice = st.selectbox("Login Device", ["Mobile Phone", "Phone", "Computer"])
        PreferredPaymentMode = st.selectbox("Payment Mode", ["Debit Card", "Credit Card", "UPI", "CC"])
        Gender = st.selectbox("Gender", ["Male", "Female", "Other"])
        PreferedOrderCat = st.selectbox("Order Category", ["Mobile", "Laptop & Accessory", "Fashion", "Grocery", "Other"])
        MaritalStatus = st.selectbox("Marital Status", ["Single", "Married", "Other"])
        Complain = st.selectbox("Complaint (0/1)", [0, 1])
        NumberOfAddress = st.number_input("Number of Addresses", 1, 20, 2)



    # INPUT DF
    X_input = pd.DataFrame([{
        "Tenure": Tenure, "CityTier": CityTier, "WarehouseToHome": WarehouseToHome,
        "HourSpendOnApp": HourSpendOnApp, "NumberOfDeviceRegistered": NumberOfDeviceRegistered,
        "SatisfactionScore": SatisfactionScore, "OrderAmountHikeFromlastYear": OrderAmountHikeFromlastYear,
        "CouponUsed": CouponUsed, "OrderCount": OrderCount, "DaySinceLastOrder": DaySinceLastOrder,
        "CashbackAmount": CashbackAmount, "PreferredLoginDevice": PreferredLoginDevice,
        "PreferredPaymentMode": PreferredPaymentMode, "Gender": Gender,
        "PreferedOrderCat": PreferedOrderCat, "MaritalStatus": MaritalStatus,
        "Complain": Complain, "NumberOfAddress": NumberOfAddress
    }])

    X_input = add_engineered(X_input)



    # ============================================================
    # PREDICT BUTTON
    # ============================================================
    if st.button("🔮 Predict Churn"):

        try:
            X_proc = preprocessor.transform(X_input)
        except Exception as e:
            st.error(f"❌ Preprocessing failed: {e}")
            st.stop()

        rf_prob = float(rf_model.predict_proba(X_proc)[0][1]) if rf_model else 0
        ann_prob = float(ann_model.predict(X_proc)[0][0]) if ann_model else 0

        ensemble_prob = (rf_prob + ann_prob) / 2.0



        # ============================================================
        # FULL RULE ENGINE (SAFE + RISK SIGNALS FOR ALL FEATURES)
        # ============================================================
        safe = 0
        risk = 0
        row = X_input.iloc[0]

        # SAFE SIGNALS
        if row.Tenure >= 12: safe += 1
        if row.CityTier == 1: safe += 1
        if row.SatisfactionScore >= 4: safe += 1
        if row.CashbackAmount >= 200: safe += 1
        if row.HourSpendOnApp >= 10: safe += 1
        if row.OrderCount >= 12: safe += 1
        if row.DaySinceLastOrder <= 20: safe += 1
        if row.Complain == 0: safe += 1
        if row.NumberOfAddress >= 3: safe += 1
        if row.PreferredPaymentMode in ["Debit Card", "Credit Card"]: safe += 1
        if row.PreferedOrderCat in ["Mobile", "Laptop & Accessory"]: safe += 1
        if row.Engagement >= 40: safe += 1
        if row.LoyaltyScore >= 1.0: safe += 1

        # RISK SIGNALS
        if row.Tenure <= 3: risk += 1
        if row.WarehouseToHome >= 30: risk += 1
        if row.SatisfactionScore <= 2: risk += 1
        if row.DaySinceLastOrder >= 45: risk += 1
        if row.CashbackAmount <= 100: risk += 1
        if row.OrderCount <= 2: risk += 1
        if row.Complain == 1: risk += 1
        if row.HourSpendOnApp <= 1: risk += 1
        if row.NumberOfDeviceRegistered == 1: risk += 1
        if row.InactivityScore >= 3: risk += 1
        if row.LoyaltyScore <= 0.2: risk += 1
        if row.DiscountDependence >= 1: risk += 1
        if row.Engagement <= 10: risk += 1



        # ========================================
        # APPLY FINAL RULE LOGIC
        # ========================================

        # VERY SAFE CUSTOMER
        if safe >= 8 and risk <= 2:
            ensemble_prob = min(ensemble_prob, 0.20)

        # VERY RISKY CUSTOMER
        if risk >= 6:
            ensemble_prob = max(ensemble_prob, 0.85)

        # Extra override (UI choice)
        if use_rule_override:
            if rule_mode == "hard_set":
                ensemble_prob = max(ensemble_prob, rule_force_value/100)
            else:
                ensemble_prob = min(0.999, ensemble_prob + (risk * 0.03))



        # FINAL LABEL
        label = "❌ Likely to Churn" if ensemble_prob >= threshold else "✅ Likely to Stay"

        # OUTPUT
        st.subheader("📌 Prediction Result")
        st.markdown(f"### {label}")
        st.write(f"RF: {rf_prob*100:.2f}%  |  ANN: {ann_prob*100:.2f}%  |  Final: {ensemble_prob*100:.2f}%")
        st.progress(ensemble_prob)



        # PIE CHART
        fig, ax = plt.subplots()
        ax.pie([1-ensemble_prob, ensemble_prob], labels=["Stay", "Churn"],
               autopct="%1.1f%%", colors=["#4CAF50", "#FF6F61"])
        st.pyplot(fig)



        # ========================================
        # SUGGESTIONS
        # ========================================
        st.subheader("🧭 Retention Suggestions")

        tips = []
        if row.SatisfactionScore <= 2:
            tips.append("Customer is unhappy — offer loyalty points or priority support.")
        if row.Complain == 1:
            tips.append("Complaint lodged — follow up immediately.")
        if row.DaySinceLastOrder > 30:
            tips.append("Customer inactive — send re-engagement offers.")
        if row.Tenure < 6:
            tips.append("New customer — improve onboarding experience.")
        if row.CashbackAmount < 100:
            tips.append("Increase cashback rewards.")
        if row.OrderCount <= 2:
            tips.append("Low purchase activity — offer personalized discounts.")

        if len(tips) == 0:
            st.success("Customer appears stable. Maintain regular engagement.")
        else:
            for t in tips:
                st.warning(f"• {t}")



# ============================================================
# INSIGHTS TAB
# ============================================================
else:
    st.header("📊 Model Metadata & Artifacts")
    st.json(meta)

    if SHAP_PNG.exists():
        st.image(str(SHAP_PNG), caption="Global Feature Importance (SHAP)")
    else:
        st.warning("SHAP summary not found")


st.markdown("---")
st.caption("E-commerce Churn Prediction • RF + ANN + Rule Engine")
