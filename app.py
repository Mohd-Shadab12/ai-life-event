import streamlit as st
import pandas as pd
import joblib

# ================= LOAD MODEL =================
model = joblib.load("burnout_model.pkl")
scaler = joblib.load("scaler.pkl")

st.set_page_config(page_title="AI Life Event Predictor", layout="centered")

st.title("🧠 AI-Powered Life Event Predictor")
st.write("Predict your **Burnout Risk** using lifestyle data")

# ================= USER INPUT =================
st.subheader("Enter Last 14–28 Days Summary")

avg_sleep_14d = st.slider("Avg Sleep (14 days)", 3.0, 9.0, 6.0)
avg_sleep_28d = st.slider("Avg Sleep (28 days)", 3.0, 9.0, 6.5)

avg_stress_14d = st.slider("Avg Stress (14 days)", 1.0, 5.0, 3.0)
avg_stress_28d = st.slider("Avg Stress (28 days)", 1.0, 5.0, 3.2)

avg_steps_14d = st.slider("Avg Steps (14 days – log)", 6.0, 10.0, 8.5)
avg_steps_28d = st.slider("Avg Steps (28 days – log)", 6.0, 10.0, 8.7)

weekly_calorie_balance = st.number_input(
    "Weekly Calorie Balance (In - Out)", -3000, 3000, -500
)

sleep_debt = st.slider("Sleep Debt (hrs)", -2.0, 5.0, 1.5)

# ================= PREDICTION =================
if st.button("Predict Burnout Risk"):

    X = pd.DataFrame([[
        avg_sleep_14d, avg_sleep_28d,
        avg_stress_14d, avg_stress_28d,
        avg_steps_14d, avg_steps_28d,
        weekly_calorie_balance,
        sleep_debt
    ]], columns=[
        'avg_sleep_14d', 'avg_sleep_28d',
        'avg_stress_14d', 'avg_stress_28d',
        'avg_steps_14d', 'avg_steps_28d',
        'weekly_calorie_balance',
        'sleep_debt'
    ])

    X_scaled = scaler.transform(X)
    risk_prob = model.predict_proba(X_scaled)[0][1]

    st.subheader("📊 Burnout Risk Score")
    st.metric(label="Burnout Risk",
        value=f"{risk_prob*100:.1f} %")

    # ================= TOP REASONS =================
    reasons = []
    if avg_sleep_14d < 5:
        reasons.append("😴 Low sleep duration")
    if avg_stress_14d > 3:
        reasons.append("😟 High stress levels")
    if weekly_calorie_balance < -1000:
        reasons.append("🍽️ High calorie deficit")

    st.subheader("🔍 Top Reasons")
    if reasons:
        for r in reasons:
            st.write(r)
    else:
        st.write("✅ No major risk factors detected")

    # ================= SUGGESTIONS =================
    st.subheader("🛠️ Personalized Suggestions")

    suggestions = []

    # Rule 1: High Burnout Risk
    if risk_prob > 0.7:
        suggestions.append(
        "😴 **Sleep & Recovery:** Sleep 7–8 hrs daily, take a 20 min walk, and reduce late-night screen time."
    )

    # Rule 2: High Calorie Deficit
    if weekly_calorie_balance < -1000:
        suggestions.append(
    "🍽️ **Nutrition:** Eat more protein, avoid skipping meals, and maintain balanced nutrition."
    )

    # Rule 3: High Stress
    if avg_stress_14d > 3:
        suggestions.append(
    "🧘 **Stress Management:** Try meditation, take short breaks during work, and ensure proper weekend rest."
    )

    # Display suggestions
    if suggestions:
        for s in suggestions:
            st.write(s)
    else:
        st.success("✅ No major burnout indicators detected. Keep maintaining your healthy routine.")
