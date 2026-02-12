import streamlit as st
import pandas as pd
import sys
import os
from datetime import datetime

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from src.utils import load_models, predict

# ---------------- CONFIG ----------------
st.set_page_config(page_title="Asthma Risk Monitoring System", layout="wide")

USERS_FILE = "data/users.csv"
LOG_FILE = "data/user_logs.csv"

# ---------------- SESSION STATE ----------------
if "logged_in" not in st.session_state:
    st.session_state.logged_in = False
if "user" not in st.session_state:
    st.session_state.user = None

# ---------------- USER MANAGEMENT ----------------
def load_users():
    if not os.path.exists(USERS_FILE):
        return pd.DataFrame(columns=["username", "password"])
    return pd.read_csv(USERS_FILE)

def save_user(username, password):
    users = load_users()
    users = pd.concat(
        [users, pd.DataFrame([[username, password]], columns=["username", "password"])],
        ignore_index=True
    )
    users.to_csv(USERS_FILE, index=False)

def authenticate(username, password):
    users = load_users()
    return ((users["username"] == username) & (users["password"] == password)).any()

def save_log(username, prediction, unstable_prob):
    log = {
        "username": username,
        "timestamp": datetime.now(),
        "prediction": prediction,
        "unstable_probability": unstable_prob
    }
    if os.path.exists(LOG_FILE):
        df = pd.read_csv(LOG_FILE)
        df = pd.concat([df, pd.DataFrame([log])], ignore_index=True)
    else:
        df = pd.DataFrame([log])
    df.to_csv(LOG_FILE, index=False)

# ---------------- LOGIN ----------------
with st.sidebar:
    st.header("User Authentication")
    mode = st.radio("Select", ["Login", "Register"])
    username = st.text_input("Username")
    password = st.text_input("Password", type="password")

    if mode == "Register":
        if st.button("Register"):
            if username in load_users()["username"].values:
                st.error("User already exists")
            else:
                save_user(username, password)
                st.success("Registration successful")

    if mode == "Login":
        if st.button("Login"):
            if authenticate(username, password):
                st.session_state.logged_in = True
                st.session_state.user = username
            else:
                st.error("Invalid credentials")

    if st.session_state.logged_in:
        st.success(f"Logged in as {st.session_state.user}")
        if st.button("Logout"):
            st.session_state.logged_in = False
            st.session_state.user = None
            st.experimental_rerun()

if not st.session_state.logged_in:
    st.stop()

# ---------------- LOAD MODELS ----------------
models = load_models()
full_feature_cols = models["full_feature_cols"]
selected_features = models["feature_cols"]

binary_features = [
    "ChestTightness", "FamilyHistoryAsthma", "Eczema", "Coughing",
    "PollenExposure", "ShortnessOfBreath", "ExerciseInduced",
    "GastroesophagealReflux", "Smoking"
]

# ---------------- CATEGORY MAPPINGS ----------------
education_map = {
    "1. No Formal Education": 0,
    "2. Primary School": 1,
    "3. Secondary School": 2,
    "4. Graduate": 3,
    "5. Postgraduate": 4
}

diet_map = {
    "1. Poor": 0,
    "2. Average": 1,
    "3. Good": 2,
    "4. Excellent": 3
}

ethnicity_map = {
    "Asian": 0,
    "African": 1,
    "Caucasian": 2,
    "Hispanic": 3,
    "Other": 4
}

# ---------------- TOP TABS ----------------
tab_prediction, tab_profile = st.tabs(["🩺 Prediction", "👤 Profile"])

# ======================================================
# PREDICTION TAB
# ======================================================
with tab_prediction:
    st.title("Asthma Risk Monitoring System")
    st.write(f"Welcome, **{st.session_state.user}** 👋")

    # -------- SINGLE GUIDELINES BLOCK --------
    with st.expander("📘 Data Entry Instructions & Feature Guidelines"):
        st.markdown("""
        ### 🔹 How to Enter Data
        - Select **Yes / No** for symptom-related questions  
        - Choose the **most appropriate category** for education and diet  
        - Enter numerical values carefully  

        ---

        ### 🫁 Clinical Guidelines
        **BMI**  
        - Safe: 18.5 – 24.9  
        - Risk: <18.5 or >30  

        **Lung Function (FVC)**  
        - Safe: ≥ 3.0  
        - Risk: < 2.5  

        **Critical Symptoms**
        - Chest Tightness  
        - Coughing  
        - Shortness of Breath  

        """)

    st.markdown("---")
    st.subheader("Daily Condition Entry")

    # -------- INPUT FORM (CARD STYLE) --------
    user_inputs = {}
    col1, col2 = st.columns(2)

    for i, feat in enumerate(selected_features):
        col = col1 if i % 2 == 0 else col2
        with col:
            if feat in binary_features:
                val = st.selectbox(feat, ["No", "Yes"])
                user_inputs[feat] = 1 if val == "Yes" else 0

            elif feat == "EducationLevel":
                choice = st.selectbox("Education Level", list(education_map.keys()))
                user_inputs[feat] = education_map[choice]

            elif feat == "DietQuality":
                choice = st.selectbox("Diet Quality", list(diet_map.keys()))
                user_inputs[feat] = diet_map[choice]

            elif feat == "Ethnicity":
                choice = st.selectbox("Ethnicity", list(ethnicity_map.keys()))
                user_inputs[feat] = ethnicity_map[choice]

            else:
                user_inputs[feat] = st.number_input(feat, min_value=0.0, step=0.1)

    if st.button("🔍 Predict"):
        full_input = {f: user_inputs.get(f, 0) for f in full_feature_cols}
        input_df = pd.DataFrame([full_input], columns=full_feature_cols)

        pred, probs = predict(models, input_df.iloc[0].to_dict())
        unstable_prob = probs.get("unstable", 0.0)

        save_log(st.session_state.user, pred, unstable_prob)

        if pred == "unstable":
            st.error(f"⚠ Condition: UNSTABLE (Probability: {unstable_prob:.2f})")
        else:
            st.success(f"✅ Condition: STABLE (Probability: {unstable_prob:.2f})")

# ======================================================
# PROFILE TAB
# ======================================================
with tab_profile:
    st.title("User Profile")

    if os.path.exists(LOG_FILE):
        logs = pd.read_csv(LOG_FILE)
        user_logs = logs[logs["username"] == st.session_state.user]

        if not user_logs.empty:
            user_logs["timestamp"] = pd.to_datetime(user_logs["timestamp"])
            user_logs = user_logs.sort_values("timestamp")

            st.subheader("Asthma Risk Trend")
            st.line_chart(user_logs.set_index("timestamp")["unstable_probability"])

            st.subheader("Prediction History")
            st.dataframe(user_logs)
        else:
            st.info("No prediction history available.")
    else:
        st.info("No logs found.")
