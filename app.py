
import streamlit as st
import numpy as np
import pandas as pd
import tensorflow as tf
import joblib

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="FraudGuard | AI Detection",
    page_icon="💳",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ---------------- CUSTOM CSS ----------------

st.markdown("""
<style>

/* MAIN APPLICATION */
.stApp {
    background: #0b1729;
    color: #eaf2ff;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
    max-width: 1450px;
}

/* TOP HEADER */
[data-testid="stHeader"] {
    background: #0b1729;
}

/* SIDEBAR */
[data-testid="stSidebar"] {
    background: #101f34;
    border-right: 1px solid #263d59;
}

[data-testid="stSidebar"] p,
[data-testid="stSidebar"] h1,
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3 {
    color: #eaf2ff !important;
}

/* HEADINGS AND TEXT */
h1, h2, h3, h4 {
    color: #f1f6ff !important;
    font-weight: 700;
}

p, label, span {
    color: #d5e2f2;
}

/* HERO SECTION */
.hero {
    background: linear-gradient(120deg, #142d4c, #16466a);
    padding: 32px;
    border-radius: 18px;
    border: 1px solid #285477;
    margin-bottom: 28px;
    box-shadow: 0 8px 25px rgba(0,0,0,0.18);
}

.hero h1 {
    font-size: 34px;
    color: #ffffff !important;
    margin-bottom: 10px;
}

.hero p {
    color: #c5d9ed !important;
    font-size: 15px;
}

/* PERFORMANCE CARDS */
.metric-card {
    background: #14243a;
    border: 1px solid #2a4564;
    border-radius: 15px;
    padding: 22px;
    min-height: 115px;
    box-shadow: 0 5px 15px rgba(0,0,0,0.12);
}

.metric-label {
    color: #a9c0d9;
    font-size: 14px;
}

.metric-value {
    color: #ffffff;
    font-size: 28px;
    font-weight: 750;
    margin-top: 10px;
}

/* STREAMLIT METRICS */
[data-testid="stMetric"] {
    background: #14243a;
    border: 1px solid #2a4564;
    border-radius: 14px;
    padding: 17px;
}

[data-testid="stMetricLabel"] {
    color: #b8cce0 !important;
}

[data-testid="stMetricValue"] {
    color: #ffffff !important;
}

/* INPUT FIELDS */
[data-testid="stNumberInput"] input,
[data-testid="stTextInput"] input {
    background: #101f34 !important;
    color: #ffffff !important;
    border: 1px solid #355575 !important;
    border-radius: 8px !important;
}

[data-testid="stNumberInput"] button {
    background: #1b3552 !important;
    color: #ffffff !important;
    border-color: #355575 !important;
}

/* INPUT FOCUS */
[data-testid="stNumberInput"] input:focus,
[data-testid="stTextInput"] input:focus {
    border-color: #38a5ff !important;
    box-shadow: 0 0 0 1px #38a5ff !important;
}

/* INFO AND ALERT BOXES */
[data-testid="stAlert"] {
    background: #162c46 !important;
    border: 1px solid #355575 !important;
    border-radius: 10px;
}

[data-testid="stAlert"] p {
    color: #eaf2ff !important;
}

/* BUTTONS */
.stButton > button,
.stFormSubmitButton > button {
    background: linear-gradient(90deg, #087bc1, #159de5);
    color: #ffffff !important;
    border: none;
    border-radius: 10px;
    padding: 11px 20px;
    font-weight: 650;
    transition: 0.2s ease;
}

.stButton > button:hover,
.stFormSubmitButton > button:hover {
    background: linear-gradient(90deg, #0866a5, #087bc1);
    border: none;
    color: #ffffff !important;
    transform: translateY(-1px);
}

/* TABS */
button[data-baseweb="tab"] {
    color: #b8cce0 !important;
    font-weight: 600;
}

button[data-baseweb="tab"][aria-selected="true"] {
    color: #42b5ff !important;
}

/* DATAFRAME */
[data-testid="stDataFrame"] {
    border: 1px solid #29425f;
    border-radius: 10px;
    overflow: hidden;
}

/* SECTION CARDS */
.section-card {
    background: #14243a;
    border: 1px solid #29425f;
    padding: 24px;
    border-radius: 15px;
    margin-bottom: 18px;
}

/* DIVIDERS */
hr {
    border-color: #29425f !important;
}

/* FOOTER */
footer {
    visibility: hidden;
}

/* FORCE CONSISTENT THEME */
html, body, .stApp,
[data-testid="stAppViewContainer"],
[data-testid="stMain"],
[data-testid="stMainBlockContainer"] {
    background-color: #0b1729 !important;
    color: #eaf2ff !important;
}

/* TOP HEADER AND TOOLBAR */
header,
[data-testid="stHeader"],
[data-testid="stToolbar"],
.stAppHeader {
    background: #0b1729 !important;
}

/* INFO BOXES */
[data-testid="stAlert"],
[data-baseweb="notification"] {
    background: #162c46 !important;
    color: #ffffff !important;
}

/* ALL INPUT CONTAINERS */
[data-testid="stNumberInput"],
[data-testid="stTextInput"],
[data-baseweb="input"],
[data-baseweb="base-input"] {
    background: #101f34 !important;
    color: #ffffff !important;
}

/* INPUT TEXT */
input, textarea {
    background: #101f34 !important;
    color: #ffffff !important;
}

/* REMOVE WHITE CONTAINERS */
[data-testid="stVerticalBlock"],
[data-testid="stHorizontalBlock"] {
    background-color: transparent;
}


</style>
""", unsafe_allow_html=True)



# ---------------- LOAD MODEL FILES ----------------
@st.cache_resource
def load_files():
    model = tf.keras.models.load_model(
        "credit_card_fraud_model.keras"
    )
    scaler = joblib.load("scaler.pkl")

    with open("threshold.txt", "r") as file:
        threshold = float(file.read())

    return model, scaler, threshold


model, scaler, threshold = load_files()

feature_names = (
    ["Time"] +
    [f"V{i}" for i in range(1, 29)] +
    ["Amount"]
)


# ---------------- PREDICTION FUNCTION ----------------
def make_prediction(transaction):
    scaled = scaler.transform(transaction)
    probability = float(
        model.predict(scaled, verbose=0)[0][0]
    )
    prediction = int(probability >= threshold)

    return probability, prediction


# ---------------- SIDEBAR ----------------
with st.sidebar:
    st.markdown("## 💳 FraudGuard")
    st.caption("AI-Powered Transaction Security")
    st.divider()

    st.markdown("### Model Information")
    st.write("**Algorithm:** Artificial Neural Network")
    st.write("**Architecture:** 30 → 32 → 16 → 1")
    st.write("**Activation:** ReLU + Sigmoid")
    st.write(f"**Decision threshold:** {threshold:.4f}")

    st.divider()
    st.caption("Academic Project | Deep Learning")
    st.caption("Credit Card Fraud Detection")


# ---------------- HEADER ----------------
st.markdown("""
<div class="hero">
    <h1>💳 Credit Card Fraud Detection</h1>
    <p>
        Intelligent transaction monitoring powered by
        Artificial Neural Networks.
    </p>
</div>
""", unsafe_allow_html=True)


# ---------------- DASHBOARD METRICS ----------------
st.markdown("### 📊 Model Performance")

c1, c2, c3, c4 = st.columns(4)

metrics = [
    ("Accuracy", "99.94%"),
    ("Fraud Precision", "86.75%"),
    ("Fraud Recall", "75.79%"),
    ("ROC-AUC", "96.77%")
]

for col, (label, value) in zip([c1, c2, c3, c4], metrics):
    with col:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">{label}</div>
            <div class="metric-value">{value}</div>
        </div>
        """, unsafe_allow_html=True)

st.caption(
    "Evaluation results on the held-out test set using the "
    "validation-selected decision threshold."
)

st.divider()


# ---------------- MAIN TABS ----------------
tab1, tab2, tab3 = st.tabs([
    "🔍 Manual Prediction",
    "📊 Real Transaction Testing",
    "ℹ️ About Project"
])


# ---------------- TAB 1: MANUAL PREDICTION ----------------
with tab1:
    st.markdown("### Enter Transaction Details")
    st.info(
        "Enter the 30 model features. V1–V28 are anonymized "
        "PCA features from the original dataset."
    )

    with st.form("transaction_form"):
        values = []

        for i in range(0, 30, 3):
            cols = st.columns(3)

            for col, feature in zip(
                cols, feature_names[i:i+3]
            ):
                with col:
                    value = st.number_input(
                        feature,
                        value=0.0,
                        format="%.6f",
                        key=f"manual_{feature}"
                    )
                    values.append(value)

        submitted = st.form_submit_button(
            "🔎 Analyze Transaction"
        )

    if submitted:
        transaction = pd.DataFrame(
            [values], columns=feature_names
        )

        probability, prediction = make_prediction(transaction)

        st.divider()
        st.markdown("### Analysis Result")

        left, right = st.columns(2)

        with left:
            st.metric(
                "Fraud Probability",
                f"{probability * 100:.2f}%"
            )
            st.progress(min(max(probability, 0.0), 1.0))

        with right:
            if prediction == 1:
                st.error("⚠️ FRAUDULENT TRANSACTION")
                st.write("The model has flagged this transaction.")
            else:
                st.success("✅ LEGITIMATE TRANSACTION")
                st.write("The model has classified this transaction as legitimate.")

        st.caption(
            "This is an academic prediction prototype, not a "
            "real-world payment authorization system."
        )



with tab2:
    st.markdown("### 📊 Real Transaction Testing")

    st.write(
        "Test the ANN model using selected historical transactions "
        "from our sample dataset."
    )

    @st.cache_data
    def load_demo_data():
        return pd.read_csv("demo_transactions.csv")

    demo_df = load_demo_data()

    selected_index = st.selectbox(
        "Select a transaction:",
        demo_df.index,
        format_func=lambda x: f"Transaction {x + 1}"
    )

    selected_transaction = demo_df.iloc[[selected_index]]

    if st.button("🔎 Check Transaction", key="demo_predict"):

        actual_class = int(selected_transaction["Class"].iloc[0])

        features = selected_transaction[feature_names]

        probability, prediction = make_prediction(features)

        st.markdown("### Analysis Result")

        p1, p2 = st.columns(2)

        with p1:
            st.metric(
                "Fraud Probability",
                f"{probability * 100:.2f}%"
            )
            st.progress(min(max(probability, 0.0), 1.0))

        with p2:
            if prediction == 1:
                st.error("⚠️ FRAUDULENT TRANSACTION")
            else:
                st.success("✅ LEGITIMATE TRANSACTION")

            st.write(
                "Actual Class:",
                "Fraud" if actual_class == 1 else "Legitimate"
            )
            st.write("Predicted Class:", prediction)

        if actual_class == prediction:
            st.success("Prediction is correct!")
        else:
            st.warning("Prediction does not match actual class.")


# ---------------- TAB 3: ABOUT ----------------
with tab3:

    st.markdown("### About This Project")

    st.markdown("""
    <div class="section-card">
        <h3>🎯 Project Objective</h3>
        <p>
        To detect potentially fraudulent credit card transactions
        using an Artificial Neural Network trained on transaction data.
        </p>
    </div>

    <div class="section-card">
        <h3>🧠 Deep Learning Model</h3>
        <p>
        The ANN uses 30 input features, two hidden layers with
        ReLU activation, dropout regularization, and a sigmoid
        output layer for binary classification.
        </p>
    </div>

    <div class="section-card">
        <h3>⚙️ Technologies Used</h3>
        <p>
        Python • TensorFlow • Keras • Scikit-learn • Pandas •
        NumPy • Streamlit
        </p>
    </div>

    <div class="section-card">
        <h3>📌 Important Note</h3>
        <p>
        This application is developed for academic and educational
        purposes. Its predictions should not be treated as
        definitive real-world fraud decisions.
        </p>
    </div>
    """, unsafe_allow_html=True)


# ---------------- FOOTER ----------------
st.divider()
st.markdown(
    "<center style='color:#91a8c0'>"
    "Credit Card Fraud Detection System | Powered by ANN"
    "</center>",
    unsafe_allow_html=True
)
