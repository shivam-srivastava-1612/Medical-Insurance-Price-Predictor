import streamlit as st
import numpy as np
import pandas as pd
import joblib

# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="HealthSecure | Insurance Predictor",
    page_icon="🏥",
    layout="wide"
)

# --------------------------------------------------
# LOAD MODEL AND SCALER
# --------------------------------------------------

@st.cache_resource
def load_models():
    model = joblib.load("best_model.pkl")
    scaler = joblib.load("scaler.pkl")
    return model, scaler

model_med, scaler_med = load_models()

# --------------------------------------------------
# CUSTOM CSS
# --------------------------------------------------

st.markdown("""
<style>

@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

.stApp {
    background: linear-gradient(135deg, #eff6ff, #ffffff, #eaf5ff);
    font-family: 'Inter', sans-serif;
}

#MainMenu, footer, header {
    visibility: hidden;
}

.navbar {
    background: linear-gradient(90deg, #0b1f45, #123b70);
    padding: 20px 30px;
    border-radius: 15px;
    color: white;
    margin-bottom: 30px;
}

.brand {
    font-size: 25px;
    font-weight: 800;
}

.brand span {
    color: #38bdf8;
}

.hero-title {
    font-size: 42px;
    font-weight: 800;
    color: #102b55;
    line-height: 1.2;
}

.hero-title span {
    color: #0875e1;
}

.hero-description {
    color: #64748b;
    font-size: 16px;
    line-height: 1.7;
}

.hero-badge {
    display: inline-block;
    background: #e0f2fe;
    color: #0369a1;
    padding: 8px 15px;
    border-radius: 30px;
    font-size: 12px;
    font-weight: 700;
    margin-bottom: 15px;
}

.section-title {
    font-size: 22px;
    font-weight: 700;
    color: #15345f;
    margin-bottom: 5px;
}

.section-subtitle {
    font-size: 13px;
    color: #718096;
    margin-bottom: 20px;
}

div[data-testid="stVerticalBlockBorderWrapper"] {
    background: white;
    border-radius: 18px;
    border: 1px solid #dbeafe;
    box-shadow: 0 5px 20px rgba(15, 50, 100, 0.06);
    padding: 10px;
}

label {
    color: #16345f !important;
    font-weight: 600 !important;
}

.stButton > button,
.stFormSubmitButton > button {
    background: linear-gradient(90deg, #0866d8, #1594f6);
    color: white;
    border: none;
    border-radius: 12px;
    padding: 12px 20px;
    font-weight: 700;
    font-size: 15px;
    width: 100%;
    transition: all 0.3s ease;
}

.stButton > button:hover,
.stFormSubmitButton > button:hover {
    background: linear-gradient(90deg, #0755b8, #0875e1);
    box-shadow: 0 5px 15px rgba(8, 102, 216, 0.25);
    transform: translateY(-2px);
}

.result-card {
    background: linear-gradient(135deg, #ecfdf5, #f0fdf4);
    border: 1px solid #bbf7d0;
    border-radius: 18px;
    padding: 28px 15px;
    text-align: center;
    margin-top: 10px;
}

.result-label {
    color: #166534;
    font-size: 16px;
    font-weight: 700;
}

.result-value {
    color: #047857;
    font-size: 40px;
    font-weight: 800;
    margin: 12px 0;
}

.result-note {
    color: #64748b;
    font-size: 13px;
}

.insight-card {
    background: #f0f7ff;
    border: 1px solid #dbeafe;
    border-radius: 14px;
    padding: 18px;
    margin-top: 15px;
}

.insight-title {
    color: #1d4ed8;
    font-size: 15px;
    font-weight: 700;
}

.insight-text {
    color: #64748b;
    font-size: 13px;
    margin-top: 8px;
    line-height: 1.6;
}

.footer {
    text-align: center;
    color: #64748b;
    font-size: 12px;
    padding: 25px;
    margin-top: 25px;
}

</style>
""", unsafe_allow_html=True)

# --------------------------------------------------
# NAVIGATION BAR
# --------------------------------------------------

st.markdown("""
<div class="navbar">
    <div class="brand">
        🏥 Health<span>Secure</span>
        &nbsp; | &nbsp;
        Your Health. Our Priority.
    </div>
</div>
""", unsafe_allow_html=True)

# --------------------------------------------------
# HERO SECTION
# --------------------------------------------------

hero_left, hero_right = st.columns([1.5, 1])

with hero_left:

    st.markdown("""
    <div class="hero-badge">
        ✦ SMART INSURANCE ESTIMATION
    </div>

    <div class="hero-title">
        Medical Insurance<br>
        <span>Cost Prediction</span>
    </div>

    <div class="hero-description">
        Estimate your medical insurance cost using
        advanced machine learning.<br>
        Enter your details to receive a personalized
        cost estimate.
    </div>
    """, unsafe_allow_html=True)

with hero_right:

    st.html("""
    <div style="
        background:linear-gradient(135deg,#dbeafe,#eff6ff);
        border-radius:20px;
        padding:25px;
        text-align:center;
        margin-top:20px;
    ">
        <div style="font-size:65px;">🩺</div>

        <div style="
            color:#123b70;
            font-size:19px;
            font-weight:700;
        ">
            Your Health Matters
        </div>

        <div style="
            color:#64748b;
            font-size:13px;
            margin-top:8px;
        ">
            Plan better. Live healthier.
        </div>
    </div>
    """)

# --------------------------------------------------
# MAIN CONTENT
# --------------------------------------------------

input_col, result_col = st.columns(
    [1.15, 0.85],
    gap="large"
)

# --------------------------------------------------
# INPUT FORM
# --------------------------------------------------

with input_col:

    with st.container(border=True):

        st.markdown("""
        <div class="section-title">
            👤 Enter Your Details
        </div>

        <div class="section-subtitle">
            Provide your personal information for cost estimation.
        </div>
        """, unsafe_allow_html=True)

        with st.form("insurance_prediction_form"):

            col1, col2 = st.columns(2)

            with col1:

                age = st.number_input(
                    "🎂 Age",
                    min_value=0,
                    max_value=100,
                    value=30
                )

                bmi = st.number_input(
                    "⚖️ BMI",
                    min_value=0.0,
                    max_value=100.0,
                    value=25.0,
                    step=0.1
                )

                smoker = st.selectbox(
                    "🚭 Smoking Status",
                    options=["no", "yes"],
                    format_func=lambda x: x.capitalize()
                )

            with col2:

                sex = st.selectbox(
                    "⚧ Sex",
                    options=["male", "female"],
                    format_func=lambda x: x.capitalize()
                )

                children = st.number_input(
                    "👨‍👩‍👧 Number of Children",
                    min_value=0,
                    max_value=10,
                    value=0
                )

                region = st.selectbox(
                    "📍 Region",
                    options=[
                        "northeast",
                        "northwest",
                        "southeast",
                        "southwest"
                    ],
                    format_func=lambda x: x.capitalize()
                )

            st.markdown("---")

            predict_button = st.form_submit_button(
                "✨ Predict Insurance Cost"
            )

# --------------------------------------------------
# PREDICTION LOGIC
# --------------------------------------------------

if predict_button:

    try:

        # Encode sex
        sex_encoded = 1 if sex == "male" else 0

        # Encode smoker
        smoker_encoded = 1 if smoker == "yes" else 0

        # Prepare numerical input
        numerical_input = pd.DataFrame({
            "age": [age],
            "bmi": [bmi]
        })

        # Scale age and BMI
        numerical_input_scaled = scaler_med.transform(
            numerical_input
        )

        age_scaled = numerical_input_scaled[0][0]
        bmi_scaled = numerical_input_scaled[0][1]

        # Encode region
        region_northwest = 1 if region == "northwest" else 0
        region_southeast = 1 if region == "southeast" else 0
        region_southwest = 1 if region == "southwest" else 0

        # Prepare model input
        medical_input = pd.DataFrame({

            "age_scaled": [age_scaled],
            "sex": [sex_encoded],
            "bmi_scaled": [bmi_scaled],
            "children": [children],
            "smoker": [smoker_encoded],
            "region_northwest": [region_northwest],
            "region_southeast": [region_southeast],
            "region_southwest": [region_southwest]

        })

        # Predict log charges
        prediction_log = model_med.predict(
            medical_input
        )

        # Convert log prediction to original charges
        prediction = np.expm1(prediction_log[0])

        # Store results
        st.session_state["prediction"] = prediction
        st.session_state["bmi"] = bmi

    except Exception as e:

        st.error(f"Prediction Error: {e}")

# --------------------------------------------------
# RESULT SECTION
# --------------------------------------------------

with result_col:

    with st.container(border=True):

        st.markdown("""
        <div class="section-title">
            📊 Prediction Results
        </div>

        <div class="section-subtitle">
            Your estimated medical insurance cost.
        </div>
        """, unsafe_allow_html=True)

        if "prediction" in st.session_state:

            prediction = st.session_state["prediction"]
            bmi = st.session_state["bmi"]

            # Result card
            st.html(f"""
            <div class="result-card">

                <div class="result-label">
                    ✓ Your Predicted Insurance Cost
                </div>

                <div class="result-value">
                    ${prediction:,.2f}
                </div>

                <div class="result-note">
                    Estimated annual insurance charges
                </div>

            </div>
            """)

            # BMI classification
            if bmi < 18.5:
                bmi_category = "Underweight"

            elif bmi < 25:
                bmi_category = "Normal Weight"

            elif bmi < 30:
                bmi_category = "Overweight"

            else:
                bmi_category = "Obesity Range"

            # BMI Insights
            st.html(f"""
            <div class="insight-card">

                <div class="insight-title">
                    ⚖️ BMI Insights
                </div>

                <div class="insight-text">
                    Your BMI is <b>{bmi:.1f}</b>.
                    Category: <b>{bmi_category}</b>.
                </div>

            </div>
            """)

            # ML Insights
            st.html("""
            <div class="insight-card">

                <div class="insight-title">
                    🤖 Machine Learning Insights
                </div>

                <div class="insight-text">
                    Your estimate is generated using a trained
                    Gradient Boosting Regression model.
                </div>

            </div>
            """)

        else:

            st.html("""
            <div style="
                background:#f0f7ff;
                border-radius:18px;
                padding:40px 20px;
                text-align:center;
            ">

                <div style="font-size:60px;">💙</div>

                <div style="
                    color:#123b70;
                    font-size:18px;
                    font-weight:700;
                    margin-top:15px;
                ">
                    Ready for Your Estimate?
                </div>

                <div style="
                    color:#64748b;
                    font-size:13px;
                    margin-top:10px;
                ">
                    Fill in your details and click
                    Predict Insurance Cost.
                </div>

            </div>
            """)

# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.html("""
<div class="footer">

    <hr>

    💙 Better Health Planning
    &nbsp; | &nbsp;
    🛡️ Financial Security
    &nbsp; | &nbsp;
    🌿 A Healthier Tomorrow

    <br><br>

    HealthSecure Medical Insurance Predictor

    <br>

    Machine Learning Project | For Educational Purposes

</div>
""")