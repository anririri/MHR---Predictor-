import streamlit as st
import pandas as pd
import numpy as np
from sklearn.tree import DecisionTreeClassifier
from sklearn.preprocessing import LabelEncoder
import warnings
warnings.filterwarnings('ignore')

# ── PAGE CONFIG ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Mental Health Risk Predictor",
    page_icon="⬡",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# ── CSS ───────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Mono:wght@300;400;500&family=Syne:wght@600;700;800&family=DM+Sans:wght@300;400;500&display=swap');

/* ── Reset & Base ─────────────────────────────── */
*, *::before, *::after { box-sizing: border-box; margin: 0; padding: 0; }

html, body, .stApp, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
    background: #080b12 !important;
    color: #c8d6e5;
}

.block-container {
    padding: 2rem 2.5rem 3rem !important;
    max-width: 1200px !important;
}

/* ── Scanline texture overlay ─────────────────── */
.stApp::before {
    content: '';
    position: fixed;
    inset: 0;
    background: repeating-linear-gradient(
        0deg,
        transparent,
        transparent 2px,
        rgba(123, 140, 222, 0.012) 2px,
        rgba(123, 140, 222, 0.012) 4px
    );
    pointer-events: none;
    z-index: 0;
}

/* ── Top Bar ──────────────────────────────────── */
.topbar {
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 0 0 2rem 0;
    border-bottom: 1px solid #7b8cde22;
    margin-bottom: 2rem;
}
.topbar-logo {
    font-family: 'Syne', sans-serif;
    font-size: 1.5rem;
    font-weight: 800;
    letter-spacing: -0.02em;
    color: #ffffff;
}
.topbar-logo span {
    color: #7b8cde;
}
.topbar-badge {
    font-family: 'DM Mono', monospace;
    font-size: 0.7rem;
    color: #7b8cde;
    background: #7b8cde12;
    border: 1px solid #7b8cde30;
    border-radius: 4px;
    padding: 4px 10px;
    letter-spacing: 0.12em;
    text-transform: uppercase;
}
.topbar-status {
    display: flex;
    align-items: center;
    gap: 8px;
    font-family: 'DM Mono', monospace;
    font-size: 0.72rem;
    color: #5a7a8a;
    letter-spacing: 0.06em;
}
.status-dot {
    width: 7px;
    height: 7px;
    border-radius: 50%;
    background: #7b8cde;
    box-shadow: 0 0 6px #7b8cde;
    animation: pulse 2s ease-in-out infinite;
}
@keyframes pulse {
    0%, 100% { opacity: 1; }
    50% { opacity: 0.4; }
}

/* ── Section labels ───────────────────────────── */
.section-label {
    font-family: 'DM Mono', monospace;
    font-size: 0.68rem;
    letter-spacing: 0.18em;
    text-transform: uppercase;
    color: #7b8cde;
    margin-bottom: 1.2rem;
    display: flex;
    align-items: center;
    gap: 10px;
}
.section-label::after {
    content: '';
    flex: 1;
    height: 1px;
    background: linear-gradient(90deg, #7b8cde22, transparent);
}

/* ── Input panel ──────────────────────────────── */
.input-panel {
    background: #0d1520;
    border: 1px solid #1a2a3a;
    border-radius: 12px;
    padding: 1.8rem;
    position: relative;
    overflow: hidden;
}
.input-panel::before {
    content: '';
    position: absolute;
    top: 0; left: 0; right: 0;
    height: 2px;
    background: linear-gradient(90deg, transparent, #7b8cde, transparent);
    opacity: 0.6;
}

/* ── Streamlit widget theming ─────────────────── */
div[data-testid="stSelectbox"] label,
div[data-testid="stNumberInput"] label,
div[data-testid="stSlider"] label {
    font-family: 'DM Mono', monospace !important;
    font-size: 0.72rem !important;
    letter-spacing: 0.1em !important;
    text-transform: uppercase !important;
    color: #5a8a9a !important;
    font-weight: 400 !important;
    margin-bottom: 4px !important;
}

div[data-testid="stSelectbox"] > div > div {
    background: #0a1018 !important;
    border: 1px solid #1e3040 !important;
    border-radius: 6px !important;
    color: #c8d6e5 !important;
    font-family: 'DM Sans', sans-serif !important;
    font-size: 0.9rem !important;
}
div[data-testid="stSelectbox"] > div > div:focus-within {
    border-color: #7b8cde40 !important;
    box-shadow: 0 0 0 2px #7b8cde12 !important;
}

div[data-testid="stNumberInput"] input {
    background: #0a1018 !important;
    border: 1px solid #1e3040 !important;
    border-radius: 6px !important;
    color: #c8d6e5 !important;
    font-family: 'DM Mono', monospace !important;
    font-size: 1rem !important;
}
div[data-testid="stNumberInput"] input:focus {
    border-color: #7b8cde40 !important;
    box-shadow: 0 0 0 2px #7b8cde12 !important;
    outline: none !important;
}

/* Slider */
div[data-testid="stSlider"] > div > div > div > div {
    background: #7b8cde !important;
}
div[data-testid="stSlider"] > div > div > div {
    background: #1e3040 !important;
}

/* Slider value display */
div[data-testid="stSlider"] p {
    font-family: 'DM Mono', monospace !important;
    color: #7b8cde !important;
    font-size: 0.8rem !important;
}

/* ── Predict button ───────────────────────────── */
div[data-testid="stButton"] > button {
    background: transparent !important;
    color: #7b8cde !important;
    border: 1px solid #7b8cde !important;
    border-radius: 6px !important;
    padding: 0.7rem 2rem !important;
    font-family: 'DM Mono', monospace !important;
    font-size: 0.78rem !important;
    letter-spacing: 0.15em !important;
    text-transform: uppercase !important;
    width: 100% !important;
    transition: all 0.2s ease !important;
    margin-top: 0.5rem !important;
}
div[data-testid="stButton"] > button:hover {
    background: #7b8cde12 !important;
    box-shadow: 0 0 20px #7b8cde22 !important;
}

/* ── Result panel ─────────────────────────────── */
.result-panel {
    background: #0d1520;
    border: 1px solid #1a2a3a;
    border-radius: 12px;
    padding: 1.8rem;
    position: relative;
    overflow: hidden;
    height: 100%;
}
.result-panel::before {
    content: '';
    position: absolute;
    top: 0; left: 0; right: 0;
    height: 2px;
    background: linear-gradient(90deg, transparent, #7b8cde, transparent);
    opacity: 0.6;
}

/* ── Risk display ─────────────────────────────── */
.risk-display {
    border-radius: 10px;
    padding: 2rem;
    text-align: center;
    position: relative;
    margin-bottom: 1.5rem;
    overflow: hidden;
}
.risk-display-low {
    background: #0a0d1f;
    border: 1px solid #7b8cde40;
}
.risk-display-medium {
    background: #1a1200;
    border: 1px solid #f5c54240;
}
.risk-display-high {
    background: #1a0505;
    border: 1px solid #ff4c4c40;
}

.risk-label-text {
    font-family: 'DM Mono', monospace;
    font-size: 0.68rem;
    letter-spacing: 0.2em;
    text-transform: uppercase;
    margin-bottom: 0.6rem;
}
.risk-label-low    { color: #7b8cde; }
.risk-label-medium { color: #f5c542; }
.risk-label-high   { color: #ff4c4c; }

.risk-value {
    font-family: 'Syne', sans-serif;
    font-size: 3rem;
    font-weight: 800;
    letter-spacing: -0.02em;
    line-height: 1;
}
.risk-value-low    { color: #7b8cde; text-shadow: 0 0 30px #7b8cde50; }
.risk-value-medium { color: #f5c542; text-shadow: 0 0 30px #f5c54250; }
.risk-value-high   { color: #ff4c4c; text-shadow: 0 0 30px #ff4c4c50; }

/* ── Confidence meters ────────────────────────── */
.meter-row {
    display: flex;
    align-items: center;
    gap: 12px;
    margin-bottom: 0.9rem;
}
.meter-label {
    font-family: 'DM Mono', monospace;
    font-size: 0.7rem;
    letter-spacing: 0.1em;
    text-transform: uppercase;
    width: 56px;
    flex-shrink: 0;
}
.meter-label-low    { color: #7b8cde; }
.meter-label-medium { color: #f5c542; }
.meter-label-high   { color: #ff4c4c; }

.meter-track {
    flex: 1;
    height: 6px;
    background: #0a1520;
    border-radius: 999px;
    overflow: hidden;
    border: 1px solid #1a2a3a;
}
.meter-fill-low    { height: 100%; border-radius: 999px; background: linear-gradient(90deg, #7b8cde60, #7b8cde); }
.meter-fill-medium { height: 100%; border-radius: 999px; background: linear-gradient(90deg, #f5c54260, #f5c542); }
.meter-fill-high   { height: 100%; border-radius: 999px; background: linear-gradient(90deg, #ff4c4c60, #ff4c4c); }

.meter-pct {
    font-family: 'DM Mono', monospace;
    font-size: 0.7rem;
    width: 38px;
    text-align: right;
    flex-shrink: 0;
    color: #5a7a8a;
}

/* ── Advisory box ─────────────────────────────── */
.advisory {
    border-radius: 8px;
    padding: 1rem 1.2rem;
    margin-top: 1.2rem;
    font-size: 0.85rem;
    line-height: 1.6;
    font-family: 'DM Sans', sans-serif;
}
.advisory-low {
    background: #0a0d1f80;
    border-left: 3px solid #7b8cde;
    color: #8a9ae0;
}
.advisory-medium {
    background: #1a120080;
    border-left: 3px solid #f5c542;
    color: #c9a83a;
}
.advisory-high {
    background: #1a050580;
    border-left: 3px solid #ff4c4c;
    color: #d47070;
}

/* ── Empty state ──────────────────────────────── */
.empty-state {
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    height: 340px;
    gap: 1rem;
}
.empty-icon {
    width: 56px;
    height: 56px;
    border: 1px solid #1e3040;
    border-radius: 50%;
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 1.4rem;
}
.empty-text {
    font-family: 'DM Mono', monospace;
    font-size: 0.72rem;
    letter-spacing: 0.1em;
    text-transform: uppercase;
    color: #2a4a5a;
    text-align: center;
    line-height: 1.8;
}

/* ── Footer ───────────────────────────────────── */
.footer {
    font-family: 'DM Mono', monospace;
    font-size: 0.65rem;
    letter-spacing: 0.1em;
    color: #1e3040;
    text-align: center;
    padding-top: 2rem;
    border-top: 1px solid #7b8cde10;
    margin-top: 2.5rem;
}

/* Hide streamlit chrome */
#MainMenu, footer, header { visibility: hidden; }
div[data-testid="stToolbar"] { display: none; }
</style>
""", unsafe_allow_html=True)


# ── TRAIN MODEL ───────────────────────────────────────────────────────────────
@st.cache_resource
def train_model():
    df = pd.read_csv('mental_health_dataset.csv')
    df.drop(columns=['seeks_treatment', 'stress_level', 'depression_score',
                      'anxiety_score', 'social_support_score', 'productivity_score'],
            inplace=True)
    categorical_cols = ['gender', 'employment_status', 'work_environment', 'mental_health_history']
    df_encoded = pd.get_dummies(df[categorical_cols], drop_first=True)
    le = LabelEncoder()
    df['mhr_enc'] = le.fit_transform(df['mental_health_risk'])
    numerical_cols = ['age', 'sleep_hours', 'physical_activity_days']
    df_prep = pd.concat([df[numerical_cols], df_encoded, df['mhr_enc']], axis=1)
    X = df_prep.drop('mhr_enc', axis=1)
    y = df_prep['mhr_enc']
    model = DecisionTreeClassifier(random_state=42, class_weight='balanced')
    model.fit(X, y)
    return model, le, X.columns.tolist()

model, le, feature_cols = train_model()

ADVISORY = {
    'Low':    "Indicators suggest a low mental health risk profile. Maintain your current routines — regular sleep, physical activity, and social engagement are your strongest protective factors.",
    'Medium': "Indicators suggest a moderate risk profile. Consider speaking with a counselor or a trusted person. Focus on sleep consistency and increasing physical activity where possible.",
    'High':   "Indicators suggest an elevated risk profile. Please consider reaching out to a mental health professional. Early support can make a significant difference — you are not alone."
}

# ── TOP BAR ───────────────────────────────────────────────────────────────────
st.markdown("""
<div class="topbar">
    <div style="display:flex; align-items:center; gap:14px;">
        <div class="topbar-logo">MHR<span>Predictor</span></div>
        <div class="topbar-badge">v2.0 · DSS</div>
    </div>
    <div class="topbar-status">
        <div class="status-dot"></div>
        MODEL ACTIVE · DECISION TREE
    </div>
</div>
""", unsafe_allow_html=True)

# ── COLUMNS ───────────────────────────────────────────────────────────────────
col_left, col_gap, col_right = st.columns([5, 0.3, 5])

# ── LEFT: INPUT PANEL ─────────────────────────────────────────────────────────
with col_left:
    st.markdown('<div class="input-panel">', unsafe_allow_html=True)
    st.markdown('<div class="section-label">Patient Profile</div>', unsafe_allow_html=True)

    r1a, r1b = st.columns(2)
    with r1a:
        age = st.number_input("Age", min_value=18, max_value=65, value=25, step=1)
    with r1b:
        gender = st.selectbox("Gender", ["Male", "Female", "Non-binary", "Prefer not to say"])

    r2a, r2b = st.columns(2)
    with r2a:
        employment_status = st.selectbox("Employment Status",
                                         ["Employed", "Student", "Self-employed", "Unemployed"])
    with r2b:
        work_environment = st.selectbox("Work Environment", ["On-site", "Remote", "Hybrid"])

    mental_health_history = st.selectbox("Mental Health History", ["No", "Yes"])

    st.markdown('<div style="margin-top:1rem;"></div>', unsafe_allow_html=True)
    st.markdown('<div class="section-label">Lifestyle Metrics</div>', unsafe_allow_html=True)

    sleep_hours = st.slider("Avg. Sleep Hours / Night",
                            min_value=3.0, max_value=10.0, value=7.0, step=0.5,
                            format="%.1f hrs")

    physical_activity_days = st.slider("Physical Activity Days / Week",
                                       min_value=0, max_value=7, value=3,
                                       format="%d days")

    st.markdown('<div style="margin-top:1.2rem;"></div>', unsafe_allow_html=True)
    predict_btn = st.button("⬡  Run Risk Assessment")
    st.markdown('</div>', unsafe_allow_html=True)

# ── RIGHT: RESULT PANEL ───────────────────────────────────────────────────────
with col_right:
    st.markdown('<div class="result-panel">', unsafe_allow_html=True)
    st.markdown('<div class="section-label">Assessment Output</div>', unsafe_allow_html=True)

    if predict_btn:
        # Build feature vector
        input_dict = {col: 0 for col in feature_cols}
        input_dict['age'] = age
        input_dict['sleep_hours'] = sleep_hours
        input_dict['physical_activity_days'] = physical_activity_days

        for col, val in {'gender_Male': 'Male', 'gender_Non-binary': 'Non-binary',
                         'gender_Prefer not to say': 'Prefer not to say'}.items():
            if col in input_dict:
                input_dict[col] = 1 if gender == val else 0

        for col, val in {'employment_status_Self-employed': 'Self-employed',
                         'employment_status_Student': 'Student',
                         'employment_status_Unemployed': 'Unemployed'}.items():
            if col in input_dict:
                input_dict[col] = 1 if employment_status == val else 0

        for col, val in {'work_environment_On-site': 'On-site',
                         'work_environment_Remote': 'Remote'}.items():
            if col in input_dict:
                input_dict[col] = 1 if work_environment == val else 0

        if 'mental_health_history_Yes' in input_dict:
            input_dict['mental_health_history_Yes'] = 1 if mental_health_history == 'Yes' else 0

        input_df   = pd.DataFrame([input_dict])
        pred_enc   = model.predict(input_df)[0]
        pred_proba = model.predict_proba(input_df)[0]
        pred_label = le.inverse_transform([pred_enc])[0]
        classes    = le.classes_
        proba_dict = {c: p for c, p in zip(classes, pred_proba)}
        key        = pred_label.lower()

        # Risk display
        st.markdown(f"""
        <div class="risk-display risk-display-{key}">
            <div class="risk-label-text risk-label-{key}">Mental Health Risk Level</div>
            <div class="risk-value risk-value-{key}">{pred_label.upper()}</div>
        </div>
        """, unsafe_allow_html=True)

        # Confidence meters
        st.markdown('<div class="section-label" style="margin-top:0.2rem;">Confidence Distribution</div>',
                    unsafe_allow_html=True)

        for risk in ['Low', 'Medium', 'High']:
            pct = round(proba_dict.get(risk, 0) * 100, 1)
            k   = risk.lower()
            st.markdown(f"""
            <div class="meter-row">
                <span class="meter-label meter-label-{k}">{risk}</span>
                <div class="meter-track">
                    <div class="meter-fill-{k}" style="width:{pct}%"></div>
                </div>
                <span class="meter-pct">{pct}%</span>
            </div>
            """, unsafe_allow_html=True)

        # Advisory
        st.markdown(f'<div class="advisory advisory-{key}">{ADVISORY[pred_label]}</div>',
                    unsafe_allow_html=True)

    else:
        st.markdown("""
        <div class="empty-state">
            <div class="empty-icon">⬡</div>
            <div class="empty-text">
                AWAITING INPUT<br>
                COMPLETE PROFILE &amp; RUN ASSESSMENT
            </div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown('</div>', unsafe_allow_html=True)

# ── FOOTER ────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="footer">
    MENTAL HEALTH RISK PREDICTOR · ACADEMIC USE ONLY · NOT A SUBSTITUTE FOR PROFESSIONAL MEDICAL ADVICE
</div>
""", unsafe_allow_html=True)
