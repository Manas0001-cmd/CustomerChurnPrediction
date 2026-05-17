"""
streamlit_app.py — Customer Churn Prediction Dashboard
Run: streamlit run app/streamlit_app.py
"""

import os, sys, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../src"))

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
import joblib

from predict import predict_customer, get_retention_suggestions

# ── Page Config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Churn Sentinel",
    page_icon="📡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ───────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;600&family=IBM+Plex+Sans:wght@300;400;600&display=swap');

html, body, [class*="css"] {
    font-family: 'IBM Plex Sans', sans-serif;
}
.stApp {
    background: #0d1117;
    color: #e6edf3;
}
h1, h2, h3 { font-family: 'IBM Plex Mono', monospace; }

.metric-card {
    background: #161b22;
    border: 1px solid #30363d;
    border-radius: 10px;
    padding: 20px;
    text-align: center;
    margin-bottom: 10px;
}
.metric-card .value {
    font-size: 2.2rem;
    font-weight: 600;
    font-family: 'IBM Plex Mono', monospace;
}
.metric-card .label {
    font-size: 0.75rem;
    color: #8b949e;
    text-transform: uppercase;
    letter-spacing: 1px;
}
.risk-high   { color: #f85149; }
.risk-medium { color: #e3b341; }
.risk-low    { color: #3fb950; }

.tip-card {
    background: #161b22;
    border-left: 3px solid #388bfd;
    border-radius: 4px;
    padding: 12px 16px;
    margin: 6px 0;
    font-size: 0.9rem;
}
.verdict-churn {
    background: linear-gradient(135deg, #3d0000, #1a0000);
    border: 1px solid #f85149;
    border-radius: 12px;
    padding: 24px;
    text-align: center;
}
.verdict-stay {
    background: linear-gradient(135deg, #003820, #001a0d);
    border: 1px solid #3fb950;
    border-radius: 12px;
    padding: 24px;
    text-align: center;
}
.section-header {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.7rem;
    color: #8b949e;
    text-transform: uppercase;
    letter-spacing: 2px;
    border-bottom: 1px solid #21262d;
    padding-bottom: 6px;
    margin: 20px 0 14px 0;
}
</style>
""", unsafe_allow_html=True)


# ── Load Artifacts ────────────────────────────────────────────────────────────
MODELS_DIR = os.path.join(os.path.dirname(__file__), "../models")

@st.cache_resource
def load_model_artifacts():
    try:
        model    = joblib.load(os.path.join(MODELS_DIR, "best_model.pkl"))
        encoders = joblib.load(os.path.join(MODELS_DIR, "label_encoders.pkl"))
        scaler   = joblib.load(os.path.join(MODELS_DIR, "scaler.pkl"))
        features = joblib.load(os.path.join(MODELS_DIR, "feature_names.pkl"))
        return model, encoders, scaler, features, True
    except Exception as e:
        return None, None, None, None, False


model, encoders, scaler, feature_names, model_loaded = load_model_artifacts()


# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 📡 CHURN SENTINEL")
    st.markdown("<span style='color:#8b949e;font-size:0.8rem'>Telco Customer Intelligence</span>", unsafe_allow_html=True)
    st.markdown("---")

    st.markdown('<div class="section-header">Account Details</div>', unsafe_allow_html=True)
    gender          = st.selectbox("Gender",          ["Male", "Female"])
    senior_citizen  = st.selectbox("Senior Citizen",  ["No", "Yes"])
    partner         = st.selectbox("Partner",          ["No", "Yes"])
    dependents      = st.selectbox("Dependents",       ["No", "Yes"])
    tenure          = st.slider("Tenure (months)", 0, 72, 12)

    st.markdown('<div class="section-header">Services</div>', unsafe_allow_html=True)
    phone_service   = st.selectbox("Phone Service",   ["Yes", "No"])
    multiple_lines  = st.selectbox("Multiple Lines",  ["No", "Yes", "No phone service"])
    internet        = st.selectbox("Internet Service", ["Fiber optic", "DSL", "No"])
    online_security = st.selectbox("Online Security", ["No", "Yes", "No internet service"])
    online_backup   = st.selectbox("Online Backup",   ["No", "Yes", "No internet service"])
    device_prot     = st.selectbox("Device Protection",["No", "Yes", "No internet service"])
    tech_support    = st.selectbox("Tech Support",    ["No", "Yes", "No internet service"])
    streaming_tv    = st.selectbox("Streaming TV",    ["No", "Yes", "No internet service"])
    streaming_movies= st.selectbox("Streaming Movies",["No", "Yes", "No internet service"])

    st.markdown('<div class="section-header">Billing</div>', unsafe_allow_html=True)
    contract        = st.selectbox("Contract",        ["Month-to-month", "One year", "Two year"])
    paperless       = st.selectbox("Paperless Billing",["Yes", "No"])
    payment         = st.selectbox("Payment Method",  [
        "Electronic check", "Mailed check",
        "Bank transfer (automatic)", "Credit card (automatic)"
    ])
    monthly_charges = st.slider("Monthly Charges ($)", 18.0, 120.0, 70.0, 0.5)
    total_charges   = st.number_input("Total Charges ($)",
                                      min_value=0.0,
                                      value=float(monthly_charges * tenure),
                                      step=10.0)

    predict_btn = st.button("⚡ PREDICT CHURN", use_container_width=True,
                            type="primary")


# ── Main Area ─────────────────────────────────────────────────────────────────
st.markdown("# 📡 Customer Churn Prediction")
st.markdown("<p style='color:#8b949e'>Real-time churn risk intelligence powered by ensemble ML</p>", unsafe_allow_html=True)

if not model_loaded:
    st.error("⚠️ Model artifacts not found. Run `python src/train.py` first.")
    st.stop()

# Build customer dict
customer = {
    "gender": gender, "SeniorCitizen": 1 if senior_citizen == "Yes" else 0,
    "Partner": partner, "Dependents": dependents, "tenure": tenure,
    "PhoneService": phone_service, "MultipleLines": multiple_lines,
    "InternetService": internet, "OnlineSecurity": online_security,
    "OnlineBackup": online_backup, "DeviceProtection": device_prot,
    "TechSupport": tech_support, "StreamingTV": streaming_tv,
    "StreamingMovies": streaming_movies, "Contract": contract,
    "PaperlessBilling": paperless, "PaymentMethod": payment,
    "MonthlyCharges": monthly_charges, "TotalCharges": total_charges,
}

# Default: auto-predict on load
if predict_btn or True:
    try:
        result = predict_customer(customer)
        prob_val = float(result["churn_prob"].replace("%", "")) / 100

        # ── KPI Row ──────────────────────────────────────────────────────────
        col1, col2, col3, col4 = st.columns(4)

        risk_color = ("#f85149" if prob_val >= 0.7
                      else "#e3b341" if prob_val >= 0.4
                      else "#3fb950")
        risk_label = ("HIGH" if prob_val >= 0.7
                       else "MEDIUM" if prob_val >= 0.4
                       else "LOW")

        with col1:
            st.markdown(f"""
            <div class="metric-card">
                <div class="value" style="color:{risk_color}">{result['prediction']}</div>
                <div class="label">Verdict</div>
            </div>""", unsafe_allow_html=True)
        with col2:
            st.markdown(f"""
            <div class="metric-card">
                <div class="value" style="color:{risk_color}">{result['churn_prob']}</div>
                <div class="label">Churn Probability</div>
            </div>""", unsafe_allow_html=True)
        with col3:
            st.markdown(f"""
            <div class="metric-card">
                <div class="value" style="color:{risk_color}">{risk_label}</div>
                <div class="label">Risk Level</div>
            </div>""", unsafe_allow_html=True)
        with col4:
            st.markdown(f"""
            <div class="metric-card">
                <div class="value" style="color:#8b949e">{tenure}mo</div>
                <div class="label">Customer Tenure</div>
            </div>""", unsafe_allow_html=True)

        # ── Main Columns ──────────────────────────────────────────────────────
        left, right = st.columns([1.2, 1])

        with left:
            # Gauge Chart
            st.markdown('<div class="section-header">Risk Meter</div>',
                        unsafe_allow_html=True)

            fig_gauge = go.Figure(go.Indicator(
                mode="gauge+number+delta",
                value=prob_val * 100,
                number={"suffix": "%", "font": {"size": 36, "color": "#e6edf3",
                                                "family": "IBM Plex Mono"}},
                delta={"reference": 50, "increasing": {"color": "#f85149"},
                       "decreasing": {"color": "#3fb950"}},
                gauge={
                    "axis": {"range": [0, 100], "tickcolor": "#8b949e",
                             "tickfont": {"color": "#8b949e"}},
                    "bar": {"color": risk_color, "thickness": 0.3},
                    "bgcolor": "#161b22",
                    "bordercolor": "#30363d",
                    "steps": [
                        {"range": [0, 40],  "color": "#0d3320"},
                        {"range": [40, 70], "color": "#2d2600"},
                        {"range": [70, 100],"color": "#3d0000"},
                    ],
                    "threshold": {
                        "line": {"color": "#ffffff", "width": 3},
                        "thickness": 0.75, "value": 50,
                    },
                },
            ))
            fig_gauge.update_layout(
                height=280,
                paper_bgcolor="#0d1117", plot_bgcolor="#0d1117",
                margin=dict(l=30, r=30, t=10, b=10),
                font={"color": "#e6edf3"},
            )
            st.plotly_chart(fig_gauge, use_container_width=True)

            # Probability bar breakdown
            st.markdown('<div class="section-header">Probability Breakdown</div>',
                        unsafe_allow_html=True)
            fig_bar = go.Figure()
            fig_bar.add_trace(go.Bar(
                x=["Stay", "Churn"],
                y=[1 - prob_val, prob_val],
                marker_color=["#3fb950", "#f85149"],
                text=[f"{(1-prob_val):.1%}", f"{prob_val:.1%}"],
                textposition="outside",
                textfont={"color": "#e6edf3", "family": "IBM Plex Mono"},
            ))
            fig_bar.update_layout(
                height=200,
                paper_bgcolor="#0d1117", plot_bgcolor="#161b22",
                margin=dict(l=10, r=10, t=10, b=10),
                xaxis={"color": "#8b949e", "gridcolor": "#21262d"},
                yaxis={"color": "#8b949e", "gridcolor": "#21262d",
                       "range": [0, 1.15], "tickformat": ".0%"},
                showlegend=False,
                bargap=0.4,
            )
            st.plotly_chart(fig_bar, use_container_width=True)

        with right:
            # Verdict Card
            verdict_class = "verdict-churn" if result["prediction"] == "CHURN" else "verdict-stay"
            verdict_icon  = "🔴" if result["prediction"] == "CHURN" else "🟢"
            st.markdown(f"""
            <div class="{verdict_class}">
                <div style="font-size:3rem">{verdict_icon}</div>
                <div style="font-family:'IBM Plex Mono',monospace;font-size:1.6rem;
                            font-weight:600;color:{risk_color}">
                    {result['prediction']}
                </div>
                <div style="font-size:0.85rem;color:#8b949e;margin-top:6px">
                    {result['churn_prob']} probability · {risk_label} risk
                </div>
            </div>""", unsafe_allow_html=True)

            # Retention Tips
            st.markdown('<div class="section-header">Retention Recommendations</div>',
                        unsafe_allow_html=True)
            for tip in result["suggestions"]:
                st.markdown(f'<div class="tip-card">{tip}</div>',
                            unsafe_allow_html=True)

        # ── Feature Profile ───────────────────────────────────────────────────
        st.markdown('<div class="section-header">Customer Profile</div>',
                    unsafe_allow_html=True)
        c1, c2, c3 = st.columns(3)

        service_count = sum([
            online_security == "Yes", online_backup == "Yes",
            device_prot == "Yes", tech_support == "Yes",
            streaming_tv == "Yes", streaming_movies == "Yes"
        ])

        with c1:
            profile_data = {
                "Contract":    contract,
                "Internet":    internet,
                "Tenure":      f"{tenure} months",
                "Partner":     partner,
                "Dependents":  dependents,
            }
            for k, v in profile_data.items():
                st.markdown(
                    f"<span style='color:#8b949e;font-size:0.8rem'>{k}</span> "
                    f"<span style='float:right;font-family:IBM Plex Mono;font-size:0.85rem'>{v}</span>",
                    unsafe_allow_html=True
                )

        with c2:
            billing_data = {
                "Monthly":     f"${monthly_charges:.2f}",
                "Total":       f"${total_charges:.2f}",
                "Payment":     payment.split(" ")[0],
                "Paperless":   paperless,
                "Senior":      senior_citizen,
            }
            for k, v in billing_data.items():
                st.markdown(
                    f"<span style='color:#8b949e;font-size:0.8rem'>{k}</span> "
                    f"<span style='float:right;font-family:IBM Plex Mono;font-size:0.85rem'>{v}</span>",
                    unsafe_allow_html=True
                )

        with c3:
            # Radar chart: service adoption
            cats = ["Security", "Backup", "Protection", "TechSupport", "StreamTV", "StreamMovies"]
            vals = [
                int(online_security == "Yes"), int(online_backup == "Yes"),
                int(device_prot == "Yes"),     int(tech_support == "Yes"),
                int(streaming_tv == "Yes"),     int(streaming_movies == "Yes"),
            ]
            fig_radar = go.Figure(go.Scatterpolar(
                r=vals + [vals[0]],
                theta=cats + [cats[0]],
                fill="toself",
                fillcolor="rgba(56,139,253,0.2)",
                line={"color": "#388bfd"},
            ))
            fig_radar.update_layout(
                polar=dict(
                    radialaxis=dict(visible=False, range=[0, 1]),
                    bgcolor="#161b22",
                    angularaxis=dict(color="#8b949e", gridcolor="#21262d"),
                ),
                paper_bgcolor="#0d1117",
                height=200,
                margin=dict(l=20, r=20, t=20, b=20),
                showlegend=False,
            )
            st.plotly_chart(fig_radar, use_container_width=True)

    except FileNotFoundError:
        st.warning("⚠️  Model not trained yet.")
        st.code("python src/train.py", language="bash")
    except Exception as e:
        st.error(f"Prediction error: {e}")
        st.exception(e)

# ── Footer ────────────────────────────────────────────────────────────────────
st.markdown("---")
st.markdown(
    "<p style='text-align:center;color:#30363d;font-size:0.75rem'>"
    "Churn Sentinel · IBM Telco Dataset · Built with Scikit-learn, XGBoost, LightGBM, Streamlit"
    "</p>",
    unsafe_allow_html=True
)
