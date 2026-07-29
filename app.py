import os
import json
import math
import random
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# ==========================================================
# 1. PAGE CONFIGURATION & STYLING
# ==========================================================
st.set_page_config(
    page_title="Credit Card Fraud Detection & Risk Analytics",
    page_icon="💳",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for Modern Dark Glassmorphic Aesthetic
st.markdown("""
<style>
    /* Main container background */
    .stApp {
        background-color: #0e1117;
        color: #e0e6ed;
    }
    
    /* Header Container */
    .header-banner {
        background: linear-gradient(135deg, #1e2640 0%, #0f172a 100%);
        border: 1px solid #334155;
        border-radius: 16px;
        padding: 24px 32px;
        margin-bottom: 24px;
        box-shadow: 0 10px 25px -5px rgba(0, 0, 0, 0.4);
    }
    .header-title {
        color: #38bdf8;
        font-size: 2.2rem;
        font-weight: 700;
        margin: 0;
    }
    .header-subtitle {
        color: #94a3b8;
        font-size: 1.05rem;
        margin-top: 8px;
    }

    /* Metric Cards */
    .metric-card {
        background: #1e293b;
        border: 1px solid #334155;
        border-radius: 12px;
        padding: 20px;
        text-align: center;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.2);
        transition: transform 0.2s ease-in-out;
    }
    .metric-card:hover {
        transform: translateY(-2px);
        border-color: #38bdf8;
    }
    .metric-title {
        color: #94a3b8;
        font-size: 0.85rem;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        font-weight: 600;
    }
    .metric-value {
        color: #f8fafc;
        font-size: 1.8rem;
        font-weight: 700;
        margin-top: 6px;
    }

    /* Risk Badges */
    .badge-low {
        background-color: rgba(34, 197, 94, 0.15);
        color: #4ade80;
        border: 1px solid #22c55e;
        padding: 8px 16px;
        border-radius: 20px;
        font-weight: 700;
        font-size: 1.1rem;
        display: inline-block;
    }
    .badge-medium {
        background-color: rgba(234, 179, 8, 0.15);
        color: #facc15;
        border: 1px solid #eab308;
        padding: 8px 16px;
        border-radius: 20px;
        font-weight: 700;
        font-size: 1.1rem;
        display: inline-block;
    }
    .badge-high {
        background-color: rgba(239, 68, 68, 0.15);
        color: #f87171;
        border: 1px solid #ef4444;
        padding: 8px 16px;
        border-radius: 20px;
        font-weight: 700;
        font-size: 1.1rem;
        display: inline-block;
    }

    /* Factor boxes */
    .factor-box {
        background-color: #0f172a;
        border-left: 4px solid #f43f5e;
        padding: 12px 16px;
        margin-bottom: 8px;
        border-radius: 4px;
        color: #cbd5e1;
    }

    /* Streamlit tabs */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
    }
    .stTabs [data-baseweb="tab"] {
        background-color: #1e293b;
        border-radius: 8px;
        padding: 10px 20px;
        color: #94a3b8;
    }
    .stTabs [aria-selected="true"] {
        background-color: #0284c7 !important;
        color: #ffffff !important;
    }
</style>
""", unsafe_allow_html=True)


# ==========================================================
# 2. DATA LOADING & PATH RESOLUTION (ROBUST FOR ANY LOCATION)
# ==========================================================
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
if os.path.exists(os.path.join(CURRENT_DIR, "data")):
    PROJECT_ROOT = CURRENT_DIR
else:
    PROJECT_ROOT = os.path.dirname(os.path.dirname(CURRENT_DIR))

DATA_DIR = os.path.join(PROJECT_ROOT, "data")
CSV_PATH = os.path.join(DATA_DIR, "credit_card_fraud_10k.csv")
SUMMARY_PATH = os.path.join(DATA_DIR, "summary.json")
METRICS_PATH = os.path.join(DATA_DIR, "metrics.json")

@st.cache_data
def load_dataset():
    possible_paths = [
        CSV_PATH,
        os.path.join(CURRENT_DIR, "data", "credit_card_fraud_10k.csv"),
        os.path.join(PROJECT_ROOT, "data", "credit_card_fraud_10k.csv"),
        os.path.join(os.getcwd(), "data", "credit_card_fraud_10k.csv"),
        "data/credit_card_fraud_10k.csv",
        "credit_card_fraud_10k.csv"
    ]
    
    for path in possible_paths:
        if os.path.exists(path):
            return pd.read_csv(path)
            
    # Fallback dataset generator if CSV is missing (10,000 records)
    np.random.seed(42)
    n = 10000
    df = pd.DataFrame({
        "transaction_id": range(100001, 100001 + n),
        "amount": np.random.exponential(scale=150, size=n).round(2) + 10,
        "transaction_hour": np.random.randint(0, 24, size=n),
        "merchant_category": np.random.choice(["Clothing", "Electronics", "Food", "Grocery", "Travel"], size=n),
        "foreign_transaction": np.random.choice([0, 1], size=n, p=[0.9, 0.1]),
        "location_mismatch": np.random.choice([0, 1], size=n, p=[0.92, 0.08]),
        "device_trust_score": np.random.randint(20, 100, size=n),
        "velocity_last_24h": np.random.poisson(lam=1.5, size=n) + 1,
        "cardholder_age": np.random.randint(18, 75, size=n),
        "is_fraud": np.random.choice([0, 1], size=n, p=[0.985, 0.015])
    })
    return df

@st.cache_data
def load_summary():
    if os.path.exists(SUMMARY_PATH):
        with open(SUMMARY_PATH, 'r') as f:
            return json.load(f)
    return None

@st.cache_data
def load_metrics():
    if os.path.exists(METRICS_PATH):
        with open(METRICS_PATH, 'r') as f:
            return json.load(f)
    return None

CV_METRICS_PATH = os.path.join(DATA_DIR, "cv_metrics.json")

@st.cache_data
def load_cv_metrics():
    if os.path.exists(CV_METRICS_PATH):
        with open(CV_METRICS_PATH, 'r') as f:
            return json.load(f)
    return None

df = load_dataset()
summary_data = load_summary()
metrics_data = load_metrics()
cv_metrics_data = load_cv_metrics()


# ==========================================================
# 3. FRAUD RISK CALCULATION ENGINE
# ==========================================================
def calculate_fraud_risk(input_data):
    amount = float(input_data.get("amount", 100.0))
    hour = int(input_data.get("transaction_hour", 12))
    trust = int(input_data.get("device_trust_score", 80))
    velocity = int(input_data.get("velocity_last_24h", 1))
    age = int(input_data.get("cardholder_age", 35))
    foreign = int(input_data.get("foreign_transaction", 0))
    mismatch = int(input_data.get("location_mismatch", 0))

    score = -2.8
    score += (amount / 400.0) * 0.8
    if hour in [1, 2, 3, 4]: 
        score += 1.2
    elif hour in [0, 5, 22, 23]: 
        score += 0.6
    
    score += ((100 - trust) / 100.0) * 2.2
    score += (velocity / 4.0) * 1.5
    if foreign == 1: 
        score += 1.4
    if mismatch == 1: 
        score += 1.6
    if age < 25 or age > 70: 
        score += 0.3

    proba = 1.0 / (1.0 + math.exp(-max(-10, min(10, score))))

    risk_factors = []
    if amount > 500:
        risk_factors.append("High transaction amount (>$500)")
    if foreign == 1:
        risk_factors.append("Foreign transaction flag enabled")
    if mismatch == 1:
        risk_factors.append("Location mismatch detected between IP and billing address")
    if trust < 40:
        risk_factors.append(f"Low device trust score ({trust}/100)")
    if velocity > 3:
        risk_factors.append(f"High 24h transaction velocity ({velocity} transactions)")
    if hour in [1, 2, 3, 4]:
        risk_factors.append(f"Unusual late night transaction hour ({hour}:00 AM)")

    risk_level = "HIGH" if proba > 0.65 else ("MEDIUM" if proba > 0.35 else "LOW")

    return {
        "fraud_probability": round(float(proba), 4),
        "risk_score_percentage": round(float(proba * 100), 2),
        "is_fraud_prediction": 1 if proba >= 0.5 else 0,
        "risk_level": risk_level,
        "risk_factors": risk_factors
    }


# ==========================================================
# 4. SIDEBAR NAVIGATION
# ==========================================================
st.sidebar.image("https://img.icons8.com/isometric/100/bank-cards.png", width=70)
st.sidebar.title("Navigation")
page = st.sidebar.radio(
    "Select View",
    ["📊 Dashboard Overview", "⚡ Live Fraud Simulator", "🔍 Dataset Explorer", "🤖 Model Benchmarks"],
    index=0
)

st.sidebar.markdown("---")
st.sidebar.markdown("### 📌 System Overview")
total_records = len(df)
fraud_count = int(df["is_fraud"].sum())
fraud_rate = (fraud_count / total_records) * 100

st.sidebar.info(f"""
- **Total Records**: {total_records:,}
- **Fraud Rate**: {fraud_rate:.2f}%
- **Engine Status**: 🟢 Active
- **Deployment**: Streamlit Cloud
""")


# ==========================================================
# 5. HEADER BANNER
# ==========================================================
st.markdown("""
<div class="header-banner">
    <div class="header-title">💳 Credit Card Fraud Detection & Risk Analytics</div>
    <div class="header-subtitle">Real-Time AI Fraud Scoring, Interactive Transaction Simulator & Model Diagnostics</div>
</div>
""", unsafe_allow_html=True)


# ==========================================================
# 6. PAGE CONTENT ROUTING
# ==========================================================

# ----------------------------------------------------------
# PAGE 1: DASHBOARD OVERVIEW
# ----------------------------------------------------------
if page == "📊 Dashboard Overview":
    st.subheader("📈 Key Performance Metrics")
    
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-title">Total Transactions</div>
            <div class="metric-value">{len(df):,}</div>
        </div>
        """, unsafe_allow_html=True)
    with col2:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-title">Fraud Transactions</div>
            <div class="metric-value" style="color: #ef4444;">{df['is_fraud'].sum():,}</div>
        </div>
        """, unsafe_allow_html=True)
    with col3:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-title">Fraud Rate</div>
            <div class="metric-value" style="color: #f59e0b;">{(df['is_fraud'].sum()/len(df))*100:.2f}%</div>
        </div>
        """, unsafe_allow_html=True)
    with col4:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-title">Avg Amount</div>
            <div class="metric-value">${df['amount'].mean():.2f}</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    st.subheader("📊 Transaction Distribution & Analytics")
    
    tab1, tab2, tab3 = st.tabs(["Merchant Category Breakdown", "Hourly Fraud Trends", "Transaction Amount Analysis"])
    
    with tab1:
        cat_df = df.groupby("merchant_category").agg(
            total=("transaction_id", "count"),
            fraud=("is_fraud", "sum")
        ).reset_index()
        cat_df["fraud_rate"] = (cat_df["fraud"] / cat_df["total"]) * 100
        
        fig1 = px.bar(
            cat_df, 
            x="merchant_category", 
            y="total", 
            color="fraud_rate",
            labels={"merchant_category": "Merchant Category", "total": "Total Transactions", "fraud_rate": "Fraud Rate (%)"},
            title="Total Transactions and Fraud Rate by Merchant Category",
            color_continuous_scale="Reds",
            template="plotly_dark"
        )
        fig1.update_layout(height=450, margin=dict(l=20, r=20, t=50, b=20))
        st.plotly_chart(fig1, use_container_width=True)

    with tab2:
        hourly_df = df.groupby(["transaction_hour", "is_fraud"]).size().unstack(fill_value=0).reset_index()
        hourly_df.columns = ["hour", "legitimate", "fraud"]
        
        fig2 = go.Figure()
        fig2.add_trace(go.Bar(x=hourly_df["hour"], y=hourly_df["legitimate"], name="Legitimate", marker_color="#0284c7"))
        fig2.add_trace(go.Bar(x=hourly_df["hour"], y=hourly_df["fraud"], name="Fraud", marker_color="#ef4444"))
        fig2.update_layout(
            barmode="stack",
            title="Hourly Distribution of Legitimate vs. Fraudulent Transactions",
            xaxis_title="Hour of Day (0-23)",
            yaxis_title="Transaction Count",
            template="plotly_dark",
            height=450
        )
        st.plotly_chart(fig2, use_container_width=True)

    with tab3:
        fig3 = px.box(
            df, 
            x="is_fraud", 
            y="amount", 
            color="is_fraud",
            color_discrete_map={0: "#38bdf8", 1: "#ef4444"},
            labels={"is_fraud": "Fraud Status (0 = Legitimate, 1 = Fraud)", "amount": "Transaction Amount ($)"},
            title="Transaction Amount Spread: Legitimate vs Fraudulent",
            template="plotly_dark"
        )
        fig3.update_layout(height=450)
        st.plotly_chart(fig3, use_container_width=True)


# ----------------------------------------------------------
# PAGE 2: LIVE FRAUD SIMULATOR
# ----------------------------------------------------------
elif page == "⚡ Live Fraud Simulator":
    st.subheader("⚡ Real-Time Transaction Risk Simulator")
    st.write("Adjust transaction attributes below to test the AI risk scoring engine in real time.")

    # Random sample loader
    if st.button("🎲 Generate Random Test Transaction"):
        sample_row = df.sample(1).iloc[0]
        st.session_state["sim_amount"] = float(sample_row["amount"])
        st.session_state["sim_hour"] = int(sample_row["transaction_hour"])
        st.session_state["sim_category"] = str(sample_row["merchant_category"])
        st.session_state["sim_foreign"] = int(sample_row["foreign_transaction"])
        st.session_state["sim_mismatch"] = int(sample_row["location_mismatch"])
        st.session_state["sim_trust"] = int(sample_row["device_trust_score"])
        st.session_state["sim_velocity"] = int(sample_row["velocity_last_24h"])
        st.session_state["sim_age"] = int(sample_row["cardholder_age"])

    col_left, col_right = st.columns([1, 1])

    with col_left:
        st.markdown("##### 📝 Transaction Parameters")
        
        amount = st.number_input(
            "Transaction Amount ($)", 
            min_value=1.0, 
            max_value=10000.0, 
            value=st.session_state.get("sim_amount", 450.0), 
            step=10.0
        )
        
        category = st.selectbox(
            "Merchant Category", 
            ["Clothing", "Electronics", "Food", "Grocery", "Travel"],
            index=["Clothing", "Electronics", "Food", "Grocery", "Travel"].index(
                st.session_state.get("sim_category", "Electronics")
            )
        )
        
        transaction_hour = st.slider(
            "Transaction Hour (0 = Midnight, 12 = Noon)", 
            0, 23, 
            value=st.session_state.get("sim_hour", 3)
        )
        
        device_trust_score = st.slider(
            "Device Trust Score (0 = Untrusted, 100 = Trusted)", 
            0, 100, 
            value=st.session_state.get("sim_trust", 25)
        )
        
        velocity_last_24h = st.slider(
            "24-Hour Transaction Count (Velocity)", 
            1, 15, 
            value=st.session_state.get("sim_velocity", 5)
        )
        
        cardholder_age = st.slider(
            "Cardholder Age", 
            18, 90, 
            value=st.session_state.get("sim_age", 34)
        )
        
        col_sw1, col_sw2 = st.columns(2)
        with col_sw1:
            foreign_tx = st.checkbox(
                "Foreign Transaction", 
                value=bool(st.session_state.get("sim_foreign", 1))
            )
        with col_sw2:
            location_mm = st.checkbox(
                "Location Mismatch", 
                value=bool(st.session_state.get("sim_mismatch", 1))
            )

        input_data = {
            "amount": amount,
            "merchant_category": category,
            "transaction_hour": transaction_hour,
            "device_trust_score": device_trust_score,
            "velocity_last_24h": velocity_last_24h,
            "cardholder_age": cardholder_age,
            "foreign_transaction": 1 if foreign_tx else 0,
            "location_mismatch": 1 if location_mm else 0
        }

    with col_right:
        st.markdown("##### 🎯 AI Fraud Assessment Output")
        
        res = calculate_fraud_risk(input_data)
        prob_pct = res["risk_score_percentage"]
        risk_level = res["risk_level"]
        risk_factors = res["risk_factors"]

        # Gauge Chart
        fig_gauge = go.Figure(go.Indicator(
            mode="gauge+number",
            value=prob_pct,
            domain={'x': [0, 1], 'y': [0, 1]},
            title={'text': "Fraud Risk Probability (%)", 'font': {'size': 18, 'color': "#cbd5e1"}},
            number={'suffix': "%", 'font': {'color': "#ffffff"}},
            gauge={
                'axis': {'range': [0, 100], 'tickwidth': 1, 'tickcolor': "#475569"},
                'bar': {'color': "#ef4444" if risk_level=="HIGH" else ("#eab308" if risk_level=="MEDIUM" else "#22c55e")},
                'bgcolor': "#0f172a",
                'borderwidth': 2,
                'bordercolor': "#334155",
                'steps': [
                    {'range': [0, 35], 'color': 'rgba(34, 197, 94, 0.2)'},
                    {'range': [35, 65], 'color': 'rgba(234, 179, 8, 0.2)'},
                    {'range': [65, 100], 'color': 'rgba(239, 68, 68, 0.2)'}
                ],
            }
        ))
        fig_gauge.update_layout(height=260, margin=dict(l=20, r=20, t=30, b=20), paper_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig_gauge, use_container_width=True)

        # Badge display
        if risk_level == "HIGH":
            st.markdown("""
            <div style="text-align: center; margin-bottom: 16px;">
                <span class="badge-high">🚨 HIGH FRAUD RISK DETECTED</span>
            </div>
            """, unsafe_allow_html=True)
            st.error("⚠️ **Action Required**: Block transaction immediately and initiate 2FA / OTP verification.")
        elif risk_level == "MEDIUM":
            st.markdown("""
            <div style="text-align: center; margin-bottom: 16px;">
                <span class="badge-medium">⚠️ MEDIUM FRAUD RISK</span>
            </div>
            """, unsafe_allow_html=True)
            st.warning("⚡ **Action Required**: Flag for manual review or request secondary authentication.")
        else:
            st.markdown("""
            <div style="text-align: center; margin-bottom: 16px;">
                <span class="badge-low">✅ LOW FRAUD RISK (APPROVED)</span>
            </div>
            """, unsafe_allow_html=True)
            st.success("✅ **Action**: Auto-approve transaction.")

        st.markdown("##### 🔍 Detected Risk Factors")
        if risk_factors:
            for factor in risk_factors:
                st.markdown(f'<div class="factor-box">⚠️ {factor}</div>', unsafe_allow_html=True)
        else:
            st.markdown('<div class="factor-box" style="border-left-color: #22c55e;">✅ No abnormal risk indicators detected. Standard transaction profile.</div>', unsafe_allow_html=True)


# ----------------------------------------------------------
# PAGE 3: DATASET EXPLORER
# ----------------------------------------------------------
elif page == "🔍 Dataset Explorer":
    st.subheader("🔍 Interactive Dataset Explorer")
    st.write("Browse, filter, and inspect credit card transaction records.")

    col_f1, col_f2, col_f3 = st.columns(3)
    with col_f1:
        cat_filter = st.selectbox("Filter Category", ["All"] + list(df["merchant_category"].unique()))
    with col_f2:
        fraud_filter = st.selectbox("Filter Fraud Status", ["All", "Only Fraud (1)", "Only Legitimate (0)"])
    with col_f3:
        search_id = st.text_input("Search Transaction ID", "")

    filtered_df = df.copy()

    if cat_filter != "All":
        filtered_df = filtered_df[filtered_df["merchant_category"] == cat_filter]
    if fraud_filter == "Only Fraud (1)":
        filtered_df = filtered_df[filtered_df["is_fraud"] == 1]
    elif fraud_filter == "Only Legitimate (0)":
        filtered_df = filtered_df[filtered_df["is_fraud"] == 0]
    if search_id.strip():
        filtered_df = filtered_df[filtered_df["transaction_id"].astype(str).str.contains(search_id.strip())]

    st.markdown(f"**Showing {len(filtered_df):,} matching records**")
    
    st.dataframe(
        filtered_df,
        use_container_width=True,
        height=400
    )

    csv_bytes = filtered_df.to_csv(index=False).encode('utf-8')
    st.download_button(
        label="📥 Download Filtered Data as CSV",
        data=csv_bytes,
        file_name="filtered_credit_card_transactions.csv",
        mime="text/csv"
    )


# ----------------------------------------------------------
# PAGE 4: MODEL BENCHMARKS
# ----------------------------------------------------------
elif page == "🤖 Model Benchmarks":
    st.subheader("🤖 Machine Learning Model Benchmarks")
    st.write("Performance evaluation metrics, ROC-AUC comparisons, and feature importance rankings.")

    if metrics_data and "models" in metrics_data:
        models_dict = metrics_data["models"]
        table_rows = []
        for name, metrics in models_dict.items():
            table_rows.append({
                "Model Name": name,
                "Accuracy": f"{metrics['accuracy']*100:.2f}%",
                "Precision": f"{metrics['precision']*100:.2f}%",
                "Recall": f"{metrics['recall']*100:.2f}%",
                "F1-Score": f"{metrics['f1_score']*100:.2f}%",
                "ROC-AUC": f"{metrics['roc_auc']:.4f}"
            })
        
        st.table(pd.DataFrame(table_rows))

        col_m1, col_m2 = st.columns(2)

        with col_m1:
            st.markdown("##### 📉 ROC-AUC Curves Comparison")
            fig_roc = go.Figure()
            fig_roc.add_shape(type='line', line=dict(dash='dash', color='#64748b'), x0=0, x1=1, y0=0, y1=1)

            colors = {
                "RandomForest": "#38bdf8", 
                "GradientBoosting": "#f59e0b", 
                "ExtraTrees": "#10b981", 
                "AdaBoost": "#a855f7", 
                "IsolationForest": "#f43f5e",
                "LogisticRegression": "#ec4899"
            }

            for name, metrics in models_dict.items():
                if "roc_curve" in metrics:
                    fpr = metrics["roc_curve"]["fpr"]
                    tpr = metrics["roc_curve"]["tpr"]
                    fig_roc.add_trace(go.Scatter(
                        x=fpr, y=tpr, 
                        mode='lines', 
                        name=f"{name} (AUC={metrics['roc_auc']:.3f})",
                        line=dict(color=colors.get(name, "#38bdf8"), width=2)
                    ))
            fig_roc.update_layout(
                xaxis_title="False Positive Rate",
                yaxis_title="True Positive Rate",
                template="plotly_dark",
                height=400
            )
            st.plotly_chart(fig_roc, use_container_width=True)

        with col_m2:
            st.markdown("##### 🔑 Feature Importance Breakdown")
            rf_importance = models_dict.get("RandomForest", {}).get("feature_importance", {})
            if rf_importance:
                fi_df = pd.DataFrame({
                    "Feature": list(rf_importance.keys()),
                    "Importance": list(rf_importance.values())
                }).sort_values(by="Importance", ascending=True)

                fig_fi = px.bar(
                    fi_df, 
                    x="Importance", 
                    y="Feature", 
                    orientation="h",
                    color="Importance",
                    color_continuous_scale="Viridis",
                    template="plotly_dark"
                )
                fig_fi.update_layout(height=400, showlegend=False)
                st.plotly_chart(fig_fi, use_container_width=True)

    # --------------------------------------------------
    # STRATIFIED CROSS-VALIDATION SECTION
    # --------------------------------------------------
    st.markdown("---")
    st.subheader("🔁 5-Fold Stratified Cross-Validation Diagnostics")
    st.write("Cross-validation evaluates model stability across 5 balanced data splits to prevent overfitting and sample bias.")

    if cv_metrics_data:
        cv_table = []
        for m_name, m_cv in cv_metrics_data.items():
            cv_table.append({
                "Model Name": m_name,
                "Mean ROC-AUC": f"{m_cv['mean_roc_auc']:.4f} (± {m_cv['std_roc_auc']:.4f})",
                "Mean F1-Score": f"{m_cv['mean_f1_score']:.4f} (± {m_cv['std_f1_score']:.4f})",
                "Mean Accuracy": f"{m_cv['mean_accuracy']*100:.2f}% (± {m_cv['std_accuracy']*100:.2f}%)",
                "Mean Precision": f"{m_cv['mean_precision']*100:.2f}%",
                "Mean Recall": f"{m_cv['mean_recall']*100:.2f}%"
            })
        st.table(pd.DataFrame(cv_table))
    else:
        st.info("Run `python src/ml/cross_validate.py` to generate 5-Fold Stratified Cross-Validation metrics.")


