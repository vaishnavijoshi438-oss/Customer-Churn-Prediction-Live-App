
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px
import plotly.graph_objects as go
from pathlib import Path

# =====================================================
# CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="ChurnIQ | Customer Intelligence",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "cleaned_telco_churn.csv"
MODEL_PATH = BASE_DIR / "models" / "best_churn_model.pkl"
IMPORTANCE_PATH = BASE_DIR / "reports" / "feature_importance.csv"

# =====================================================
# PROFESSIONAL UI THEME
# =====================================================

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background: #0B1120;
    color: #E5E7EB;
}

[data-testid="stSidebar"] {
    background: #111827;
    border-right: 1px solid #263244;
}

[data-testid="stMetric"] {
    background: #172235;
    border: 1px solid #29384D;
    padding: 20px;
    border-radius: 14px;
}

[data-testid="stMetricLabel"] {
    color: #A7B4C8;
}

[data-testid="stMetricValue"] {
    color: #F8FAFC;
}

h1, h2, h3 {
    color: #F8FAFC !important;
}

.stButton > button {
    background: #6366F1;
    color: white;
    border: none;
    border-radius: 9px;
    font-weight: 600;
    padding: 10px 20px;
}

.stButton > button:hover {
    background: #4F46E5;
    color: white;
}

div[data-testid="stDataFrame"] {
    border: 1px solid #29384D;
    border-radius: 12px;
}

hr {
    border-color: #29384D;
}
</style>
""", unsafe_allow_html=True)


# =====================================================
# LOAD DATA AND MODEL
# =====================================================

@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH)

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

try:
    df = load_data()
    model = load_model()
except FileNotFoundError as error:
    st.error(f"Required project file not found: {error}")
    st.info(
        "Run data cleaning and model training scripts first."
    )
    st.stop()
except Exception as error:
    st.error(f"Unable to load project files: {error}")
    st.stop()

FEATURES = [c for c in df.columns if c != "Churn"]

# =====================================================
# SIDEBAR NAVIGATION
# =====================================================

st.sidebar.markdown("# ChurnIQ")
st.sidebar.caption("CUSTOMER INTELLIGENCE PLATFORM")
st.sidebar.divider()

page = st.sidebar.radio(
    "NAVIGATION",
    [
        "Executive Overview",
        "Customer Analytics",
        "Predict Churn",
        "Bulk Prediction",
        "Model Insights"
    ]
)

st.sidebar.divider()
st.sidebar.caption("Machine Learning Powered")
st.sidebar.caption("Telco Customer Churn Dataset")


# =====================================================
# HELPER FUNCTIONS
# =====================================================

def churn_probability(data):
    return model.predict_proba(data)[:, 1]


def risk_category(probability):
    if probability >= 0.70:
        return "High"
    elif probability >= 0.40:
        return "Medium"
    return "Low"


def make_chart(fig):
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#111827",
        plot_bgcolor="#111827",
        font=dict(color="#E5E7EB"),
        margin=dict(l=25, r=25, t=55, b=25),
        legend=dict(
            bgcolor="rgba(0,0,0,0)"
        )
    )
    return fig


# =====================================================
# EXECUTIVE OVERVIEW
# =====================================================

if page == "Executive Overview":

    st.title("Executive Overview")
    st.caption(
        "Customer retention intelligence and business performance"
    )

    total_customers = len(df)
    churned = int((df["Churn"] == "Yes").sum())
    retained = int((df["Churn"] == "No").sum())
    churn_rate = churned / total_customers * 100

    monthly_revenue = df["MonthlyCharges"].sum()
    revenue_at_risk = df.loc[
        df["Churn"] == "Yes", "MonthlyCharges"
    ].sum()

    st.markdown("### Business Performance")

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Total Customers", f"{total_customers:,}")
    c2.metric("Churned Customers", f"{churned:,}")
    c3.metric("Customer Churn Rate", f"{churn_rate:.2f}%")
    c4.metric("Retained Customers", f"{retained:,}")

    st.markdown("---")
    st.markdown("### Revenue Intelligence")

    r1, r2 = st.columns(2)

    r1.metric(
        "Total Monthly Charges",
        f"${monthly_revenue:,.2f}"
    )

    r2.metric(
        "Monthly Charges of Churned Customers",
        f"${revenue_at_risk:,.2f}"
    )

    st.caption(
        "Revenue at risk is an estimate based on monthly charges "
        "of customers who churned in this dataset. It is not a "
        "forecast of future revenue loss."
    )

    st.markdown("---")
    left, right = st.columns(2)

    with left:
        churn_counts = df["Churn"].value_counts().reset_index()
        churn_counts.columns = ["Status", "Customers"]

        fig = px.pie(
            churn_counts,
            names="Status",
            values="Customers",
            hole=0.65,
            title="Customer Retention Distribution"
        )
        st.plotly_chart(make_chart(fig), use_container_width=True)

    with right:
        contract_data = pd.crosstab(
            df["Contract"], df["Churn"], normalize="index"
        ).reset_index()

        contract_data = contract_data.melt(
            id_vars="Contract",
            var_name="Status",
            value_name="Percentage"
        )

        fig = px.bar(
            contract_data,
            x="Contract",
            y="Percentage",
            color="Status",
            barmode="group",
            title="Churn Rate by Contract Type"
        )
        fig.update_yaxes(tickformat=".0%")
        st.plotly_chart(make_chart(fig), use_container_width=True)

    st.markdown("### Recent Customer Records")
    st.dataframe(df.head(10), use_container_width=True)


# =====================================================
# CUSTOMER ANALYTICS
# =====================================================

elif page == "Customer Analytics":

    st.title("Customer Analytics")
    st.caption("Explore customer behavior and churn patterns.")

    col1, col2 = st.columns(2)

    with col1:
        contract = st.selectbox(
            "Select Contract",
            ["All"] + sorted(df["Contract"].dropna().unique().tolist())
        )

    with col2:
        internet = st.selectbox(
            "Internet Service",
            ["All"] + sorted(
                df["InternetService"].dropna().unique().tolist()
            )
        )

    filtered = df.copy()

    if contract != "All":
        filtered = filtered[filtered["Contract"] == contract]

    if internet != "All":
        filtered = filtered[
            filtered["InternetService"] == internet
        ]

    churn_pct = (
        (filtered["Churn"] == "Yes").mean() * 100
        if len(filtered) else 0
    )

    a, b, c = st.columns(3)
    a.metric("Filtered Customers", f"{len(filtered):,}")
    b.metric("Churn Rate", f"{churn_pct:.2f}%")
    c.metric(
        "Average Monthly Charges",
        f"${filtered['MonthlyCharges'].mean():.2f}"
        if len(filtered) else "$0.00"
    )

    left, right = st.columns(2)

    with left:
        fig = px.histogram(
            filtered,
            x="tenure",
            color="Churn",
            nbins=24,
            title="Customer Tenure Distribution"
        )
        st.plotly_chart(make_chart(fig), use_container_width=True)

    with right:
        fig = px.box(
            filtered,
            x="Churn",
            y="MonthlyCharges",
            color="Churn",
            title="Monthly Charges by Churn Status"
        )
        st.plotly_chart(make_chart(fig), use_container_width=True)

    st.markdown("### Payment Method Analysis")

    payment_data = pd.crosstab(
        filtered["PaymentMethod"],
        filtered["Churn"],
        normalize="index"
    ).reset_index()

    payment_data = payment_data.melt(
        id_vars="PaymentMethod",
        var_name="Status",
        value_name="Rate"
    )

    fig = px.bar(
        payment_data,
        x="PaymentMethod",
        y="Rate",
        color="Status",
        barmode="group",
        title="Churn Distribution by Payment Method"
    )
    fig.update_yaxes(tickformat=".0%")
    st.plotly_chart(make_chart(fig), use_container_width=True)


# =====================================================
# INDIVIDUAL CUSTOMER PREDICTION
# =====================================================

elif page == "Predict Churn":

    st.title("Predict Customer Churn")
    st.caption(
        "Enter customer information to generate a model prediction."
    )

    with st.form("customer_prediction_form"):

        inputs = {}

        numeric_columns = df[FEATURES].select_dtypes(
            include=np.number
        ).columns.tolist()

        categorical_columns = [
            c for c in FEATURES if c not in numeric_columns
        ]

        st.markdown("### Customer Profile")
        cols = st.columns(2)

        for i, col in enumerate(numeric_columns):
            with cols[i % 2]:
                minimum = float(df[col].min())
                maximum = float(df[col].max())
                median = float(df[col].median())

                if minimum == maximum:
                    inputs[col] = minimum
                else:
                    inputs[col] = st.number_input(
                        col,
                        min_value=minimum,
                        max_value=maximum,
                        value=median
                    )

        st.markdown("### Services and Account Details")
        cols = st.columns(2)

        for i, col in enumerate(categorical_columns):
            options = sorted(
                df[col].dropna().astype(str).unique().tolist()
            )

            with cols[i % 2]:
                inputs[col] = st.selectbox(col, options)

        submitted = st.form_submit_button(
            "Generate Churn Prediction",
            use_container_width=True
        )

    if submitted:
        customer = pd.DataFrame([inputs], columns=FEATURES)
        probability = float(churn_probability(customer)[0])
        prediction = int(model.predict(customer)[0])

        st.divider()
        st.subheader("Prediction Results")

        c1, c2 = st.columns(2)

        c1.metric(
            "Churn Probability",
            f"{probability:.2%}"
        )

        risk = risk_category(probability)
        c2.metric("Risk Classification", risk)

        fig = go.Figure(go.Indicator(
            mode="gauge+number",
            value=probability * 100,
            number={"suffix": "%"},
            title={"text": "Predicted Churn Probability"},
            gauge={
                "axis": {"range": [0, 100]},
                "bar": {"color": "#818CF8"},
                "steps": [
                    {"range": [0, 40], "color": "#14532D"},
                    {"range": [40, 70], "color": "#854D0E"},
                    {"range": [70, 100], "color": "#7F1D1D"}
                ]
            }
        ))

        st.plotly_chart(make_chart(fig), use_container_width=True)

        if prediction == 1:
            st.warning(
                "The model predicts that this customer may churn."
            )
        else:
            st.success(
                "The model predicts that this customer may stay."
            )

        st.caption(
            "Risk bands are illustrative dashboard thresholds. "
            "Predictions are estimates, not guarantees."
        )


# =====================================================
# BULK CUSTOMER PREDICTION
# =====================================================

elif page == "Bulk Prediction":

    st.title("Bulk Customer Prediction")
    st.caption("Upload a CSV file to score multiple customers.")

    st.info(
        "Upload customer data with the same feature columns "
        "used during model training. The Churn target column "
        "is not required."
    )

    uploaded_file = st.file_uploader(
        "Upload Customer CSV",
        type=["csv"]
    )

    if uploaded_file:

        uploaded = pd.read_csv(uploaded_file)

        missing_columns = [
            col for col in FEATURES if col not in uploaded.columns
        ]

        if missing_columns:
            st.error(
                f"Missing required columns: {missing_columns}"
            )
        else:
            if st.button("Run Bulk Prediction"):
                scored = uploaded.copy()
                X_batch = scored[FEATURES].copy()

                scored["Churn_Probability"] = churn_probability(
                    X_batch
                )

                scored["Predicted_Churn"] = model.predict(
                    X_batch
                )

                scored["Risk_Level"] = scored[
                    "Churn_Probability"
                ].apply(risk_category)

                st.success("Bulk prediction completed!")

                st.metric(
                    "Customers Processed",
                    f"{len(scored):,}"
                )

                st.dataframe(
                    scored,
                    use_container_width=True
                )

                csv = scored.to_csv(index=False).encode("utf-8")

                st.download_button(
                    "Download Prediction Report",
                    data=csv,
                    file_name="customer_churn_predictions.csv",
                    mime="text/csv"
                )


# =====================================================
# MODEL INSIGHTS
# =====================================================

elif page == "Model Insights":

    st.title("Model Intelligence")
    st.caption("Understand model behavior and feature importance.")

    st.markdown("### Model Information")

    st.write("Model artifact: `best_churn_model.pkl`")
    st.write("Prediction type: Binary Classification")
    st.write("Target: Customer Churn")

    if IMPORTANCE_PATH.exists():

        importance = pd.read_csv(IMPORTANCE_PATH)

        st.markdown("### Feature Importance")

        importance = importance.sort_values(
            "Importance", ascending=False
        ).head(15)

        fig = px.bar(
            importance.sort_values("Importance"),
            x="Importance",
            y="Feature",
            orientation="h",
            title="Top 15 Predictive Features"
        )

        st.plotly_chart(make_chart(fig), use_container_width=True)

        st.dataframe(
            importance,
            use_container_width=True
        )

    else:
        st.warning(
            "Feature importance report not found. "
            "Run src/model_evaluation.py first."
        )

    st.markdown("---")
    st.caption(
        "Model performance metrics should be reported from "
        "the actual held-out test evaluation."
    )
