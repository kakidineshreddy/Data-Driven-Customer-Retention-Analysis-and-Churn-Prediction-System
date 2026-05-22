import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.business_insights import generate_business_insights
from src.config import MODEL_PATH
from src.data_loader import load_telco_data
from src.modeling import add_predictions, get_feature_importance, train_models
from src.preprocessing import add_business_features, clean_data, split_features_target


st.set_page_config(page_title="Customer Churn BI Dashboard", layout="wide")

st.markdown(
    """
    <style>
    .stApp {
        background: #05070b;
        color: #ffffff;
    }
    [data-testid="stSidebar"] {
        background: #11131a;
        border-right: 1px solid #2a2f3a;
    }
    h1, h2, h3, h4, h5, h6, label, p, span {
        color: #ffffff;
    }
    [data-testid="stMetric"] {
        background: #ffffff;
        border: 1px solid #e7e7e7;
        padding: 14px 16px;
        border-radius: 8px;
        box-shadow: 0 0 22px rgba(0, 234, 255, 0.10);
    }
    [data-testid="stMetric"] label,
    [data-testid="stMetric"] div {
        color: #05070b;
    }
    .hero-title {
        font-size: 2.15rem;
        font-weight: 800;
        letter-spacing: 0;
        margin-bottom: 0.25rem;
    }
    .hero-subtitle {
        color: #cdd6e3;
        font-size: 1.02rem;
        margin-bottom: 1.4rem;
    }
    .insight-strip {
        border-left: 4px solid #00eaff;
        background: #0d1118;
        padding: 12px 16px;
        border-radius: 6px;
        margin: 8px 0 18px 0;
        color: #ffffff;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown('<div class="hero-title">Customer Churn Prediction and BI Dashboard</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="hero-subtitle">3D customer risk analysis with bright executive visuals for retention decisions.</div>',
    unsafe_allow_html=True,
)

REQUIRED_COLUMNS = {
    "Churn",
    "tenure",
    "MonthlyCharges",
    "TotalCharges",
    "Contract",
    "InternetService",
    "PaymentMethod",
}


def validate_telco_schema(df: pd.DataFrame) -> tuple[bool, list[str]]:
    missing = sorted(REQUIRED_COLUMNS.difference(df.columns))
    return len(missing) == 0, missing


uploaded_file = st.sidebar.file_uploader("Upload Telco CSV", type=["csv"])

if uploaded_file:
    raw_df = pd.read_csv(uploaded_file)
    is_valid, missing_columns = validate_telco_schema(raw_df)
    if not is_valid:
        st.error("The uploaded file is not in the expected Telco Customer Churn format.")
        st.write("Missing required columns:")
        st.code(", ".join(missing_columns))
        st.info("Using the built-in Telco-style sample dataset so the dashboard can still run.")
        raw_df = load_telco_data()
else:
    raw_df = load_telco_data()

df = add_business_features(clean_data(raw_df))
X, y = split_features_target(df)

with st.spinner("Training models and scoring customers..."):
    model, metrics_df, _, _ = train_models(X, y)
    predictions = add_predictions(model, df, X)
    feature_importance = get_feature_importance(model)

col1, col2, col3, col4 = st.columns(4)
col1.metric("Customers", f"{len(predictions):,}")
col2.metric("Actual Churn Rate", f"{predictions['Churn'].eq('Yes').mean():.1%}")
col3.metric("Predicted High Risk", f"{predictions['RiskSegment'].eq('High Risk').sum():,}")
col4.metric("Revenue at Risk", f"${predictions['RevenueAtRisk'].sum():,.0f}")

tab1, tab2, tab3, tab4, tab5 = st.tabs(["3D Analysis", "Overview", "Segments", "Predictions", "Business Story"])

with tab1:
    st.markdown(
        '<div class="insight-strip">Each point is a customer. Height shows churn probability, color shows risk, and size reflects revenue at risk.</div>',
        unsafe_allow_html=True,
    )
    plot_df = predictions.copy()
    plot_df["RiskSegmentText"] = plot_df["RiskSegment"].astype(str)
    plot_df["RevenueBubble"] = plot_df["RevenueAtRisk"].clip(lower=40)

    color_map = {
        "Low Risk": "#ffffff",
        "Medium Risk": "#00eaff",
        "High Risk": "#ff2f68",
    }
    fig_3d = px.scatter_3d(
        plot_df,
        x="tenure",
        y="MonthlyCharges",
        z="Churn_Probability",
        color="RiskSegmentText",
        size="RevenueBubble",
        color_discrete_map=color_map,
        hover_data={
            "customerID": True if "customerID" in plot_df.columns else False,
            "Contract": True,
            "InternetService": True,
            "PaymentMethod": True,
            "RevenueAtRisk": ":$,.0f",
            "RevenueBubble": False,
            "RiskSegmentText": False,
        },
        labels={
            "tenure": "Tenure",
            "MonthlyCharges": "Monthly Charges",
            "Churn_Probability": "Churn Probability",
            "RiskSegmentText": "Risk Segment",
        },
        height=690,
    )
    fig_3d.update_traces(marker=dict(opacity=0.86, line=dict(width=0.5, color="#05070b")))
    fig_3d.update_layout(
        paper_bgcolor="#05070b",
        plot_bgcolor="#05070b",
        font=dict(color="#ffffff", family="Arial"),
        legend=dict(bgcolor="rgba(5,7,11,0.75)", bordercolor="#ffffff", borderwidth=1),
        scene=dict(
            bgcolor="#05070b",
            xaxis=dict(backgroundcolor="#10141d", gridcolor="#2b3340", color="#ffffff", title="Tenure"),
            yaxis=dict(backgroundcolor="#10141d", gridcolor="#2b3340", color="#ffffff", title="Monthly Charges"),
            zaxis=dict(backgroundcolor="#10141d", gridcolor="#2b3340", color="#ffffff", title="Churn Probability"),
            camera=dict(eye=dict(x=1.55, y=1.55, z=1.1)),
        ),
        margin=dict(l=0, r=0, t=25, b=0),
    )
    st.plotly_chart(fig_3d, use_container_width=True)

    c1, c2 = st.columns(2)
    with c1:
        risk_summary = predictions.groupby("RiskSegment", observed=False)["RevenueAtRisk"].sum().reset_index()
        risk_fig = px.bar(
            risk_summary,
            x="RiskSegment",
            y="RevenueAtRisk",
            color="RiskSegment",
            color_discrete_map=color_map,
            text_auto="$.2s",
            title="Revenue at Risk by Segment",
        )
        risk_fig.update_layout(template="plotly_dark", paper_bgcolor="#05070b", plot_bgcolor="#05070b", font_color="#ffffff")
        st.plotly_chart(risk_fig, use_container_width=True)
    with c2:
        gauge_value = predictions["Churn_Probability"].mean()
        gauge = go.Figure(
            go.Indicator(
                mode="gauge+number",
                value=gauge_value * 100,
                title={"text": "Average Churn Risk", "font": {"color": "#ffffff"}},
                number={"suffix": "%", "font": {"color": "#ffffff"}},
                gauge={
                    "axis": {"range": [0, 100], "tickcolor": "#ffffff"},
                    "bar": {"color": "#00eaff"},
                    "bgcolor": "#10141d",
                    "borderwidth": 1,
                    "bordercolor": "#ffffff",
                    "steps": [
                        {"range": [0, 30], "color": "#ffffff"},
                        {"range": [30, 60], "color": "#00eaff"},
                        {"range": [60, 100], "color": "#ff2f68"},
                    ],
                },
            )
        )
        gauge.update_layout(template="plotly_dark", paper_bgcolor="#05070b", plot_bgcolor="#05070b", height=390)
        st.plotly_chart(gauge, use_container_width=True)

with tab2:
    st.subheader("Model Leaderboard")
    st.dataframe(metrics_df[["Model", "Accuracy", "Precision", "Recall", "F1", "CV_F1_Mean"]], use_container_width=True)
    st.subheader("Top Churn Drivers")
    st.bar_chart(feature_importance.set_index("Feature")["Importance"])

with tab3:
    st.subheader("Churn by Contract")
    st.bar_chart(predictions.groupby("Contract")["Churn"].apply(lambda x: x.eq("Yes").mean()))
    st.subheader("Churn by Tenure Group")
    st.bar_chart(predictions.groupby("TenureGroup", observed=False)["Churn"].apply(lambda x: x.eq("Yes").mean()))
    st.subheader("Revenue at Risk by Risk Segment")
    st.bar_chart(predictions.groupby("RiskSegment", observed=False)["RevenueAtRisk"].sum())

with tab4:
    st.subheader("Customer-Level Predictions")
    columns = ["customerID", "Churn", "Churn_Prediction", "Churn_Probability", "RiskSegment", "MonthlyCharges", "RevenueAtRisk"]
    available_columns = [col for col in columns if col in predictions.columns]
    st.dataframe(predictions[available_columns].sort_values("Churn_Probability", ascending=False), use_container_width=True)
    st.download_button(
        "Download predictions CSV",
        predictions.to_csv(index=False),
        file_name="predictions.csv",
        mime="text/csv",
    )

with tab5:
    st.text(generate_business_insights(predictions, feature_importance, metrics_df))

st.sidebar.caption(f"Saved model path: {MODEL_PATH}")
