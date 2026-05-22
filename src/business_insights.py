import pandas as pd


def _rate_table(df: pd.DataFrame, column: str) -> pd.DataFrame:
    return (
        df.groupby(column, observed=False)
        .agg(Customers=("Churn", "size"), ChurnRate=("Churn", lambda x: x.eq("Yes").mean()), AvgMonthlyRevenue=("MonthlyCharges", "mean"))
        .sort_values("ChurnRate", ascending=False)
        .reset_index()
    )


def generate_business_insights(df: pd.DataFrame, feature_importance: pd.DataFrame, metrics_df: pd.DataFrame) -> str:
    churn_rate = df["Churn"].eq("Yes").mean()
    customers = len(df)
    monthly_revenue = df["MonthlyCharges"].sum()
    annual_revenue = monthly_revenue * 12
    observed_revenue_lost = df.loc[df["Churn"].eq("Yes"), "MonthlyCharges"].sum() * 12
    predicted_revenue_at_risk = df.get("RevenueAtRisk", pd.Series([0])).sum()

    contract_risk = _rate_table(df, "Contract").head(3).to_string(index=False)
    tenure_risk = _rate_table(df, "TenureGroup").head(4).to_string(index=False)
    internet_risk = _rate_table(df, "InternetService").head(3).to_string(index=False)
    top_drivers = feature_importance.head(5).to_string(index=False)
    best_model = metrics_df.iloc[0]

    return f"""Customer Churn Prediction and Business Intelligence Dashboard

Executive Summary
- Total customers analyzed: {customers:,}
- Overall churn rate: {churn_rate:.2%}
- Estimated annual recurring revenue: ${annual_revenue:,.0f}
- Historical annualized revenue lost from churned customers: ${observed_revenue_lost:,.0f}
- Predicted annual revenue currently at risk: ${predicted_revenue_at_risk:,.0f}
- Best model: {best_model['Model']} | Accuracy: {best_model['Accuracy']:.2%} | Precision: {best_model['Precision']:.2%} | Recall: {best_model['Recall']:.2%} | F1: {best_model['F1']:.2%}

Most At-Risk Customers
- Customers on month-to-month contracts, early-tenure customers, customers with high monthly charges, fiber optic users, and customers using electronic check payments show higher churn risk.
- The most commercially urgent group is the high-risk segment with high MonthlyCharges because preventing churn there protects the largest revenue pool.

Top 5 Churn Drivers
{top_drivers}

Churn Rate by Contract
{contract_risk}

Churn Rate by Tenure Group
{tenure_risk}

Churn Rate by Internet Service
{internet_risk}

Business Recommendations
1. Convert month-to-month customers into annual plans using targeted discounts, service bundles, and limited-time upgrade offers.
2. Create a first-90-days onboarding program for new customers with proactive support calls, setup help, and satisfaction check-ins.
3. Investigate high-charge churn by testing price-lock guarantees, flexible bundles, and personalized downgrade options before cancellation.
4. Prioritize retention outreach for high-risk, high-revenue customers using the Churn_Probability and RevenueAtRisk fields.
5. Reduce electronic-check churn by nudging customers toward automatic payments with small loyalty credits.
6. Improve technical support availability for fiber optic customers and track support resolution time as a dashboard KPI.

Dashboard KPIs to Track
- Total Customers
- Churn Rate
- Predicted High-Risk Customers
- Revenue at Risk
- Average Monthly Revenue
- Churn by Contract, Tenure, Internet Service, Payment Method, and Risk Segment
"""
