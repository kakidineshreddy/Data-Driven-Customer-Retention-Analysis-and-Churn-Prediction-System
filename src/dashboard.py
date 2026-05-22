from src.config import DASHBOARD_DATA_PATH


def prepare_dashboard_data(prediction_df):
    dashboard = prediction_df.copy()
    dashboard["ActualChurnFlag"] = dashboard["Churn"].eq("Yes").astype(int)
    dashboard["PredictedChurnFlag"] = dashboard["Churn_Prediction"].eq("Yes").astype(int)
    dashboard["MonthlyRevenue"] = dashboard["MonthlyCharges"]
    dashboard["AnnualRevenue"] = dashboard["MonthlyCharges"] * 12
    dashboard.to_csv(DASHBOARD_DATA_PATH, index=False)
    return dashboard
