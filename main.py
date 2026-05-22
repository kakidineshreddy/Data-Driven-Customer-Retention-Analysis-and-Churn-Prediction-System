from src.business_insights import generate_business_insights
from src.config import CLEANED_DATA_PATH, DASHBOARD_DATA_PATH, INSIGHTS_PATH, METRICS_PATH, OUTPUTS_DIR, PREDICTIONS_PATH
from src.dashboard import prepare_dashboard_data
from src.data_loader import load_telco_data
from src.eda import run_eda
from src.modeling import add_predictions, get_feature_importance, train_models
from src.preprocessing import add_business_features, clean_data, split_features_target


def main():
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

    raw_df = load_telco_data()
    cleaned_df = add_business_features(clean_data(raw_df))
    cleaned_df.to_csv(CLEANED_DATA_PATH, index=False)

    run_eda(cleaned_df)

    X, y = split_features_target(cleaned_df)
    best_model, metrics_df, _, _ = train_models(X, y)
    metrics_export = metrics_df.drop(columns=["ClassificationReport"], errors="ignore")
    metrics_export.to_csv(METRICS_PATH, index=False)

    feature_importance = get_feature_importance(best_model)
    feature_importance.to_csv(OUTPUTS_DIR / "feature_importance.csv", index=False)

    predictions_df = add_predictions(best_model, cleaned_df, X)
    predictions_df.to_csv(PREDICTIONS_PATH, index=False)

    dashboard_df = prepare_dashboard_data(predictions_df)
    insights = generate_business_insights(dashboard_df, feature_importance, metrics_df)
    INSIGHTS_PATH.write_text(insights, encoding="utf-8")

    print("Project run completed successfully.")
    print(f"Cleaned data: {CLEANED_DATA_PATH}")
    print(f"Predictions: {PREDICTIONS_PATH}")
    print(f"Dashboard data: {DASHBOARD_DATA_PATH}")
    print(f"Business insights: {INSIGHTS_PATH}")
    print("\nBest model leaderboard:")
    print(metrics_export[["Model", "Accuracy", "Precision", "Recall", "F1", "CV_F1_Mean"]].to_string(index=False))


if __name__ == "__main__":
    main()
