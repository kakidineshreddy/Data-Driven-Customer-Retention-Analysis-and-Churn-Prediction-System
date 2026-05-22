from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
NOTEBOOKS_DIR = PROJECT_ROOT / "notebooks"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
MODELS_DIR = OUTPUTS_DIR / "models"
FIGURES_DIR = OUTPUTS_DIR / "figures"

RAW_DATA_PATH = DATA_DIR / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
SYNTHETIC_DATA_PATH = DATA_DIR / "synthetic_telco_churn.csv"
CLEANED_DATA_PATH = DATA_DIR / "cleaned_data.csv"
PREDICTIONS_PATH = OUTPUTS_DIR / "predictions.csv"
DASHBOARD_DATA_PATH = OUTPUTS_DIR / "dashboard_data.csv"
MODEL_PATH = MODELS_DIR / "best_churn_model.joblib"
METRICS_PATH = OUTPUTS_DIR / "model_metrics.csv"
INSIGHTS_PATH = OUTPUTS_DIR / "business_insights.txt"

TARGET = "Churn"
ID_COLUMN = "customerID"
RANDOM_STATE = 42
