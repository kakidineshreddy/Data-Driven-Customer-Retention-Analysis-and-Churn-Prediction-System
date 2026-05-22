import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline

from src.config import MODEL_PATH, RANDOM_STATE
from src.preprocessing import build_preprocessor, make_pipeline

warnings.filterwarnings("ignore", category=UserWarning)


def _optional_xgboost():
    try:
        from xgboost import XGBClassifier

        return XGBClassifier(
            n_estimators=250,
            learning_rate=0.05,
            max_depth=4,
            subsample=0.9,
            colsample_bytree=0.9,
            eval_metric="logloss",
            random_state=RANDOM_STATE,
        )
    except Exception:
        return GradientBoostingClassifier(random_state=RANDOM_STATE)


def evaluate_model(name, model, X_test, y_test):
    y_pred = model.predict(X_test)
    return {
        "Model": name,
        "Accuracy": accuracy_score(y_test, y_pred),
        "Precision": precision_score(y_test, y_pred, zero_division=0),
        "Recall": recall_score(y_test, y_pred, zero_division=0),
        "F1": f1_score(y_test, y_pred, zero_division=0),
        "ConfusionMatrix": confusion_matrix(y_test, y_pred).tolist(),
        "ClassificationReport": classification_report(y_test, y_pred, target_names=["No Churn", "Churn"], zero_division=0),
    }


def train_models(X, y):
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )
    preprocessor = build_preprocessor(X_train)

    models = {
        "Logistic Regression": LogisticRegression(max_iter=1500, class_weight="balanced", random_state=RANDOM_STATE),
        "Random Forest": RandomForestClassifier(n_estimators=250, class_weight="balanced", random_state=RANDOM_STATE),
        "Gradient Boosting / XGBoost": _optional_xgboost(),
    }

    metrics = []
    fitted_models = {}
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    for name, estimator in models.items():
        pipe = make_pipeline(preprocessor, estimator)
        pipe.fit(X_train, y_train)
        result = evaluate_model(name, pipe, X_test, y_test)
        result["CV_F1_Mean"] = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="f1").mean()
        metrics.append(result)
        fitted_models[name] = pipe

    metrics_df = pd.DataFrame(metrics).sort_values("F1", ascending=False)
    best_name = metrics_df.iloc[0]["Model"]
    best_model = fitted_models[best_name]

    tuned_model, tuning_score = tune_best_model(best_name, best_model, X_train, y_train)
    tuned_metrics = evaluate_model(f"Tuned {best_name}", tuned_model, X_test, y_test)
    tuned_metrics["CV_F1_Mean"] = tuning_score
    metrics_df = pd.concat([metrics_df, pd.DataFrame([tuned_metrics])], ignore_index=True).sort_values("F1", ascending=False)

    final_name = metrics_df.iloc[0]["Model"]
    final_model = tuned_model if final_name.startswith("Tuned") else fitted_models[final_name]

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(final_model, MODEL_PATH)

    return final_model, metrics_df, X_test, y_test


def tune_best_model(best_name: str, model: Pipeline, X_train, y_train):
    estimator = model.named_steps["model"]

    if "Logistic" in best_name:
        param_grid = {
            "model__C": [0.1, 0.5, 1.0, 2.0],
            "model__solver": ["lbfgs", "liblinear"],
        }
    elif "Random Forest" in best_name:
        param_grid = {
            "model__n_estimators": [200, 350],
            "model__max_depth": [None, 8, 12],
            "model__min_samples_leaf": [1, 3, 5],
        }
    elif estimator.__class__.__name__ == "XGBClassifier":
        param_grid = {
            "model__n_estimators": [150, 250],
            "model__max_depth": [3, 4],
            "model__learning_rate": [0.03, 0.06],
        }
    else:
        param_grid = {
            "model__n_estimators": [120, 200],
            "model__learning_rate": [0.03, 0.06],
            "model__max_depth": [2, 3],
        }

    grid = GridSearchCV(model, param_grid=param_grid, scoring="f1", cv=3, n_jobs=-1)
    grid.fit(X_train, y_train)
    return grid.best_estimator_, grid.best_score_


def get_feature_importance(model: Pipeline, top_n: int = 20) -> pd.DataFrame:
    preprocessor = model.named_steps["preprocessor"]
    feature_names = preprocessor.get_feature_names_out()
    estimator = model.named_steps["model"]

    if hasattr(estimator, "feature_importances_"):
        scores = estimator.feature_importances_
    elif hasattr(estimator, "coef_"):
        scores = np.abs(estimator.coef_[0])
    else:
        return pd.DataFrame(columns=["Feature", "Importance"])

    return (
        pd.DataFrame({"Feature": feature_names, "Importance": scores})
        .sort_values("Importance", ascending=False)
        .head(top_n)
        .reset_index(drop=True)
    )


def add_predictions(model: Pipeline, df, X):
    output = df.copy()
    probabilities = model.predict_proba(X)[:, 1] if hasattr(model, "predict_proba") else model.predict(X)
    predictions = (probabilities >= 0.5).astype(int)
    output["Churn_Probability"] = np.round(probabilities, 4)
    output["Churn_Prediction"] = np.where(predictions == 1, "Yes", "No")
    output["RiskSegment"] = pd.cut(
        output["Churn_Probability"],
        bins=[-0.01, 0.30, 0.60, 1.00],
        labels=["Low Risk", "Medium Risk", "High Risk"],
    )
    output["RevenueAtRisk"] = np.where(output["Churn_Prediction"].eq("Yes"), output["MonthlyCharges"] * 12, 0)
    return output
