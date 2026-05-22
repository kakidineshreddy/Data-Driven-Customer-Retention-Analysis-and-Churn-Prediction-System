import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import ID_COLUMN, TARGET


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    cleaned = df.copy()
    cleaned.columns = cleaned.columns.str.strip()

    if "TotalCharges" in cleaned.columns:
        cleaned["TotalCharges"] = pd.to_numeric(cleaned["TotalCharges"], errors="coerce")
        if "tenure" in cleaned.columns and "MonthlyCharges" in cleaned.columns:
            cleaned["TotalCharges"] = cleaned["TotalCharges"].fillna(cleaned["tenure"] * cleaned["MonthlyCharges"])
        cleaned["TotalCharges"] = cleaned["TotalCharges"].fillna(cleaned["TotalCharges"].median())

    for col in cleaned.select_dtypes(include="object").columns:
        cleaned[col] = cleaned[col].astype(str).str.strip()
        cleaned[col] = cleaned[col].replace({"": "Unknown", "nan": "Unknown"})

    cleaned = cleaned.drop_duplicates()
    return cleaned


def add_business_features(df: pd.DataFrame) -> pd.DataFrame:
    enriched = df.copy()
    enriched["TenureGroup"] = pd.cut(
        enriched["tenure"],
        bins=[-1, 12, 24, 48, 72],
        labels=["0-12 Months", "13-24 Months", "25-48 Months", "49-72 Months"],
    )
    enriched["MonthlyChargeBand"] = pd.cut(
        enriched["MonthlyCharges"],
        bins=[0, 35, 70, 100, 150],
        labels=["Low", "Medium", "High", "Premium"],
    )
    enriched["EstimatedAnnualRevenue"] = enriched["MonthlyCharges"] * 12
    enriched["CustomerLifetimeValue"] = enriched["MonthlyCharges"] * enriched["tenure"]
    return enriched


def split_features_target(df: pd.DataFrame):
    y = df[TARGET].map({"No": 0, "Yes": 1})
    drop_cols = [TARGET]
    if ID_COLUMN in df.columns:
        drop_cols.append(ID_COLUMN)
    X = df.drop(columns=drop_cols)
    return X, y


def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    categorical_features = X.select_dtypes(include=["object", "category"]).columns.tolist()
    numeric_features = X.select_dtypes(include=["int64", "float64", "int32", "float32"]).columns.tolist()

    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numeric_features),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical_features),
        ]
    )


def make_pipeline(preprocessor: ColumnTransformer, model) -> Pipeline:
    return Pipeline(steps=[("preprocessor", preprocessor), ("model", model)])
