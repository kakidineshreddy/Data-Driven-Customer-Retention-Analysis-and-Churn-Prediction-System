import numpy as np
import pandas as pd

from src.config import DATA_DIR, RAW_DATA_PATH, SYNTHETIC_DATA_PATH, RANDOM_STATE


def generate_synthetic_telco_data(n_customers: int = 7043) -> pd.DataFrame:
    """Create a Telco-like churn dataset when the original CSV is unavailable."""
    rng = np.random.default_rng(RANDOM_STATE)

    tenure = rng.integers(0, 73, n_customers)
    contract = rng.choice(["Month-to-month", "One year", "Two year"], n_customers, p=[0.55, 0.24, 0.21])
    internet = rng.choice(["DSL", "Fiber optic", "No"], n_customers, p=[0.35, 0.45, 0.20])
    payment = rng.choice(
        ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"],
        n_customers,
        p=[0.34, 0.23, 0.22, 0.21],
    )
    senior = rng.choice([0, 1], n_customers, p=[0.84, 0.16])
    partner = rng.choice(["Yes", "No"], n_customers, p=[0.48, 0.52])
    dependents = rng.choice(["Yes", "No"], n_customers, p=[0.30, 0.70])
    phone = rng.choice(["Yes", "No"], n_customers, p=[0.90, 0.10])
    paperless = rng.choice(["Yes", "No"], n_customers, p=[0.59, 0.41])

    online_security = np.where(internet == "No", "No internet service", rng.choice(["Yes", "No"], n_customers, p=[0.35, 0.65]))
    tech_support = np.where(internet == "No", "No internet service", rng.choice(["Yes", "No"], n_customers, p=[0.34, 0.66]))
    streaming_tv = np.where(internet == "No", "No internet service", rng.choice(["Yes", "No"], n_customers, p=[0.48, 0.52]))

    base_charge = 20 + (internet == "DSL") * 25 + (internet == "Fiber optic") * 55
    add_ons = (online_security == "Yes") * 7 + (tech_support == "Yes") * 8 + (streaming_tv == "Yes") * 11
    monthly_charges = np.round(base_charge + add_ons + rng.normal(0, 5, n_customers), 2)
    monthly_charges = np.clip(monthly_charges, 18, 120)
    total_charges = np.round(monthly_charges * tenure + rng.normal(0, 60, n_customers), 2)
    total_charges = np.where(tenure == 0, 0, np.clip(total_charges, 0, None))

    risk_score = (
        -1.25
        + 1.35 * (contract == "Month-to-month")
        - 0.85 * (contract == "Two year")
        + 0.75 * (internet == "Fiber optic")
        + 0.55 * (payment == "Electronic check")
        + 0.38 * senior
        + 0.45 * (paperless == "Yes")
        - 0.035 * tenure
        + 0.018 * (monthly_charges - 65)
        + 0.45 * (tech_support == "No")
        + 0.35 * (online_security == "No")
    )
    churn_probability = 1 / (1 + np.exp(-risk_score))
    churn = rng.binomial(1, churn_probability)

    df = pd.DataFrame(
        {
            "customerID": [f"CUST-{i:05d}" for i in range(1, n_customers + 1)],
            "gender": rng.choice(["Male", "Female"], n_customers),
            "SeniorCitizen": senior,
            "Partner": partner,
            "Dependents": dependents,
            "tenure": tenure,
            "PhoneService": phone,
            "MultipleLines": np.where(phone == "No", "No phone service", rng.choice(["Yes", "No"], n_customers)),
            "InternetService": internet,
            "OnlineSecurity": online_security,
            "OnlineBackup": np.where(internet == "No", "No internet service", rng.choice(["Yes", "No"], n_customers)),
            "DeviceProtection": np.where(internet == "No", "No internet service", rng.choice(["Yes", "No"], n_customers)),
            "TechSupport": tech_support,
            "StreamingTV": streaming_tv,
            "StreamingMovies": np.where(internet == "No", "No internet service", rng.choice(["Yes", "No"], n_customers)),
            "Contract": contract,
            "PaperlessBilling": paperless,
            "PaymentMethod": payment,
            "MonthlyCharges": monthly_charges,
            "TotalCharges": total_charges.astype(str),
            "Churn": np.where(churn == 1, "Yes", "No"),
        }
    )
    return df


def load_telco_data() -> pd.DataFrame:
    """Load the original Telco dataset, or generate a realistic synthetic fallback."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    if RAW_DATA_PATH.exists():
        return pd.read_csv(RAW_DATA_PATH)

    df = generate_synthetic_telco_data()
    df.to_csv(SYNTHETIC_DATA_PATH, index=False)
    return df
