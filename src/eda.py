import os

from src.config import OUTPUTS_DIR

os.environ.setdefault("MPLCONFIGDIR", str(OUTPUTS_DIR / ".matplotlib"))

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import seaborn as sns

from src.config import FIGURES_DIR


def _save_current_plot(name: str) -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / name, dpi=160, bbox_inches="tight")
    plt.close()


def run_eda(df):
    sns.set_theme(style="whitegrid")
    plot_df = df.copy()
    plot_df["ChurnFlag"] = plot_df["Churn"].eq("Yes").astype(int)

    plt.figure(figsize=(6, 4))
    sns.countplot(data=plot_df, x="Churn", hue="Churn", palette=["#2E86AB", "#C73E1D"], legend=False)
    plt.title("Churn Distribution")
    _save_current_plot("01_churn_distribution.png")

    plt.figure(figsize=(7, 4))
    sns.barplot(data=plot_df, x="Contract", y="ChurnFlag", hue="Contract", errorbar=None, palette="Set2", legend=False)
    plt.ylabel("Churn Rate")
    plt.title("Churn Rate by Contract Type")
    _save_current_plot("02_churn_by_contract.png")

    plt.figure(figsize=(7, 4))
    sns.boxplot(data=plot_df, x="Churn", y="MonthlyCharges", hue="Churn", palette=["#2E86AB", "#C73E1D"], legend=False)
    plt.title("Monthly Charges by Churn")
    _save_current_plot("03_monthly_charges_by_churn.png")

    plt.figure(figsize=(7, 4))
    sns.histplot(data=plot_df, x="tenure", hue="Churn", bins=30, kde=True, palette=["#2E86AB", "#C73E1D"])
    plt.title("Tenure Distribution by Churn")
    _save_current_plot("04_tenure_by_churn.png")

    plt.figure(figsize=(7, 4))
    sns.barplot(
        data=plot_df,
        x="InternetService",
        y="ChurnFlag",
        hue="InternetService",
        errorbar=None,
        palette="Set3",
        legend=False,
    )
    plt.ylabel("Churn Rate")
    plt.title("Churn Rate by Internet Service")
    _save_current_plot("05_churn_by_internet_service.png")

    numeric = plot_df.select_dtypes(include=["number"]).copy()
    plt.figure(figsize=(8, 5))
    sns.heatmap(numeric.corr(), annot=True, cmap="RdBu_r", center=0, fmt=".2f")
    plt.title("Correlation Heatmap")
    _save_current_plot("06_correlation_heatmap.png")
