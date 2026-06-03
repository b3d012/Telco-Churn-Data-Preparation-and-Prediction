"""Exploratory data analysis for the telco churn project."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from src.config import CLEANED_DATA_FILE, EDA_SUMMARY_FILE, REPORTS_DIR, VISUALS_DIR
from src.utils import ensure_directory, print_section_header, save_figure


TENURE_BINS = [0, 12, 24, 36, 48, 60, 72]
TENURE_LABELS = ["0-12", "13-24", "25-36", "37-48", "49-60", "61-72"]


def load_cleaned_dataset(path: Path = CLEANED_DATA_FILE) -> pd.DataFrame:
    """Load the cleaned modeling dataset."""
    return pd.read_csv(path)


def prepare_eda_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Add derived fields used in visual analysis."""
    result = df.copy()
    result["tenure_group"] = pd.cut(
        result["tenure"],
        bins=TENURE_BINS,
        labels=TENURE_LABELS,
        include_lowest=True,
        right=True,
    )
    return result


def save_churn_distribution(df: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(7, 5))
    churn_counts = df["ChurnBinary"].value_counts().sort_index()
    labels = ["Not Churned", "Churned"]
    ax.bar(labels, churn_counts.reindex([0, 1], fill_value=0), color=["#4C72B0", "#DD8452"])
    ax.set_title("Churn Distribution")
    ax.set_xlabel("Outcome")
    ax.set_ylabel("Customer Count")
    save_figure(fig, VISUALS_DIR / "churn_distribution.png")


def save_countplot(df: pd.DataFrame, x: str, filename: str, title: str) -> None:
    fig, ax = plt.subplots(figsize=(9, 5))
    sns.countplot(data=df, x=x, hue="ChurnBinary", ax=ax, palette=["#4C72B0", "#DD8452"])
    ax.set_title(title)
    ax.set_xlabel(x)
    ax.set_ylabel("Customer Count")
    ax.legend(title="Churn", labels=["Not Churned", "Churned"])
    ax.tick_params(axis="x", rotation=20)
    save_figure(fig, VISUALS_DIR / filename)


def save_monthly_charges_boxplot(df: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(8, 5))
    plot_df = df.copy()
    plot_df["ChurnLabel"] = plot_df["ChurnBinary"].map({0: "Not Churned", 1: "Churned"})
    sns.boxplot(
        data=plot_df,
        x="ChurnLabel",
        y="MonthlyCharges",
        hue="ChurnLabel",
        legend=False,
        ax=ax,
        palette={"Not Churned": "#4C72B0", "Churned": "#DD8452"},
    )
    ax.set_title("Monthly Charges by Churn")
    ax.set_xlabel("Churn")
    ax.set_ylabel("Monthly Charges")
    save_figure(fig, VISUALS_DIR / "monthly_charges_by_churn.png")


def save_correlation_heatmap(df: pd.DataFrame) -> None:
    numeric_df = df[["tenure", "MonthlyCharges", "TotalCharges", "ChurnBinary"]].copy()
    corr = numeric_df.corr(numeric_only=True)
    fig, ax = plt.subplots(figsize=(7, 5))
    sns.heatmap(corr, annot=True, cmap="Blues", fmt=".2f", ax=ax, square=True)
    ax.set_title("Numeric Correlation Heatmap")
    save_figure(fig, VISUALS_DIR / "correlation_heatmap_numeric.png")


def build_summary_table(df: pd.DataFrame) -> pd.DataFrame:
    """Create a small EDA summary table."""
    grouped = df.groupby("ChurnBinary")[["tenure", "MonthlyCharges", "TotalCharges"]].mean().round(2)
    grouped = grouped.rename(index={0: "not_churned", 1: "churned"})
    rows = [
        {"metric": "rows", "value": len(df)},
        {"metric": "churn_rate_pct", "value": round(df["ChurnBinary"].mean() * 100, 2)},
        {"metric": "avg_tenure", "value": round(df["tenure"].mean(), 2)},
        {"metric": "avg_monthly_charges", "value": round(df["MonthlyCharges"].mean(), 2)},
        {"metric": "avg_total_charges", "value": round(df["TotalCharges"].mean(), 2)},
        {"metric": "mean_tenure_not_churned", "value": float(grouped.loc["not_churned", "tenure"])},
        {"metric": "mean_tenure_churned", "value": float(grouped.loc["churned", "tenure"])},
        {"metric": "mean_monthly_not_churned", "value": float(grouped.loc["not_churned", "MonthlyCharges"])},
        {"metric": "mean_monthly_churned", "value": float(grouped.loc["churned", "MonthlyCharges"])},
        {"metric": "mean_total_not_churned", "value": float(grouped.loc["not_churned", "TotalCharges"])},
        {"metric": "mean_total_churned", "value": float(grouped.loc["churned", "TotalCharges"])},
    ]
    return pd.DataFrame(rows)


def run_eda() -> pd.DataFrame:
    """Run the EDA workflow and save outputs."""
    ensure_directory(REPORTS_DIR)
    ensure_directory(VISUALS_DIR)

    print_section_header("EDA")
    df = prepare_eda_frame(load_cleaned_dataset())
    print(f"Loaded cleaned dataset: {df.shape}")

    save_churn_distribution(df)
    save_countplot(df, "Contract", "churn_by_contract.png", "Churn by Contract Type")
    save_countplot(df, "tenure_group", "churn_by_tenure_group.png", "Churn by Tenure Group")
    save_monthly_charges_boxplot(df)
    save_countplot(df, "PaymentMethod", "churn_by_payment_method.png", "Churn by Payment Method")
    save_countplot(df, "TechSupport", "churn_by_tech_support.png", "Churn by Tech Support")
    save_countplot(df, "OnlineSecurity", "churn_by_online_security.png", "Churn by Online Security")
    save_correlation_heatmap(df)

    summary = build_summary_table(df)
    summary.to_csv(EDA_SUMMARY_FILE, index=False)
    print(f"Saved EDA summary to: {EDA_SUMMARY_FILE}")
    return summary


def main() -> None:
    run_eda()


if __name__ == "__main__":
    main()
