"""Statistical analysis for the telco churn project."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, mannwhitneyu, normaltest

from src.config import CLEANED_DATA_FILE, REPORTS_DIR, STATISTICAL_TESTS_FILE
from src.utils import ensure_directory, print_section_header


CHI_SQUARE_COLUMNS = [
    "Contract",
    "PaymentMethod",
    "TechSupport",
    "OnlineSecurity",
    "InternetService",
    "PaperlessBilling",
    "SeniorCitizen",
]

NUMERIC_COLUMNS = ["tenure", "MonthlyCharges", "TotalCharges"]


def load_cleaned_dataset(path: Path = CLEANED_DATA_FILE) -> pd.DataFrame:
    return pd.read_csv(path)


def chi_square_test(df: pd.DataFrame, column: str) -> dict[str, object]:
    subset = df[[column, "ChurnBinary"]].dropna()
    contingency = pd.crosstab(subset[column], subset["ChurnBinary"])
    chi2, p_value, dof, _ = chi2_contingency(contingency)
    return {
        "test_type": "chi_square",
        "variable": column,
        "statistic": chi2,
        "p_value": p_value,
        "dof": dof,
        "method": "Chi-square test of independence",
    }


def numeric_comparison_test(df: pd.DataFrame, column: str) -> dict[str, object]:
    churned = df.loc[df["ChurnBinary"] == 1, column].dropna()
    not_churned = df.loc[df["ChurnBinary"] == 0, column].dropna()

    churned_normal = len(churned) >= 8 and normaltest(churned).pvalue > 0.05
    not_churned_normal = len(not_churned) >= 8 and normaltest(not_churned).pvalue > 0.05
    use_mann_whitney = not (churned_normal and not_churned_normal)

    if use_mann_whitney:
        statistic, p_value = mannwhitneyu(churned, not_churned, alternative="two-sided")
        method = "Mann-Whitney U"
    else:
        statistic = float(churned.mean() - not_churned.mean())
        p_value = np.nan
        method = "Mean difference"

    return {
        "test_type": "numeric_comparison",
        "variable": column,
        "statistic": statistic,
        "p_value": p_value,
        "dof": None,
        "method": method,
        "median_churned": churned.median(),
        "median_not_churned": not_churned.median(),
        "mean_churned": churned.mean(),
        "mean_not_churned": not_churned.mean(),
    }


def interpret_results(results: pd.DataFrame) -> None:
    significant = results[results["p_value"].notna() & (results["p_value"] < 0.05)].copy()
    if significant.empty:
        print("No statistically significant relationships were detected at alpha = 0.05.")
        return

    strongest = significant.sort_values("p_value").head(3)
    print("\nStrongest statistically significant relationships:")
    for _, row in strongest.iterrows():
        p_value = row["p_value"]
        p_text = "< 1e-300" if p_value == 0 else f"{p_value:.4g}"
        print(f"- {row['variable']}: p = {p_text} ({row['method']})")


def run_statistical_analysis() -> pd.DataFrame:
    ensure_directory(REPORTS_DIR)
    print_section_header("STATISTICAL ANALYSIS")

    df = load_cleaned_dataset()
    results: list[dict[str, object]] = []

    for column in CHI_SQUARE_COLUMNS:
        if column in df.columns:
            results.append(chi_square_test(df, column))

    for column in NUMERIC_COLUMNS:
        if column in df.columns:
            results.append(numeric_comparison_test(df, column))

    results_df = pd.DataFrame(results)
    results_df.to_csv(STATISTICAL_TESTS_FILE, index=False)
    print(f"Saved statistical tests to: {STATISTICAL_TESTS_FILE}")
    interpret_results(results_df)
    return results_df


def main() -> None:
    run_statistical_analysis()


if __name__ == "__main__":
    main()
