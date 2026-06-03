"""Data cleaning pipeline for the telco churn project."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.config import CLEANED_DATA_FILE, RAW_DATA_FILE, REPORTS_DIR
from src.utils import clean_text_value, ensure_directory, print_section_header


YES_NO_SERVICE_COLUMNS = [
    "Partner",
    "Dependents",
    "PhoneService",
    "MultipleLines",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "PaperlessBilling",
]

CHURN_MAP = {
    "yes": 1,
    "y": 1,
    "churned": 1,
    "1": 1,
    "true": 1,
    "no": 0,
    "n": 0,
    "no churn": 0,
    "0": 0,
    "false": 0,
}


def load_raw_dataset(path: Path = RAW_DATA_FILE) -> pd.DataFrame:
    """Load the raw CSV."""
    return pd.read_csv(path)


def standardize_text_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Strip whitespace and standardize text values column-wise."""
    result = df.copy()
    for column in result.columns:
        if result[column].dtype == "object":
            result[column] = result[column].map(clean_text_value)
    return result


def clean_gender(series: pd.Series) -> pd.Series:
    mapping = {
        "female": "Female",
        "f": "Female",
        "male": "Male",
        "m": "Male",
        "man": "Male",
    }
    normalized = series.map(lambda x: clean_text_value(x))
    return normalized.map(lambda x: mapping.get(str(x).lower(), x) if pd.notna(x) else pd.NA)


def clean_senior_citizen(series: pd.Series) -> pd.Series:
    mapping = {
        "1": "Yes",
        "yes": "Yes",
        "0": "No",
        "no": "No",
        "not senior": "No",
    }
    normalized = series.map(lambda x: clean_text_value(x))
    return normalized.map(lambda x: mapping.get(str(x).lower(), x) if pd.notna(x) else pd.NA)


def clean_yes_no_service(series: pd.Series) -> pd.Series:
    mapping = {
        "true": "Yes",
        "y": "Yes",
        "yes": "Yes",
        "1": "Yes",
        "false": "No",
        "n": "No",
        "no": "No",
        "0": "No",
        "no internet service": "No",
        "no phone service": "No",
    }
    normalized = series.map(lambda x: clean_text_value(x))
    return normalized.map(lambda x: mapping.get(str(x).lower(), x) if pd.notna(x) else pd.NA)


def clean_contract(series: pd.Series) -> pd.Series:
    mapping = {"m-m": "Month-to-month"}
    normalized = series.map(lambda x: clean_text_value(x))
    return normalized.map(lambda x: mapping.get(str(x).lower(), x) if pd.notna(x) else pd.NA)


def clean_payment_method(series: pd.Series) -> pd.Series:
    mapping = {
        "bank transfer": "Bank transfer (automatic)",
        "bank transfer (automatic)": "Bank transfer (automatic)",
        "credit card": "Credit card (automatic)",
        "credit card (automatic)": "Credit card (automatic)",
        "electronic check": "Electronic check",
        "mailed check": "Mailed check",
    }
    normalized = series.map(lambda x: clean_text_value(x))
    return normalized.map(lambda x: mapping.get(str(x).lower(), x) if pd.notna(x) else pd.NA)


def clean_churn_target(series: pd.Series) -> pd.Series:
    normalized = series.map(lambda x: clean_text_value(x))
    return normalized.map(lambda x: CHURN_MAP.get(str(x).lower(), pd.NA) if pd.notna(x) else pd.NA)


def clean_numeric_columns(df: pd.DataFrame) -> pd.DataFrame:
    result = df.copy()
    result["tenure"] = pd.to_numeric(result["tenure"], errors="coerce")
    result.loc[(result["tenure"] < 0) | (result["tenure"] > 72), "tenure"] = np.nan

    result["MonthlyCharges"] = pd.to_numeric(result["MonthlyCharges"], errors="coerce")
    result.loc[(result["MonthlyCharges"] <= 0) | (result["MonthlyCharges"] > 300), "MonthlyCharges"] = np.nan

    result["TotalCharges"] = pd.to_numeric(result["TotalCharges"], errors="coerce")
    total_invalid = (result["TotalCharges"] < 0) | (result["TotalCharges"] > 21600)
    result.loc[total_invalid, "TotalCharges"] = np.nan

    return result


def enforce_service_consistency(df: pd.DataFrame) -> pd.DataFrame:
    """Resolve logical inconsistencies between service flags."""
    result = df.copy()

    internet_mask = result["InternetService"].eq("No")
    internet_addon_columns = [
        "OnlineSecurity",
        "OnlineBackup",
        "DeviceProtection",
        "TechSupport",
        "StreamingTV",
        "StreamingMovies",
    ]
    result.loc[internet_mask, internet_addon_columns] = "No"

    phone_mask = result["PhoneService"].eq("No")
    result.loc[phone_mask, "MultipleLines"] = "No"

    result["Churn"] = result["ChurnBinary"].map({1: "Yes", 0: "No"})
    return result


def apply_cleaning_rules(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Apply all cleaning rules and return a cleaned dataset."""
    result = standardize_text_columns(df)
    result["gender"] = clean_gender(result["gender"])
    result["SeniorCitizen"] = clean_senior_citizen(result["SeniorCitizen"])
    for column in YES_NO_SERVICE_COLUMNS:
        result[column] = clean_yes_no_service(result[column])
    result["Contract"] = clean_contract(result["Contract"])
    result["PaymentMethod"] = clean_payment_method(result["PaymentMethod"])
    result["ChurnBinary"] = clean_churn_target(result["Churn"])
    result = clean_numeric_columns(result)
    result = enforce_service_consistency(result)
    result = result.dropna(subset=["ChurnBinary"]).copy()
    result["ChurnBinary"] = result["ChurnBinary"].astype("int64")
    before_duplicates = len(result)
    result = result.drop_duplicates().copy()
    duplicates_dropped = before_duplicates - len(result)
    return result, duplicates_dropped


def build_cleaning_summary(before: pd.DataFrame, after: pd.DataFrame, duplicates_dropped: int) -> pd.DataFrame:
    """Create a compact summary of the cleaning impact."""
    internet_addon_columns = [
        "OnlineSecurity",
        "OnlineBackup",
        "DeviceProtection",
        "TechSupport",
        "StreamingTV",
        "StreamingMovies",
    ]
    remaining_invalid_tenure = int(after["tenure"].notna().astype(bool).sum() - after["tenure"].between(0, 72, inclusive="both").sum())
    remaining_invalid_monthly = int(after["MonthlyCharges"].notna().astype(bool).sum() - after["MonthlyCharges"].between(0, 300, inclusive="right").sum())
    remaining_invalid_total = int(after["TotalCharges"].notna().astype(bool).sum() - after["TotalCharges"].between(0, 21600, inclusive="both").sum())
    internet_inconsistency = int(
        after.loc[after["InternetService"].eq("No"), internet_addon_columns].eq("Yes").sum().sum()
    )
    phone_inconsistency = int(
        after.loc[after["PhoneService"].eq("No"), "MultipleLines"].eq("Yes").sum()
    )
    rows = [
        {"metric": "rows_before", "value": len(before)},
        {"metric": "rows_after", "value": len(after)},
        {"metric": "rows_removed", "value": len(before) - len(after)},
        {"metric": "duplicates_dropped", "value": duplicates_dropped},
        {"metric": "remaining_exact_duplicates", "value": int(after.duplicated().sum())},
        {"metric": "remaining_duplicate_customer_ids", "value": int(after["customerID"].duplicated().sum())},
        {"metric": "remaining_invalid_tenure", "value": remaining_invalid_tenure},
        {"metric": "remaining_invalid_monthly_charges", "value": remaining_invalid_monthly},
        {"metric": "remaining_invalid_total_charges", "value": remaining_invalid_total},
        {"metric": "internet_service_no_but_internet_addon_yes", "value": internet_inconsistency},
        {"metric": "phone_service_no_but_multiple_lines_yes", "value": phone_inconsistency},
        {
            "metric": "target_unknown_removed",
            "value": int(clean_churn_target(before["Churn"]).isna().sum()),
        },
        {
            "metric": "tenure_missing_after_cleaning",
            "value": int(after["tenure"].isna().sum()),
        },
        {
            "metric": "monthly_charges_missing_after_cleaning",
            "value": int(after["MonthlyCharges"].isna().sum()),
        },
        {
            "metric": "total_charges_missing_after_cleaning",
            "value": int(after["TotalCharges"].isna().sum()),
        },
    ]
    return pd.DataFrame(rows)


def clean_dataset() -> pd.DataFrame:
    """Run the cleaning workflow and save the processed dataset."""
    ensure_directory(REPORTS_DIR)
    print_section_header("DATA CLEANING")
    raw_df = load_raw_dataset()
    print(f"Before cleaning shape: {raw_df.shape}")

    cleaned_df, duplicates_dropped = apply_cleaning_rules(raw_df)
    print(f"After cleaning shape: {cleaned_df.shape}")

    summary = build_cleaning_summary(raw_df, cleaned_df, duplicates_dropped)
    summary_path = REPORTS_DIR / "cleaning_summary.csv"
    summary.to_csv(summary_path, index=False)

    CLEANED_DATA_FILE.parent.mkdir(parents=True, exist_ok=True)
    cleaned_df.to_csv(CLEANED_DATA_FILE, index=False)

    print("\nCleaning summary:")
    print(summary.to_string(index=False))
    print(f"\nSaved cleaned dataset to: {CLEANED_DATA_FILE}")
    print(f"Saved cleaning summary to: {summary_path}")
    return cleaned_df


def main() -> None:
    clean_dataset()


if __name__ == "__main__":
    main()
