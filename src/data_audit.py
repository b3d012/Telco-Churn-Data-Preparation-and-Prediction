"""Raw data auditing for the telco churn project."""

from __future__ import annotations

import matplotlib.pyplot as plt
import pandas as pd
from pandas.api.types import is_string_dtype

from src.config import AUDIT_SUMMARY_FILE, RAW_DATA_FILE, REPORTS_DIR, VISUALS_DIR
from src.utils import ensure_directory, print_section_header, save_figure


NUMERIC_COLUMNS = ["tenure", "MonthlyCharges", "TotalCharges"]


def load_raw_dataset(path: Path = RAW_DATA_FILE) -> pd.DataFrame:
    """Load the raw CSV exactly as stored in the repository."""
    return pd.read_csv(path)


def build_audit_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Create a compact audit summary table."""
    total_rows = len(df)
    rows: list[dict[str, object]] = [
        {"category": "dataset", "metric": "rows", "count": total_rows, "pct": 100.0},
        {"category": "dataset", "metric": "columns", "count": df.shape[1], "pct": None},
        {"category": "dataset", "metric": "duplicates", "count": int(df.duplicated().sum()), "pct": None},
    ]

    missing_counts = df.isna().sum()
    for column, count in missing_counts.items():
        rows.append(
            {
                "category": "missing_values",
                "metric": column,
                "count": int(count),
                "pct": round((count / total_rows) * 100, 4) if total_rows else None,
            }
        )

    tenure = pd.to_numeric(df["tenure"], errors="coerce")
    monthly = pd.to_numeric(df["MonthlyCharges"], errors="coerce")
    total = pd.to_numeric(df["TotalCharges"], errors="coerce")

    issue_rows = [
        ("numeric_issue", "negative_tenure", int((tenure < 0).sum())),
        ("numeric_issue", "tenure_gt_72", int((tenure > 72).sum())),
        ("numeric_issue", "negative_monthly_charges", int((monthly < 0).sum())),
        ("numeric_issue", "monthly_charges_gt_300", int((monthly > 300).sum())),
        ("numeric_issue", "total_charges_conversion_problems", int(total.isna().sum())),
        ("numeric_issue", "negative_total_charges", int((total < 0).sum())),
        ("numeric_issue", "total_charges_gt_21600", int((total > 21600).sum())),
    ]
    for category, metric, count in issue_rows:
        rows.append({"category": category, "metric": metric, "count": count, "pct": None})

    return pd.DataFrame(rows)


def save_missing_values_plot(df: pd.DataFrame) -> Path:
    """Save a missing-values bar plot."""
    missing_counts = df.isna().sum().sort_values(ascending=False)
    missing_counts = missing_counts[missing_counts > 0]

    fig, ax = plt.subplots(figsize=(12, 6))
    if missing_counts.empty:
        ax.text(0.5, 0.5, "No missing values detected", ha="center", va="center", fontsize=12)
        ax.set_axis_off()
    else:
        missing_counts.plot(kind="bar", color="#4C72B0", ax=ax)
        ax.set_title("Missing Values by Column")
        ax.set_xlabel("Column")
        ax.set_ylabel("Missing Count")
        ax.tick_params(axis="x", rotation=45)
    return save_figure(fig, VISUALS_DIR / "missing_values.png")


def print_categorical_uniques(df: pd.DataFrame) -> None:
    """Print unique values for categorical columns."""
    categorical_columns = [
        column for column in df.columns if is_string_dtype(df[column]) and column != "customerID"
    ]
    for column in categorical_columns:
        values = sorted(df[column].dropna().astype(str).str.strip().unique().tolist())
        preview = values[:30]
        print(f"{column} ({len(values)} unique): {preview}")


def print_numeric_issue_summary(df: pd.DataFrame) -> None:
    """Print numeric quality issue counts."""
    tenure = pd.to_numeric(df["tenure"], errors="coerce")
    monthly = pd.to_numeric(df["MonthlyCharges"], errors="coerce")
    total = pd.to_numeric(df["TotalCharges"], errors="coerce")

    print(f"Negative tenure: {(tenure < 0).sum()}")
    print(f"Tenure > 72: {(tenure > 72).sum()}")
    print(f"Negative MonthlyCharges: {(monthly < 0).sum()}")
    print(f"MonthlyCharges > 300: {(monthly > 300).sum()}")
    print(f"TotalCharges conversion problems: {total.isna().sum()}")
    print(f"Negative TotalCharges: {(total < 0).sum()}")
    print(f"TotalCharges > 21600: {(total > 21600).sum()}")


def run_data_audit() -> pd.DataFrame:
    """Run the data audit workflow and persist artifacts."""
    ensure_directory(REPORTS_DIR)
    ensure_directory(VISUALS_DIR)

    print_section_header("DATA AUDIT")
    df = load_raw_dataset()
    print(f"Shape: {df.shape}")
    print("\nColumns:")
    print(df.columns.tolist())
    print("\nData types:")
    print(df.dtypes)
    print(f"\nMissing values total: {int(df.isna().sum().sum())}")
    print(f"Duplicate rows: {int(df.duplicated().sum())}")

    print_section_header("NUMERIC QUALITY CHECKS")
    print_numeric_issue_summary(df)

    print_section_header("CATEGORICAL UNIQUE VALUES")
    print_categorical_uniques(df)

    summary = build_audit_summary(df)
    summary.to_csv(AUDIT_SUMMARY_FILE, index=False)
    save_missing_values_plot(df)
    print(f"\nSaved audit summary to: {AUDIT_SUMMARY_FILE}")
    print(f"Saved missing-values plot to: {VISUALS_DIR / 'missing_values.png'}")
    return summary


def main() -> None:
    run_data_audit()


if __name__ == "__main__":
    main()
