"""Project-wide configuration and path helpers."""

from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
NOTEBOOKS_DIR = BASE_DIR / "notebooks"
MODELS_DIR = BASE_DIR / "models"
REPORTS_DIR = BASE_DIR / "reports"
VISUALS_DIR = BASE_DIR / "visuals"

RAW_DATA_FILE = RAW_DATA_DIR / "telco_customer_data_v2.csv"
CLEANED_DATA_FILE = PROCESSED_DATA_DIR / "telco_churn_cleaned.csv"
AUDIT_SUMMARY_FILE = REPORTS_DIR / "data_audit_summary.csv"
EDA_SUMMARY_FILE = REPORTS_DIR / "eda_summary.csv"
MODEL_METRICS_FILE = REPORTS_DIR / "model_metrics.csv"
STATISTICAL_TESTS_FILE = REPORTS_DIR / "statistical_tests.csv"
MODEL_INTERPRETATION_FILE = REPORTS_DIR / "model_interpretation.md"
LOGISTIC_COEFFICIENTS_FILE = REPORTS_DIR / "logistic_regression_coefficients.csv"
FEATURE_IMPORTANCE_FILE = REPORTS_DIR / "feature_importance.csv"
