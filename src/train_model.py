"""Model training for the telco churn project."""

from __future__ import annotations

from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import CLEANED_DATA_FILE, MODELS_DIR, MODEL_METRICS_FILE, REPORTS_DIR
from src.utils import ensure_directory, print_section_header


RANDOM_STATE = 42


def load_cleaned_dataset(path: Path = CLEANED_DATA_FILE) -> pd.DataFrame:
    return pd.read_csv(path)


def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    numeric_features = X.select_dtypes(include=["number"]).columns.tolist()
    categorical_features = X.select_dtypes(exclude=["number"]).columns.tolist()

    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="constant", fill_value="Missing")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_features),
            ("cat", categorical_transformer, categorical_features),
        ]
    )
    return preprocessor


def build_models() -> dict[str, object]:
    return {
        "logistic_regression": LogisticRegression(max_iter=1000, class_weight="balanced", random_state=RANDOM_STATE),
        "random_forest": RandomForestClassifier(
            n_estimators=200,
            random_state=RANDOM_STATE,
            n_jobs=-1,
            class_weight="balanced_subsample",
        ),
        "gradient_boosting": GradientBoostingClassifier(random_state=RANDOM_STATE),
    }


def evaluate_pipeline(model: Pipeline, X_test: pd.DataFrame, y_test: pd.Series) -> dict[str, float]:
    predictions = model.predict(X_test)
    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(X_test)[:, 1]
    else:
        probabilities = model.decision_function(X_test)
    return {
        "accuracy": accuracy_score(y_test, predictions),
        "precision": precision_score(y_test, predictions, zero_division=0),
        "recall": recall_score(y_test, predictions, zero_division=0),
        "f1": f1_score(y_test, predictions, zero_division=0),
        "roc_auc": roc_auc_score(y_test, probabilities),
    }


def train_models() -> pd.DataFrame:
    ensure_directory(MODELS_DIR)
    ensure_directory(REPORTS_DIR)
    print_section_header("MODEL TRAINING")

    df = load_cleaned_dataset()
    y = df["ChurnBinary"].astype(int)
    X = df.drop(columns=["Churn", "ChurnBinary", "customerID"], errors="ignore")

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    models = build_models()
    results: list[dict[str, object]] = []
    best_model_name = None
    best_model_score = -1.0
    best_pipeline: Pipeline | None = None

    for model_name, estimator in models.items():
        preprocessor = build_preprocessor(X_train)
        pipeline = Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                ("model", estimator),
            ]
        )
        pipeline.fit(X_train, y_train)
        metrics = evaluate_pipeline(pipeline, X_test, y_test)
        results.append({"model": model_name, **metrics})

        model_path = MODELS_DIR / f"{model_name}.joblib"
        joblib.dump(pipeline, model_path, compress=3)

        if metrics["roc_auc"] > best_model_score:
            best_model_score = metrics["roc_auc"]
            best_model_name = model_name
            best_pipeline = pipeline

    metrics_df = pd.DataFrame(results).sort_values("roc_auc", ascending=False).reset_index(drop=True)
    metrics_df.to_csv(MODEL_METRICS_FILE, index=False)

    if best_pipeline is not None and best_model_name is not None:
        joblib.dump(best_pipeline, MODELS_DIR / "best_churn_model.joblib", compress=3)
        print("\nBest model:")
        best_row = metrics_df.loc[metrics_df["model"] == best_model_name].iloc[0]
        print(best_row.to_string())

    print(f"\nSaved model metrics to: {MODEL_METRICS_FILE}")
    print(f"Saved model artifacts to: {MODELS_DIR}")
    return metrics_df


def main() -> None:
    train_models()


if __name__ == "__main__":
    main()
