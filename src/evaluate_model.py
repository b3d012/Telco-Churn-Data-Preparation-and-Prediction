"""Model evaluation and interpretation for the telco churn project."""

from __future__ import annotations

from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    RocCurveDisplay,
    confusion_matrix,
    f1_score,
    precision_score,
    precision_recall_curve,
    roc_auc_score,
    recall_score,
)
from sklearn.model_selection import train_test_split

from src.config import (
    CLEANED_DATA_FILE,
    FEATURE_IMPORTANCE_FILE,
    LOGISTIC_COEFFICIENTS_FILE,
    MODEL_INTERPRETATION_FILE,
    MODELS_DIR,
    VISUALS_DIR,
)
from src.train_model import RANDOM_STATE
from src.utils import ensure_directory, print_section_header, save_figure


def load_cleaned_dataset(path: Path = CLEANED_DATA_FILE) -> pd.DataFrame:
    return pd.read_csv(path)


def recreate_split(df: pd.DataFrame):
    y = df["ChurnBinary"].astype(int)
    X = df.drop(columns=["Churn", "ChurnBinary", "customerID"], errors="ignore")
    return train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=y,
    )


def save_confusion_matrix(y_test, y_pred) -> None:
    cm = confusion_matrix(y_test, y_pred)
    fig, ax = plt.subplots(figsize=(6, 5))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Not Churned", "Churned"])
    disp.plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_title("Confusion Matrix")
    save_figure(fig, VISUALS_DIR / "confusion_matrix.png")


def save_roc_curve(y_test, y_prob) -> None:
    fig, ax = plt.subplots(figsize=(6, 5))
    RocCurveDisplay.from_predictions(y_test, y_prob, ax=ax)
    ax.set_title("ROC Curve")
    save_figure(fig, VISUALS_DIR / "roc_curve.png")


def save_precision_recall_curve(y_test, y_prob) -> None:
    precision, recall, _ = precision_recall_curve(y_test, y_prob)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(recall, precision, color="#4C72B0")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Precision-Recall Curve")
    ax.grid(True, alpha=0.3)
    save_figure(fig, VISUALS_DIR / "precision_recall_curve.png")


def save_logistic_coefficients(pipeline, feature_names) -> None:
    model = pipeline.named_steps["model"]
    coefficients = pd.DataFrame(
        {
            "feature": feature_names,
            "coefficient": model.coef_.ravel(),
        }
    ).sort_values("coefficient", ascending=False)

    coefficients.to_csv(LOGISTIC_COEFFICIENTS_FILE, index=False)
    positive = coefficients[coefficients["coefficient"] > 0].nlargest(10, "coefficient").sort_values("coefficient")
    negative = coefficients[coefficients["coefficient"] < 0].nsmallest(10, "coefficient").sort_values("coefficient")
    top_coeffs = pd.concat([negative, positive], ignore_index=True)

    fig, ax = plt.subplots(figsize=(10, 8))
    colors = ["#DD8452" if value > 0 else "#4C72B0" for value in top_coeffs["coefficient"]]
    ax.barh(top_coeffs["feature"], top_coeffs["coefficient"], color=colors)
    ax.set_title("Top Logistic Regression Coefficients")
    ax.set_xlabel("Coefficient")
    ax.set_ylabel("Feature")
    save_figure(fig, VISUALS_DIR / "top_logistic_coefficients.png")


def save_feature_importance(pipeline, feature_names) -> None:
    model = pipeline.named_steps["model"]
    importances = pd.DataFrame(
        {
            "feature": feature_names,
            "importance": model.feature_importances_,
        }
    ).sort_values("importance", ascending=False)
    importances.to_csv(FEATURE_IMPORTANCE_FILE, index=False)

    top = importances.head(15).sort_values("importance")
    fig, ax = plt.subplots(figsize=(10, 8))
    ax.barh(top["feature"], top["importance"], color="#4C72B0")
    ax.set_title("Top Feature Importances")
    ax.set_xlabel("Importance")
    ax.set_ylabel("Feature")
    save_figure(fig, VISUALS_DIR / "feature_importance.png")


def write_interpretation(best_model_name: str, metrics: dict[str, float], key_points: list[str]) -> None:
    lines = [
        "# Model Interpretation",
        "",
        f"Best model: **{best_model_name}**",
        "",
        "## Test-set performance",
        "",
    ]
    for key, value in metrics.items():
        lines.append(f"- {key}: {value:.4f}")
    lines.extend(["", "## Key takeaways", ""])
    lines.extend([f"- {point}" for point in key_points])
    lines.extend(
        [
            "",
            "## Business interpretation",
            "",
            "The model is intended to help prioritize customers for retention outreach rather than replace business judgment.",
            "Features associated with higher churn risk should be reviewed alongside retention programs and customer support policies.",
        ]
    )
    MODEL_INTERPRETATION_FILE.write_text("\n".join(lines), encoding="utf-8")


def friendly_model_name(pipeline) -> str:
    name = pipeline.named_steps["model"].__class__.__name__
    mapping = {
        "LogisticRegression": "Logistic Regression",
        "RandomForestClassifier": "Random Forest",
        "GradientBoostingClassifier": "Gradient Boosting",
    }
    return mapping.get(name, name)


def evaluate_model() -> dict[str, object]:
    ensure_directory(VISUALS_DIR)
    print_section_header("MODEL EVALUATION")

    df = load_cleaned_dataset()
    _X_train, X_test, _y_train, y_test = recreate_split(df)
    best_model = joblib.load(MODELS_DIR / "best_churn_model.joblib")
    y_pred = best_model.predict(X_test)
    y_prob = best_model.predict_proba(X_test)[:, 1]

    save_confusion_matrix(y_test, y_pred)
    save_roc_curve(y_test, y_prob)
    save_precision_recall_curve(y_test, y_prob)

    best_model_name = friendly_model_name(best_model)
    feature_names = best_model.named_steps["preprocessor"].get_feature_names_out()

    metrics = {
        "accuracy": float(best_model.score(X_test, y_test)),
        "precision": float(precision_score(y_test, y_pred, zero_division=0)),
        "recall": float(recall_score(y_test, y_pred, zero_division=0)),
        "f1": float(f1_score(y_test, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_test, y_prob)),
    }

    key_points: list[str] = []
    if hasattr(best_model.named_steps["model"], "coef_"):
        save_logistic_coefficients(best_model, feature_names)
        coefficients = pd.read_csv(LOGISTIC_COEFFICIENTS_FILE)
        top_positive = coefficients[coefficients["coefficient"] > 0].sort_values("coefficient", ascending=False).head(5)
        top_negative = coefficients[coefficients["coefficient"] < 0].sort_values("coefficient", ascending=True).head(5)
        key_points.append(
            "Higher churn risk is associated with features that have the largest positive logistic coefficients."
        )
        key_points.append(
            "Lower churn risk is associated with features that have the most negative logistic coefficients."
        )
        write_interpretation(
            best_model_name,
            metrics,
            [
                f"Top positive coefficients: {', '.join(top_positive['feature'].tolist()) or 'None detected'}",
                f"Top negative coefficients: {', '.join(top_negative['feature'].tolist()) or 'None detected'}",
            ],
        )
    else:
        save_feature_importance(best_model, feature_names)
        importances = pd.read_csv(FEATURE_IMPORTANCE_FILE)
        top_features = importances.head(5)["feature"].tolist()
        key_points.append("Tree-based importance highlights the strongest drivers of churn risk in the trained model.")
        key_points.append(f"Top important features: {', '.join(top_features)}")
        write_interpretation(best_model_name, metrics, key_points)

    print(f"Best model: {best_model_name}")
    for metric_name, metric_value in metrics.items():
        print(f"{metric_name}: {metric_value:.4f}")
    print(f"Saved confusion matrix to: {VISUALS_DIR / 'confusion_matrix.png'}")
    print(f"Saved ROC curve to: {VISUALS_DIR / 'roc_curve.png'}")
    print(f"Saved precision-recall curve to: {VISUALS_DIR / 'precision_recall_curve.png'}")
    print(f"Saved model interpretation to: {MODEL_INTERPRETATION_FILE}")
    return {
        "best_model_name": best_model_name,
        "metrics": metrics,
    }


def main() -> None:
    evaluate_model()


if __name__ == "__main__":
    main()
