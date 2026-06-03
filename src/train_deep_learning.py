"""Optional deep learning churn experiment."""

from __future__ import annotations

from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import CLEANED_DATA_FILE, MODELS_DIR, REPORTS_DIR, VISUALS_DIR
from src.utils import ensure_directory, print_section_header, save_figure


RANDOM_STATE = 42


def try_import_tensorflow():
    try:
        import tensorflow as tf  # type: ignore

        return tf
    except ModuleNotFoundError:
        print("TensorFlow is not installed. Install it with `pip install tensorflow` to run the deep learning experiment.")
        return None


def load_cleaned_dataset(path: Path = CLEANED_DATA_FILE) -> pd.DataFrame:
    return pd.read_csv(path)


def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    numeric_features = X.select_dtypes(include=["number"]).columns.tolist()
    categorical_features = X.select_dtypes(exclude=["number"]).columns.tolist()

    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="constant", fill_value="Missing")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_features),
            ("cat", categorical_transformer, categorical_features),
        ]
    )


def plot_history(history, output_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(history.history.get("loss", []), label="train_loss", color="#4C72B0")
    ax.plot(history.history.get("val_loss", []), label="val_loss", color="#DD8452")
    if "accuracy" in history.history:
        ax.plot(history.history.get("accuracy", []), label="train_accuracy", color="#55A868", linestyle="--")
    if "val_accuracy" in history.history:
        ax.plot(history.history.get("val_accuracy", []), label="val_accuracy", color="#C44E52", linestyle="--")
    ax.set_title("Deep Learning Training Curve")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Value")
    ax.legend()
    ax.grid(True, alpha=0.3)
    save_figure(fig, output_path)


def train_deep_learning() -> dict[str, float] | None:
    tf = try_import_tensorflow()
    if tf is None:
        return None

    ensure_directory(REPORTS_DIR)
    ensure_directory(MODELS_DIR)
    ensure_directory(VISUALS_DIR)
    print_section_header("DEEP LEARNING EXPERIMENT")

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

    preprocessor = build_preprocessor(X_train)
    X_train_proc = preprocessor.fit_transform(X_train)
    X_test_proc = preprocessor.transform(X_test)

    if hasattr(X_train_proc, "toarray"):
        X_train_proc = X_train_proc.toarray()
        X_test_proc = X_test_proc.toarray()

    model = tf.keras.Sequential(
        [
            tf.keras.layers.Input(shape=(X_train_proc.shape[1],)),
            tf.keras.layers.Dense(64, activation="relu"),
            tf.keras.layers.Dropout(0.3),
            tf.keras.layers.Dense(32, activation="relu"),
            tf.keras.layers.Dropout(0.2),
            tf.keras.layers.Dense(1, activation="sigmoid"),
        ]
    )
    model.compile(
        optimizer=tf.keras.optimizers.Adam(),
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )

    early_stopping = tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=5,
        restore_best_weights=True,
    )

    history = model.fit(
        X_train_proc,
        y_train,
        validation_split=0.2,
        epochs=50,
        batch_size=256,
        callbacks=[early_stopping],
        verbose=0,
    )

    y_prob = model.predict(X_test_proc, verbose=0).ravel()
    y_pred = (y_prob >= 0.5).astype(int)

    metrics = {
        "model": "deep_learning_mlp",
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred, zero_division=0),
        "recall": recall_score(y_test, y_pred, zero_division=0),
        "f1": f1_score(y_test, y_pred, zero_division=0),
        "roc_auc": roc_auc_score(y_test, y_prob),
        "epochs_ran": len(history.history.get("loss", [])),
    }

    pd.DataFrame([metrics]).to_csv(REPORTS_DIR / "deep_learning_metrics.csv", index=False)
    model.save(MODELS_DIR / "deep_learning_churn_model.keras")
    joblib.dump(preprocessor, MODELS_DIR / "deep_learning_preprocessor.joblib", compress=3)
    plot_history(history, VISUALS_DIR / "deep_learning_training_curve.png")

    print("Deep learning experiment complete.")
    print(pd.DataFrame([metrics]).to_string(index=False))
    print(f"Saved model to: {MODELS_DIR / 'deep_learning_churn_model.keras'}")
    print(f"Saved metrics to: {REPORTS_DIR / 'deep_learning_metrics.csv'}")
    print(f"Saved training curve to: {VISUALS_DIR / 'deep_learning_training_curve.png'}")
    return metrics


def main() -> None:
    train_deep_learning()


if __name__ == "__main__":
    main()
