"""
train.py
========
Core training pipeline for the Disease Prediction project.

Pipeline:
    1. Load the Breast Cancer Wisconsin (Diagnostic) Dataset.
    2. Split into stratified train/test sets.
    3. Fit a StandardScaler on the TRAINING data only (to avoid data
       leakage) and persist it via joblib.
    4. Train a RandomForestClassifier and an XGBClassifier.
    5. Evaluate both models with a strong emphasis on RECALL for the
       malignant (disease-positive) class, since in a medical screening
       context a false negative is far more dangerous than a false
       positive.
    6. Select the best model (by recall, with accuracy as a tie-breaker),
       plot its confusion matrix, and persist it via joblib.

Usage:
    python train.py

Author: Senior Data Science / ML Engineering Team
Project: CodeAlpha_Disease_Prediction
"""

import sys

import joblib
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend -- safe for headless/CI runs.
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

import config


def load_and_split_data():
    """
    Load the Breast Cancer dataset and split it into stratified
    train/test sets per config.TEST_SIZE and config.RANDOM_STATE.

    Returns:
        Tuple of (X_train, X_test, y_train, y_test) as numpy arrays.

    Raises:
        RuntimeError: If the dataset fails to load.
    """
    try:
        bunch = load_breast_cancer()
    except Exception as exc:
        raise RuntimeError(
            f"Failed to load the Breast Cancer dataset from scikit-learn. "
            f"Original error: {exc}"
        ) from exc

    X, y = bunch.data, bunch.target

    print(f"[INFO] Dataset loaded: {X.shape[0]} samples, {X.shape[1]} features.")
    print(f"[INFO] Class balance -> Malignant: {np.sum(y == config.MALIGNANT_LABEL)}, "
          f"Benign: {np.sum(y == config.BENIGN_LABEL)}")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=config.TEST_SIZE,
        random_state=config.RANDOM_STATE,
        stratify=y if config.STRATIFY_SPLIT else None,
    )

    print(f"[INFO] Split -> train: {X_train.shape[0]} samples, "
          f"test: {X_test.shape[0]} samples.")

    return X_train, X_test, y_train, y_test


def scale_features(X_train: np.ndarray, X_test: np.ndarray):
    """
    Fit a StandardScaler on the TRAINING set only, then apply it to both
    the training and test sets. Fitting only on training data prevents
    test-set statistics from leaking into the scaling parameters (a
    subtle but common source of overly optimistic evaluation results).

    Args:
        X_train: Raw (unscaled) training feature matrix.
        X_test: Raw (unscaled) test feature matrix.

    Returns:
        Tuple of (X_train_scaled, X_test_scaled, scaler), where scaler is
        the fitted StandardScaler instance (already persisted to disk).
    """
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    joblib.dump(scaler, config.SCALER_PATH)
    print(f"[INFO] StandardScaler fitted on training data and saved to: {config.SCALER_PATH}")

    return X_train_scaled, X_test_scaled, scaler


def train_random_forest(X_train: np.ndarray, y_train: np.ndarray) -> RandomForestClassifier:
    """
    Train a RandomForestClassifier using hyperparameters from config.py.

    Args:
        X_train: Scaled training feature matrix.
        y_train: Training labels.

    Returns:
        A fitted RandomForestClassifier instance.
    """
    print("[INFO] Training RandomForestClassifier ...")
    model = RandomForestClassifier(
        n_estimators=config.RF_N_ESTIMATORS,
        max_depth=config.RF_MAX_DEPTH,
        min_samples_split=config.RF_MIN_SAMPLES_SPLIT,
        class_weight=config.RF_CLASS_WEIGHT,
        random_state=config.RANDOM_STATE,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)
    return model


def train_xgboost(X_train: np.ndarray, y_train: np.ndarray) -> XGBClassifier:
    """
    Train an XGBClassifier using hyperparameters from config.py.

    Args:
        X_train: Scaled training feature matrix.
        y_train: Training labels.

    Returns:
        A fitted XGBClassifier instance.
    """
    print("[INFO] Training XGBClassifier ...")
    model = XGBClassifier(
        n_estimators=config.XGB_N_ESTIMATORS,
        learning_rate=config.XGB_LEARNING_RATE,
        max_depth=config.XGB_MAX_DEPTH,
        subsample=config.XGB_SUBSAMPLE,
        colsample_bytree=config.XGB_COLSAMPLE_BYTREE,
        eval_metric=config.XGB_EVAL_METRIC,
        random_state=config.RANDOM_STATE,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)
    return model


def evaluate_model(model, X_test: np.ndarray, y_test: np.ndarray, model_name: str) -> dict:
    """
    Evaluate a trained model on the test set, with RECALL on the
    malignant (disease-positive) class as the headline medical-safety
    metric, alongside standard accuracy and a full classification report.

    Args:
        model: A fitted classifier exposing .predict().
        X_test: Scaled test feature matrix.
        y_test: True test labels.
        model_name: Human-readable name used in printed output.

    Returns:
        A dict with keys: 'model_name', 'accuracy', 'recall', 'y_pred',
        'report' (the classification_report string).
    """
    y_pred = model.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)
    # pos_label is set explicitly to the malignant class (encoded as 0 by
    # sklearn) -- recall_score defaults to treating label "1" as positive,
    # which would silently compute the WRONG recall (benign recall instead
    # of malignant recall) if left unspecified. This is exactly the kind
    # of silent bug that matters in medical ML code.
    recall = recall_score(y_test, y_pred, pos_label=config.POSITIVE_CLASS_LABEL)

    report = classification_report(
        y_test, y_pred,
        target_names=[config.TARGET_NAMES[0], config.TARGET_NAMES[1]],
    )

    print(f"\n{'-' * 60}")
    print(f"  {model_name} -- Evaluation Results")
    print(f"{'-' * 60}")
    print(f"Accuracy:                    {accuracy:.4f}")
    print(f"Recall (Malignant/Sensitivity): {recall:.4f}")
    print(f"\nFull Classification Report:\n{report}")

    return {
        "model_name": model_name,
        "model": model,
        "accuracy": accuracy,
        "recall": recall,
        "y_pred": y_pred,
        "report": report,
    }


def select_best_model(results: list) -> dict:
    """
    Select the best-performing model from a list of evaluation result
    dicts, prioritizing RECALL on the malignant class (per
    config.SELECTION_METRIC), with accuracy as a tie-breaker.

    Args:
        results: List of dicts as returned by evaluate_model().

    Returns:
        The single result dict corresponding to the best model.
    """
    best = max(results, key=lambda r: (r["recall"], r["accuracy"]))

    print(f"\n{'=' * 60}")
    print(f"  BEST MODEL SELECTED: {best['model_name']}")
    print(f"  (Selection criterion: highest {config.SELECTION_METRIC}, "
          f"accuracy as tie-breaker)")
    print(f"  Recall:   {best['recall']:.4f}")
    print(f"  Accuracy: {best['accuracy']:.4f}")
    print(f"{'=' * 60}\n")

    return best


def plot_confusion_matrix(y_test: np.ndarray, y_pred: np.ndarray, model_name: str,
                           save_path: str = config.CONFUSION_MATRIX_PATH) -> None:
    """
    Plot and save a confusion matrix for the best model's predictions,
    with explicit Malignant/Benign axis labels (not bare 0/1) so the plot
    is immediately interpretable by a non-technical stakeholder.

    Args:
        y_test: True test labels.
        y_pred: Predicted labels from the best model.
        model_name: Name of the model, used in the plot title.
        save_path: File path where the resulting PNG is saved.
    """
    # Explicit `labels=[0, 1]` ensures the matrix is always ordered
    # Malignant-then-Benign regardless of which labels happen to appear
    # in this particular y_test/y_pred pair.
    cm = confusion_matrix(y_test, y_pred, labels=[config.MALIGNANT_LABEL, config.BENIGN_LABEL])
    labels = [config.TARGET_NAMES[config.MALIGNANT_LABEL], config.TARGET_NAMES[config.BENIGN_LABEL]]

    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=labels, yticklabels=labels,
        cbar=False, ax=ax,
    )
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    ax.set_title(f"Confusion Matrix -- {model_name} (Best Model)", fontweight="bold")
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"[INFO] Confusion matrix plot saved to: {save_path}")


def plot_model_comparison(results: list,
                           save_path: str = config.MODEL_COMPARISON_PLOT_PATH) -> None:
    """
    Plot a side-by-side bar chart comparing Accuracy and Recall across
    all trained models, making the selection rationale visually obvious.

    Args:
        results: List of dicts as returned by evaluate_model().
        save_path: File path where the resulting PNG is saved.
    """
    model_names = [r["model_name"] for r in results]
    accuracies = [r["accuracy"] for r in results]
    recalls = [r["recall"] for r in results]

    x = np.arange(len(model_names))
    width = 0.35

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(x - width / 2, accuracies, width, label="Accuracy", color="#2563eb")
    ax.bar(x + width / 2, recalls, width, label="Recall (Malignant)", color="#dc2626")

    ax.set_ylabel("Score")
    ax.set_ylim(0, 1.05)
    ax.set_title("Model Comparison -- Accuracy vs. Recall", fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(model_names)
    ax.legend()
    ax.grid(axis="y", alpha=0.3)

    for i, (acc, rec) in enumerate(zip(accuracies, recalls)):
        ax.text(i - width / 2, acc + 0.01, f"{acc:.3f}", ha="center", fontsize=9)
        ax.text(i + width / 2, rec + 0.01, f"{rec:.3f}", ha="center", fontsize=9)

    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"[INFO] Model comparison plot saved to: {save_path}")


def main():
    """Orchestrate the full training pipeline end-to-end."""
    try:
        np.random.seed(config.RANDOM_STATE)

        # 1. Load and split data.
        X_train, X_test, y_train, y_test = load_and_split_data()

        # 2. Scale features (fit on train only).
        X_train_scaled, X_test_scaled, _ = scale_features(X_train, X_test)

        # 3. Train both models.
        rf_model = train_random_forest(X_train_scaled, y_train)
        xgb_model = train_xgboost(X_train_scaled, y_train)

        # 4. Evaluate both models.
        rf_results = evaluate_model(rf_model, X_test_scaled, y_test, "Random Forest")
        xgb_results = evaluate_model(xgb_model, X_test_scaled, y_test, "XGBoost")

        all_results = [rf_results, xgb_results]

        # 5. Select the best model by recall (accuracy as tie-breaker).
        best = select_best_model(all_results)

        # 6. Save individual models (useful for later comparison/debugging).
        joblib.dump(rf_model, config.RANDOM_FOREST_MODEL_PATH)
        joblib.dump(xgb_model, config.XGBOOST_MODEL_PATH)
        print(f"[INFO] Random Forest model saved to: {config.RANDOM_FOREST_MODEL_PATH}")
        print(f"[INFO] XGBoost model saved to: {config.XGBOOST_MODEL_PATH}")

        # 7. Save the best model + a human-readable provenance note.
        joblib.dump(best["model"], config.BEST_MODEL_PATH)
        with open(config.BEST_MODEL_INFO_PATH, "w", encoding="utf-8") as f:
            f.write(f"Best model: {best['model_name']}\n")
            f.write(f"Selection criterion: highest recall (malignant class), "
                    f"accuracy as tie-breaker\n")
            f.write(f"Recall:   {best['recall']:.4f}\n")
            f.write(f"Accuracy: {best['accuracy']:.4f}\n\n")
            f.write(best["report"])
        print(f"[INFO] Best model ('{best['model_name']}') saved to: {config.BEST_MODEL_PATH}")

        # 8. Generate plots.
        plot_confusion_matrix(y_test, best["y_pred"], best["model_name"])
        plot_model_comparison(all_results)

        print("[DONE] Training pipeline complete.")

    except RuntimeError as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        sys.exit(1)
    except Exception as exc:  # noqa: BLE001 -- top-level safety net by design.
        print(f"[ERROR] Unexpected failure during training: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
