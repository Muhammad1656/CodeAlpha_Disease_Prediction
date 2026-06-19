"""
predict.py
==========
Command-line inference script for predicting breast cancer diagnosis
(Malignant/High Risk vs. Benign/Healthy) from a single patient's 30
numerical feature measurements.

The script loads the persisted StandardScaler and best trained model
(both saved by train.py), applies the EXACT SAME scaling transformation
used during training, and prints a clear, human-readable risk verdict
along with the model's confidence probability.

Usage:
    # Using a comma-separated string of 30 values:
    python predict.py --features "17.99,10.38,122.8,1001.0,...(30 values total)"

    # Using a sample patient from the bundled dataset (for demo/testing):
    python predict.py --sample 0

Author: Senior Data Science / ML Engineering Team
Project: CodeAlpha_Disease_Prediction
"""

import argparse
import os
import sys

import joblib
import numpy as np

import config

# Deferred import of load_breast_cancer happens only inside the --sample
# code path, so a real prediction run with --features doesn't pay the
# (small) cost of loading the bundled dataset unnecessarily.


def parse_args() -> argparse.Namespace:
    """Parse and validate command-line arguments."""
    parser = argparse.ArgumentParser(
        description=(
            "Predict breast cancer diagnosis (Malignant/Benign) from a "
            "patient's 30 numerical feature measurements."
        )
    )
    input_group = parser.add_mutually_exclusive_group(required=True)
    input_group.add_argument(
        "--features", "-f", type=str,
        help=(
            f"Comma-separated string of exactly {config.NUM_FEATURES} numerical "
            "feature values, in the same order as the Breast Cancer Wisconsin "
            "(Diagnostic) dataset's feature columns."
        )
    )
    input_group.add_argument(
        "--sample", "-s", type=int,
        help=(
            "Use a sample patient by row index (0-568) from the bundled "
            "sklearn Breast Cancer dataset -- convenient for quick testing "
            "without needing to type out 30 numbers."
        )
    )
    parser.add_argument(
        "--model", "-m", type=str, default=config.BEST_MODEL_PATH,
        help=f"Path to the trained model .joblib file (default: {config.BEST_MODEL_PATH})."
    )
    parser.add_argument(
        "--scaler", type=str, default=config.SCALER_PATH,
        help=f"Path to the fitted StandardScaler .joblib file (default: {config.SCALER_PATH})."
    )
    return parser.parse_args()


def parse_feature_string(feature_string: str) -> np.ndarray:
    """
    Parse a comma-separated string of feature values into a validated
    numpy array of shape (1, 30).

    Args:
        feature_string: Comma-separated numerical values, e.g. "17.99,10.38,...".

    Returns:
        A numpy array of shape (1, config.NUM_FEATURES) and dtype float64.

    Raises:
        ValueError: If the string doesn't contain exactly NUM_FEATURES
            valid numbers.
    """
    raw_tokens = [token.strip() for token in feature_string.split(",")]

    if len(raw_tokens) != config.NUM_FEATURES:
        raise ValueError(
            f"Expected exactly {config.NUM_FEATURES} comma-separated feature "
            f"values, but got {len(raw_tokens)}. Please provide all 30 "
            "patient measurements in the correct order."
        )

    try:
        values = [float(token) for token in raw_tokens]
    except ValueError as exc:
        raise ValueError(
            "One or more feature values could not be parsed as numbers. "
            f"Please check your input for typos. Original error: {exc}"
        ) from exc

    return np.array(values, dtype=np.float64).reshape(1, -1)


def get_sample_patient(index: int) -> tuple:
    """
    Fetch a sample patient's features (and true label, for reference)
    from the bundled sklearn Breast Cancer dataset by row index.

    Args:
        index: Row index into the dataset (0-568).

    Returns:
        Tuple of (features, true_label) where features is a numpy array
        of shape (1, 30) and true_label is the integer ground-truth label
        (0=Malignant, 1=Benign), shown only as a reference/sanity-check.

    Raises:
        ValueError: If the index is out of range.
    """
    from sklearn.datasets import load_breast_cancer

    bunch = load_breast_cancer()
    n_samples = bunch.data.shape[0]

    if not (0 <= index < n_samples):
        raise ValueError(
            f"Sample index {index} is out of range. Valid range is "
            f"0 to {n_samples - 1} (inclusive)."
        )

    features = bunch.data[index].reshape(1, -1)
    true_label = int(bunch.target[index])
    return features, true_label


def load_artifacts(model_path: str, scaler_path: str):
    """
    Load the persisted model and scaler from disk.

    Args:
        model_path: Path to the trained model .joblib file.
        scaler_path: Path to the fitted StandardScaler .joblib file.

    Returns:
        Tuple of (model, scaler).

    Raises:
        FileNotFoundError: If either artifact is missing.
    """
    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"Trained model not found at '{model_path}'. "
            "Run `python train.py` first to train and save a model."
        )
    if not os.path.exists(scaler_path):
        raise FileNotFoundError(
            f"Fitted scaler not found at '{scaler_path}'. "
            "Run `python train.py` first to fit and save the scaler."
        )

    model = joblib.load(model_path)
    scaler = joblib.load(scaler_path)
    return model, scaler


def predict_diagnosis(model, scaler, features: np.ndarray) -> dict:
    """
    Apply the persisted scaler to raw features and run inference with
    the persisted model.

    Args:
        model: A fitted classifier exposing .predict() and .predict_proba().
        scaler: A fitted StandardScaler.
        features: Raw (unscaled) feature array of shape (1, 30).

    Returns:
        A dict with keys: 'predicted_label' (int), 'confidence' (float,
        0-100), 'message' (human-readable verdict string).

    Raises:
        ValueError: If `features` does not have exactly NUM_FEATURES columns.
    """
    if features.shape[1] != config.NUM_FEATURES:
        raise ValueError(
            f"Expected {config.NUM_FEATURES} features, but received "
            f"{features.shape[1]}. Cannot run inference with a mismatched "
            "feature count -- the scaler and model were both fit on "
            f"{config.NUM_FEATURES}-dimensional input."
        )

    # Apply the EXACT SAME scaling transformation used during training.
    # Using scaler.transform() (not fit_transform()) is critical here --
    # refitting the scaler on a single new patient would compute a
    # meaningless mean/std from one data point.
    features_scaled = scaler.transform(features)

    predicted_label = int(model.predict(features_scaled)[0])
    probabilities = model.predict_proba(features_scaled)[0]
    confidence = float(probabilities[predicted_label]) * 100.0

    message = (
        config.HIGH_RISK_MESSAGE
        if predicted_label == config.MALIGNANT_LABEL
        else config.HEALTHY_MESSAGE
    )

    return {
        "predicted_label": predicted_label,
        "confidence": confidence,
        "message": message,
    }


def main():
    """Run the end-to-end CLI prediction workflow."""
    args = parse_args()

    try:
        # 1. Resolve the input feature vector, from either source.
        true_label = None
        if args.features is not None:
            features = parse_feature_string(args.features)
        else:
            features, true_label = get_sample_patient(args.sample)

        # 2. Load model + scaler.
        model, scaler = load_artifacts(args.model, args.scaler)

        # 3. Run inference.
        result = predict_diagnosis(model, scaler, features)

        # 4. Display results.
        print("\n" + "=" * 50)
        print("  DISEASE PREDICTION RESULT")
        print("=" * 50)
        print(f"  Verdict:    {result['message']}")
        print(f"  Confidence: {result['confidence']:.2f}%")
        if true_label is not None:
            true_label_name = config.TARGET_NAMES[true_label]
            print(f"  (Reference -- true label for this sample: {true_label_name})")
        print("=" * 50 + "\n")

        if result["predicted_label"] == config.MALIGNANT_LABEL:
            print(
                "[NOTE] This is a screening tool output, NOT a clinical "
                "diagnosis. A 'High Risk' result should always be followed "
                "up with proper medical evaluation.\n"
            )

    except (FileNotFoundError, ValueError) as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        sys.exit(1)
    except Exception as exc:  # noqa: BLE001 -- top-level safety net by design.
        print(f"[ERROR] Unexpected failure during prediction: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
