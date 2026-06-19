"""
eda.py
======
Exploratory Data Analysis for the Breast Cancer Wisconsin (Diagnostic)
Dataset. Loads the dataset into a Pandas DataFrame, prints summary
statistics, and generates a correlation heatmap to visualize relationships
between the 30 numerical features and the diagnosis target.

Usage:
    python eda.py

Author: Senior Data Science / ML Engineering Team
Project: CodeAlpha_Disease_Prediction
"""

import sys

import matplotlib
matplotlib.use("Agg")  # Non-interactive backend -- safe for headless/CI runs.
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.datasets import load_breast_cancer

import config


def load_dataset_as_dataframe() -> pd.DataFrame:
    """
    Load the Breast Cancer Wisconsin (Diagnostic) Dataset directly from
    scikit-learn and assemble it into a single Pandas DataFrame.

    Returns:
        A DataFrame with 30 feature columns plus a 'diagnosis' column
        containing human-readable labels ('Malignant' / 'Benign') and a
        'target' column containing the raw integer encoding (0/1) used by
        scikit-learn, so the same DataFrame supports both human inspection
        and numeric analysis (e.g., the correlation heatmap).

    Raises:
        RuntimeError: If the dataset fails to load for any reason (this
            is extremely unlikely since it ships bundled with scikit-learn,
            but we guard against corrupted installs regardless).
    """
    try:
        bunch = load_breast_cancer()
    except Exception as exc:
        raise RuntimeError(
            f"Failed to load the Breast Cancer dataset from scikit-learn. "
            f"Original error: {exc}"
        ) from exc

    df = pd.DataFrame(bunch.data, columns=bunch.feature_names)
    df["target"] = bunch.target
    df["diagnosis"] = df["target"].map(config.TARGET_NAMES)

    return df


def print_summary_statistics(df: pd.DataFrame) -> None:
    """
    Print a concise, human-readable summary of the dataset to the console:
    shape, class balance, and basic descriptive statistics.

    Args:
        df: The full dataset DataFrame (as returned by
            load_dataset_as_dataframe).
    """
    print("=" * 60)
    print("  DATASET OVERVIEW -- Breast Cancer Wisconsin (Diagnostic)")
    print("=" * 60)
    print(f"Shape: {df.shape[0]} rows x {df.shape[1]} columns "
          f"({config.NUM_FEATURES} numerical features + target/diagnosis)")
    print("\nClass distribution:")
    print(df["diagnosis"].value_counts().to_string())
    print("\nMissing values per column (should all be 0):")
    missing_counts = df.isnull().sum()
    total_missing = missing_counts.sum()
    print(f"Total missing values across the dataset: {total_missing}")
    print("\nFirst 5 rows:")
    print(df.head().to_string())
    print("=" * 60 + "\n")


def plot_correlation_heatmap(df: pd.DataFrame,
                              save_path: str = config.CORRELATION_HEATMAP_PATH) -> None:
    """
    Generate and save a correlation heatmap of all numerical features
    (plus the binary target) to visualize linear relationships between
    features and with the diagnosis outcome.

    Args:
        df: The full dataset DataFrame (as returned by
            load_dataset_as_dataframe). Only numeric columns are used;
            the 'diagnosis' text column is dropped automatically.
        save_path: File path where the resulting PNG heatmap is saved.

    Raises:
        IOError: If the plot cannot be written to disk (e.g., due to
            permissions issues in the target directory).
    """
    # Drop the human-readable 'diagnosis' text column -- correlation is
    # only meaningful between numeric columns. 'target' (0/1) stays in,
    # since it lets us see at a glance which features correlate most
    # strongly with the diagnosis itself.
    numeric_df = df.drop(columns=["diagnosis"])
    correlation_matrix = numeric_df.corr()

    # A 31x31 matrix (30 features + target) is large -- size the figure
    # generously so feature name labels remain legible.
    fig, ax = plt.subplots(figsize=(22, 18))

    sns.heatmap(
        correlation_matrix,
        annot=False,        # Numeric annotations would be unreadable at this size.
        cmap="coolwarm",
        center=0,
        square=True,
        linewidths=0.3,
        cbar_kws={"shrink": 0.7, "label": "Pearson Correlation Coefficient"},
        ax=ax,
    )
    ax.set_title(
        "Feature Correlation Heatmap -- Breast Cancer Wisconsin (Diagnostic) Dataset",
        fontsize=16, fontweight="bold", pad=20
    )
    plt.xticks(rotation=90, fontsize=8)
    plt.yticks(rotation=0, fontsize=8)
    fig.tight_layout()

    try:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    except (IOError, OSError) as exc:
        plt.close(fig)
        raise IOError(
            f"Failed to save correlation heatmap to '{save_path}'. "
            f"Original error: {exc}"
        ) from exc

    plt.close(fig)
    print(f"[INFO] Correlation heatmap saved to: {save_path}")


def print_top_correlated_features(df: pd.DataFrame, top_n: int = 10) -> None:
    """
    Print the features most strongly correlated (by absolute value) with
    the diagnosis target -- a quick, actionable EDA insight beyond the
    full heatmap.

    Args:
        df: The full dataset DataFrame.
        top_n: Number of top correlated features to display.
    """
    numeric_df = df.drop(columns=["diagnosis"])
    target_correlations = numeric_df.corr()["target"].drop("target")
    top_features = target_correlations.abs().sort_values(ascending=False).head(top_n)

    print(f"Top {top_n} features most correlated with diagnosis (by |r|):")
    for feature_name in top_features.index:
        raw_corr = target_correlations[feature_name]
        print(f"  {feature_name:<28} r = {raw_corr:+.3f}")
    print()


def main():
    """Orchestrate the full EDA workflow end-to-end."""
    try:
        print("[INFO] Loading Breast Cancer Wisconsin (Diagnostic) Dataset ...")
        df = load_dataset_as_dataframe()

        print_summary_statistics(df)
        print_top_correlated_features(df)
        plot_correlation_heatmap(df)

        print("[DONE] EDA complete.")

    except RuntimeError as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        sys.exit(1)
    except IOError as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        sys.exit(1)
    except Exception as exc:  # noqa: BLE001 -- top-level safety net by design.
        print(f"[ERROR] Unexpected failure during EDA: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
