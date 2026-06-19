"""
config.py
=========
Centralized configuration for the Disease Prediction from Medical Data
project. Every other module (eda.py, train.py, predict.py) imports its
constants from here -- this is the SINGLE SOURCE OF TRUTH for hyper-
parameters, paths, and dataset metadata.

Author: Senior Data Science / ML Engineering Team
Project: CodeAlpha_Disease_Prediction
"""

import os


# --------------------------------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_DIR = os.path.join(BASE_DIR, "models")
PLOT_DIR = os.path.join(BASE_DIR, "plots")

# Ensure these directories exist at import time so downstream scripts
# never crash on a missing folder.
os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(PLOT_DIR, exist_ok=True)

# --- Model / scaler artifact paths ---
SCALER_PATH = os.path.join(MODEL_DIR, "scaler.joblib")
RANDOM_FOREST_MODEL_PATH = os.path.join(MODEL_DIR, "random_forest_model.joblib")
XGBOOST_MODEL_PATH = os.path.join(MODEL_DIR, "xgboost_model.joblib")
BEST_MODEL_PATH = os.path.join(MODEL_DIR, "best_model.joblib")

# A small JSON-like text file recording which model was selected as best
# and why, so predict.py / a human reviewer can verify provenance later.
BEST_MODEL_INFO_PATH = os.path.join(MODEL_DIR, "best_model_info.txt")

# --- Plot output paths ---
CORRELATION_HEATMAP_PATH = os.path.join(PLOT_DIR, "correlation_heatmap.png")
CONFUSION_MATRIX_PATH = os.path.join(PLOT_DIR, "confusion_matrix_best_model.png")
MODEL_COMPARISON_PLOT_PATH = os.path.join(PLOT_DIR, "model_comparison.png")


# --------------------------------------------------------------------------
# 2. DATASET CONFIGURATION
# --------------------------------------------------------------------------
# The Breast Cancer Wisconsin (Diagnostic) Dataset, loaded directly via
# sklearn.datasets.load_breast_cancer -- no external CSV dependency.
#
# Target encoding (as defined by sklearn): 0 = malignant, 1 = benign.
# NOTE: This is the OPPOSITE of the intuitive "1 = disease present"
# convention, so we define explicit, human-readable label constants
# below and use them everywhere instead of bare 0/1 literals -- this
# avoids a classic and dangerous bug class in medical ML code.
TARGET_NAMES = {0: "Malignant", 1: "Benign"}
MALIGNANT_LABEL = 0   # "High Risk" -- the disease-positive class
BENIGN_LABEL = 1      # "Healthy"   -- the disease-negative class

# The positive class for recall/precision calculations in a medical
# screening context is the disease-positive class -- i.e. malignant.
# scikit-learn's classification_report / recall_score need to be told
# this explicitly via pos_label, since malignant is encoded as 0, not 1.
POSITIVE_CLASS_LABEL = MALIGNANT_LABEL

NUM_FEATURES = 30  # Number of input features in the Breast Cancer dataset.


# --------------------------------------------------------------------------
# 3. TRAIN/TEST SPLIT CONFIGURATION
# --------------------------------------------------------------------------
TEST_SIZE = 0.2
RANDOM_STATE = 42       # Reproducibility across numpy / sklearn / xgboost.

# Stratify the split on the target so the train/test sets preserve the
# original malignant:benign ratio -- crucial for a class-imbalanced
# medical dataset, and for getting a trustworthy recall estimate.
STRATIFY_SPLIT = True


# --------------------------------------------------------------------------
# 4. RANDOM FOREST HYPERPARAMETERS
# --------------------------------------------------------------------------
RF_N_ESTIMATORS = 200
RF_MAX_DEPTH = None          # Let trees grow fully; RF's bagging controls overfitting.
RF_MIN_SAMPLES_SPLIT = 2
RF_CLASS_WEIGHT = "balanced"  # Compensate for any class imbalance, boosting recall.


# --------------------------------------------------------------------------
# 5. XGBOOST HYPERPARAMETERS
# --------------------------------------------------------------------------
XGB_N_ESTIMATORS = 200
XGB_LEARNING_RATE = 0.05
XGB_MAX_DEPTH = 4
XGB_SUBSAMPLE = 0.8
XGB_COLSAMPLE_BYTREE = 0.8
XGB_EVAL_METRIC = "logloss"


# --------------------------------------------------------------------------
# 6. MODEL SELECTION CRITERION
# --------------------------------------------------------------------------
# Because this is a medical screening context, a False Negative (telling
# a sick patient they are healthy) is far more costly than a False
# Positive (flagging a healthy patient for further, harmless testing).
# We therefore select the "best" model primarily by RECALL on the
# malignant (disease-positive) class, using accuracy only as a tie-breaker
# when recall scores are equal.
SELECTION_METRIC = "recall"


# --------------------------------------------------------------------------
# 7. INFERENCE CONFIGURATION
# --------------------------------------------------------------------------
HIGH_RISK_MESSAGE = "Patient is High Risk (Malignant)"
HEALTHY_MESSAGE = "Patient is Healthy (Benign)"
