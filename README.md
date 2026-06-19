# CodeAlpha_Disease_Prediction

> A production-grade machine learning pipeline for predicting breast cancer diagnosis (Malignant vs. Benign) from structured medical data — built with a recall-first evaluation philosophy appropriate for medical screening applications.

![Python](https://img.shields.io/badge/Python-3.9%2B-blue)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.x-orange)
![XGBoost](https://img.shields.io/badge/XGBoost-1.x-green)
![License](https://img.shields.io/badge/License-MIT-lightgrey)

---

## 📌 Overview

This project implements an end-to-end **Disease Prediction** pipeline using the **Breast Cancer Wisconsin (Diagnostic) Dataset** (loaded directly via `sklearn.datasets.load_breast_cancer` — no external CSV files required). Two models — **Random Forest** and **XGBoost** — are trained, evaluated, and compared, with the better-performing model automatically selected and persisted for real-world inference.

### Why Recall Over Accuracy?

In a medical screening context, the two types of errors a model can make are **not equally costly**:

| Error Type | What it means | Consequence |
|---|---|---|
| **False Negative** | Model says "Healthy" but patient is actually Malignant | A sick patient goes undiagnosed and untreated — potentially fatal |
| **False Positive** | Model says "High Risk" but patient is actually Benign | Patient undergoes additional (harmless) testing, then is cleared |

A model can achieve high **accuracy** while still missing a dangerous number of true malignant cases — especially on an imbalanced dataset like this one (357 benign vs. 212 malignant samples), where a model could score well overall just by being good at recognizing the majority (benign) class.

**Recall (Sensitivity)** on the malignant class answers the question that actually matters clinically: *"Of all the patients who truly have the disease, how many did the model correctly catch?"* This project therefore selects its "best" model primarily by **recall on the malignant class**, using accuracy only as a tie-breaker — minimizing the far more dangerous False Negative error, even if it costs a small amount of precision (some healthy patients flagged for unnecessary but harmless follow-up).

> ⚠️ **Important caveat:** This is an educational/demonstration project, not a certified diagnostic tool. Any "High Risk" or "Healthy" output should be treated as a screening signal to prompt further professional medical evaluation — never as a standalone diagnosis.

---

## 🏗️ Architecture

### Project Structure

```
CodeAlpha_Disease_Prediction/
├── config.py              # Centralized hyperparameters, paths, label conventions
├── eda.py                  # Exploratory data analysis + correlation heatmap
├── train.py                 # Core training pipeline: scaling, training, evaluation, selection
├── predict.py              # CLI inference on new patient data
├── requirements.txt          # Python dependencies
├── README.md                # This file
├── models/                   # Saved scaler + model artifacts (.joblib) — created at runtime
└── plots/                    # EDA + evaluation plots (.png) — created at runtime
```

### Pipeline Flow

```
load_breast_cancer()
        │
        ▼
Train/Test Split (stratified, 80/20)
        │
        ▼
StandardScaler.fit_transform(X_train)  ──► saved as scaler.joblib
StandardScaler.transform(X_test)
        │
        ├──────────────┬──────────────┐
        ▼              ▼
RandomForestClassifier   XGBClassifier
        │              │
        ▼              ▼
Evaluate: Accuracy, Recall (Malignant), Classification Report
        │              │
        └──────┬───────┘
               ▼
   Select Best Model (by Recall, then Accuracy)
               │
               ▼
   Save best_model.joblib + Confusion Matrix + Comparison Plot
```

### Critical Implementation Detail: Label Encoding

scikit-learn's `load_breast_cancer()` encodes the target as `0 = malignant`, `1 = benign` — the **opposite** of the intuitive "1 = disease present" convention. This project defines explicit, named constants (`config.MALIGNANT_LABEL`, `config.BENIGN_LABEL`) and uses them everywhere instead of bare `0`/`1` literals, and explicitly passes `pos_label=config.MALIGNANT_LABEL` to `recall_score()` — avoiding a subtle but dangerous bug class where recall is silently computed for the wrong class.

---

## 🚀 Installation

### Prerequisites
- Python 3.9 or higher
- pip

### Steps

```bash
# 1. Clone the repository
git clone https://github.com/Muhammad1656/CodeAlpha_Disease_Prediction.git
cd CodeAlpha_Disease_Prediction

# 2. (Recommended) Create a virtual environment
python3 -m venv venv
source venv/bin/activate        # On Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt
```

No dataset download is required — the Breast Cancer Wisconsin dataset ships bundled with scikit-learn.

---

## 🎯 Usage

### 1. Exploratory Data Analysis

```bash
python eda.py
```

This prints dataset summary statistics (shape, class balance, missing values) and the features most correlated with diagnosis, then saves a full correlation heatmap to `plots/correlation_heatmap.png`.

### 2. Training the Models

```bash
python train.py
```

This will:
1. Load and stratified-split the dataset (80% train / 20% test).
2. Fit a `StandardScaler` on the training data only, and save it to `models/scaler.joblib`.
3. Train both `RandomForestClassifier` and `XGBClassifier`.
4. Evaluate both models, printing Accuracy, Recall (malignant class), and a full classification report for each.
5. Select the best model (highest recall, accuracy as tie-breaker) and save it to `models/best_model.joblib`.
6. Save a confusion matrix plot (`plots/confusion_matrix_best_model.png`) and a model comparison bar chart (`plots/model_comparison.png`).

**Example output:**
```
[INFO] Dataset loaded: 569 samples, 30 features.
[INFO] Class balance -> Malignant: 212, Benign: 357
...
------------------------------------------------------------
  XGBoost -- Evaluation Results
------------------------------------------------------------
Accuracy:                    0.9649
Recall (Malignant/Sensitivity): 0.9286
...
============================================================
  BEST MODEL SELECTED: XGBoost
============================================================
```

### 3. Predicting on New Patient Data

You can run inference in two ways:

**Option A — Provide 30 raw feature values directly:**

```bash
python predict.py --features "17.99,10.38,122.8,1001.0,0.1184,0.2776,0.3001,0.1471,0.2419,0.07871,1.095,0.9053,8.589,153.4,0.006399,0.04904,0.05373,0.01587,0.03003,0.006193,25.38,17.33,184.6,2019.0,0.1622,0.6656,0.7119,0.2654,0.4601,0.1189"
```

**Option B — Use a sample patient from the bundled dataset (for quick testing):**

```bash
python predict.py --sample 0
```

**Example output:**
```
==================================================
  DISEASE PREDICTION RESULT
==================================================
  Verdict:    Patient is High Risk (Malignant)
  Confidence: 96.11%
==================================================

[NOTE] This is a screening tool output, NOT a clinical diagnosis. ...
```

#### CLI Options

| Flag | Short | Description |
|---|---|---|
| `--features` | `-f` | Comma-separated string of exactly 30 patient feature values |
| `--sample` | `-s` | Row index (0-568) of a sample patient from the bundled dataset |
| `--model` | `-m` | Path to a trained `.joblib` model (default: `models/best_model.joblib`) |
| `--scaler` | — | Path to the fitted `.joblib` scaler (default: `models/scaler.joblib`) |

> Note: `--features` and `--sample` are mutually exclusive — provide exactly one.

---

## ⚙️ Configuration

All tunable parameters live in `config.py`, including:

```python
TEST_SIZE = 0.2
RANDOM_STATE = 42
RF_N_ESTIMATORS = 200
XGB_LEARNING_RATE = 0.05
XGB_N_ESTIMATORS = 200
SELECTION_METRIC = "recall"   # Best-model selection criterion
```

---

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| **scikit-learn** | Dataset loading, `StandardScaler`, `RandomForestClassifier`, train/test split, evaluation metrics |
| **XGBoost** | Gradient-boosted tree classifier |
| **Pandas** | Tabular data handling for EDA |
| **NumPy** | Array manipulation |
| **Matplotlib / Seaborn** | Correlation heatmap, confusion matrix, model comparison plots |
| **joblib** | Model and scaler persistence |

---

## 🧩 Troubleshooting

- **`FileNotFoundError: Trained model not found`** — Run `python train.py` before `python predict.py`.
- **`Expected exactly 30 comma-separated feature values`** — Double-check you've supplied all 30 measurements in the correct order, separated by commas with no missing values.
- **Low recall on malignant class** — Try adjusting `RF_CLASS_WEIGHT` or XGBoost's `scale_pos_weight` in `config.py`, or experiment with a custom classification threshold instead of the default 0.5.

---

## 📄 License

This project is released under the MIT License.
