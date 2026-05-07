# Credit Card Fraud Detection using XGBoost and Explainable AI

### End-to-End Machine Learning Pipeline for Financial Fraud Classification

![Python](https://img.shields.io/badge/Python-3.10-3776AB?style=flat-square&logo=python&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-2.0-FF6600?style=flat-square&logo=xgboost&logoColor=white)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-1.4-F7931E?style=flat-square&logo=scikit-learn&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.32-FF4B4B?style=flat-square&logo=streamlit&logoColor=white)
![SHAP](https://img.shields.io/badge/SHAP-Explainability-8A2BE2?style=flat-square)
![License](https://img.shields.io/badge/License-MIT-green?style=flat-square)

---

## Table of Contents

- [Project Overview](#project-overview)
- [Business Problem](#business-problem)
- [Project Objectives](#project-objectives)
- [Dataset Information](#dataset-information)
- [ML Workflow](#ml-workflow)
- [Technologies Used](#technologies-used)
- [Model Performance](#model-performance)
- [Explainability](#explainability)
- [Deployment](#deployment)
- [Project Structure](#project-structure)
- [Future Improvements](#future-improvements)
- [Conclusion](#conclusion)

---

## Project Overview

Credit card fraud causes billions of dollars in losses globally each year, making automated fraud detection a critical component of any modern financial system. This project delivers a production-ready, end-to-end machine learning pipeline that identifies fraudulent credit card transactions from anonymised transaction data.

The pipeline addresses the full spectrum of an applied ML problem: exploratory data analysis, anti-leakage preprocessing, baseline benchmarking, gradient-boosted tree modelling, cross-validated evaluation, hyperparameter optimisation, and SHAP-based model explainability. The final model is serialised and served through an interactive Streamlit application.

> **Dataset:** [ULB Credit Card Fraud Detection — Kaggle](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)  
> **Transactions:** 284,807 total · 492 fraudulent (≈ 0.17%)

---

## Business Problem

### Class Imbalance

The dataset exhibits a severe **580:1 class imbalance** — legitimate transactions overwhelmingly dominate the label space. A naive classifier that predicts every transaction as legitimate achieves over 99% accuracy while catching zero fraud. This makes standard accuracy a degenerate metric for this problem, and demands the use of recall-weighted evaluation, probability calibration, and decision threshold tuning.

### Asymmetric Cost Structure

The cost of misclassification is not symmetric in fraud detection:

| Error Type | Description | Business Impact |
|---|---|---|
| **False Negative** | Fraud transaction classified as legitimate | Direct financial loss; cardholder trust failure |
| **False Positive** | Legitimate transaction flagged as fraud | Friction, declined payments, customer dissatisfaction |

The model is therefore optimised to **maximise Recall** (minimise missed fraud) subject to maintaining an operationally acceptable Precision floor, as defined by the business cost matrix.

---

## Project Objectives

| Objective | Target |
|---|---|
| Accurately classify fraudulent transactions | High Recall on the minority class |
| Maximise discrimination across all thresholds | ROC-AUC ≥ 0.95 |
| Provide interpretable, auditable predictions | SHAP feature attribution per prediction |
| Validate generalisation beyond a single split | Low-variance 5-fold cross-validation |

---

## Dataset Information

| Feature | Type | Description |
|---|---|---|
| `Time` | Continuous | Seconds elapsed since the first transaction in the dataset |
| `V1` – `V28` | Continuous | PCA-derived principal components — original features withheld for privacy |
| `Amount` | Continuous | Transaction value in EUR; not PCA-transformed |
| `Class` | Binary | Target variable: `1` = Fraud, `0` = Legitimate |

**Key Characteristics:**
- All features except `Amount` and `Time` are the result of a PCA transformation applied by the data provider to protect cardholder privacy — raw features are not available.
- The dataset is **complete** (no missing values) and requires no imputation.
- `Amount` exhibits severe right-skewness with legitimate high-value outliers, necessitating robust scaling.
- Class imbalance ratio: approximately **580:1**.

---

## ML Workflow

The pipeline follows a strict, production-oriented structure. Every design decision is documented with engineering rationale to prevent data leakage and ensure honest, reproducible evaluation.

```
Raw Data
    │
    ├── Exploratory Data Analysis
    │       ├── Class imbalance profiling
    │       ├── Amount distribution analysis
    │       ├── Pearson correlation screening
    │       ├── Class-conditioned KDE distributions
    │       └── Bivariate scatter analysis (V14 × V17)
    │
    ├── Data Preprocessing
    │       ├── Duplicate record removal
    │       └── Missing value audit (none found)
    │
    ├── Train / Validation / Test Split (Stratified)
    │       ├── Test set: 15%  — held out, touched once
    │       ├── Validation set: ~13% — used for tuning only
    │       └── Train set: ~72% — model fitting
    │
    ├── Feature Scaling
    │       └── RobustScaler on Amount (fit on train only — no leakage)
    │
    ├── Baseline Model — Logistic Regression
    │       └── class_weight='balanced'
    │
    ├── Threshold Analysis
    │       └── Decision threshold tuning (Precision–Recall trade-off)
    │
    ├── XGBoost Classifier
    │       └── scale_pos_weight for imbalance handling
    │
    ├── Feature Importance
    │       └── Gain-based XGBoost importance scores
    │
    ├── Cross-Validation
    │       └── 5-fold StratifiedKFold on training set
    │
    ├── Hyperparameter Tuning
    │       └── GridSearchCV (ROC-AUC scoring)
    │
    ├── Final Evaluation
    │       └── Single evaluation on held-out test set
    │
    └── SHAP Explainability
            └── TreeExplainer — exact feature attribution
```

### Anti-Leakage Discipline

- `RobustScaler` is fitted **exclusively on the training set** and applied to validation and test sets.
- The test set is evaluated **exactly once**, after all tuning decisions are finalised on the validation set.
- Stratified splits are used throughout to preserve the class imbalance ratio across all partitions.

---

## Technologies Used

| Library | Purpose |
|---|---|
| **Python 3.10** | Core language |
| **Pandas** | Data manipulation and feature engineering |
| **NumPy** | Numerical operations |
| **Scikit-learn** | Preprocessing, baseline modelling, cross-validation, hyperparameter search |
| **XGBoost** | Primary gradient-boosted tree classifier |
| **Matplotlib** | Custom visualisations |
| **Seaborn** | Statistical plots and class-conditioned distributions |
| **SHAP** | Model explainability and feature attribution |
| **Joblib** | Model and scaler serialisation |
| **Streamlit** | Interactive deployment interface |

---

## Model Performance

Final model evaluation on the **held-out test set** (touched once, after all tuning):

| Metric | Score |
|---|---|
| **Precision** | 0.92 |
| **Recall** | 0.76 |
| **F1-Score** | 0.83 |
| **ROC-AUC** | 0.967 |

**Notes:**
- **Precision of 0.92** — 92% of flagged transactions are genuinely fraudulent, keeping the false-alert burden on analysts low.
- **Recall of 0.76** — the model catches 76% of all fraudulent transactions in the test set.
- **ROC-AUC of 0.967** — near-perfect discrimination power across all decision thresholds, confirming the model generalises well beyond the default 0.5 threshold.
- All metrics are reported on stratified, never-seen-during-training data.

---

## Explainability

### Why Explainability Matters

In regulated financial environments, deploying a black-box model is not acceptable. Fraud analysts need to understand **why** a specific transaction was flagged; compliance teams need auditable model behaviour; and engineering teams need confidence that the model is exploiting genuine fraud signal — not spurious correlations.

### SHAP (SHapley Additive exPlanations)

SHAP provides game-theoretic feature attribution grounded in cooperative game theory. For each prediction, it assigns every feature a contribution value (positive = pushes toward fraud, negative = pushes toward legitimate).

**Implementation:** `shap.TreeExplainer` is used for XGBoost, computing **exact** SHAP values using the tree structure — no approximations or sampling.

**Key outputs:**
- **Summary plot** — global feature importance ranked by mean absolute SHAP value, with directional colour-coding.
- **Individual explanations** — per-transaction attribution, showing which features drove the fraud score for that specific case.

**Finding:** Features identified as high-signal in EDA (V14, V17, V12, V10) consistently rank at the top of the SHAP importance plot, providing three-way validation: Pearson correlation → XGBoost gain importance → SHAP attribution.

---

## Deployment

### Streamlit Application

The trained model is served as an interactive web application using **Streamlit**, allowing users to:
- Input transaction feature values manually or upload a CSV batch.
- View the real-time fraud probability score.
- Inspect SHAP feature attribution for each individual prediction.
- Adjust the decision threshold interactively to explore the Precision–Recall trade-off.

### Model Serialisation

Both the trained model and the fitted scaler are persisted together using **Joblib**:

```python
import joblib

# Serialise model and scaler
joblib.dump(best_xgb, 'fraud_xgb_model.joblib')
joblib.dump(scaler,   'robust_scaler.joblib')

# Load at inference time
model  = joblib.load('fraud_xgb_model.joblib')
scaler = joblib.load('robust_scaler.joblib')
```

> Saving the scaler alongside the model is mandatory. Deploying the model without the matching scaler would produce incorrect `Amount` values at inference time, silently degrading performance without raising errors.

---

## Project Structure

```
credit-card-fraud-detection/
│
├── data/
│   └── creditcard.csv                  # Raw dataset (not tracked by git)
│
├── notebooks/
│   └── credit_card_fraud_pipeline.ipynb  # Full end-to-end notebook
│
├── src/
│   ├── preprocessing.py                # Scaling, splitting utilities
│   ├── train.py                        # Model training pipeline
│   ├── evaluate.py                     # Evaluation and threshold analysis
│   └── explain.py                      # SHAP explainability utilities
│
├── models/
│   ├── fraud_xgb_model.joblib          # Serialised XGBoost model
│   └── robust_scaler.joblib            # Fitted RobustScaler
│
├── app/
│   └── streamlit_app.py               # Streamlit deployment interface
│
├── reports/
│   └── figures/                        # EDA and evaluation plots
│
├── requirements.txt
├── .gitignore
└── README.md
```

---

## Future Improvements

| Improvement | Description |
|---|---|
| **Real-time scoring API** | Wrap the model in a FastAPI REST endpoint for low-latency inference |
| **Ensemble models** | Benchmark LightGBM and CatBoost; evaluate stacking with the XGBoost model |
| **SMOTE / hybrid resampling** | Compare oversampling strategies against the `scale_pos_weight` approach |
| **Temporal validation** | Evaluate on a future time window to simulate real deployment drift |
| **Feature engineering** | Cyclic encoding of `Time`; velocity features (transaction rate per card per hour) |
| **Live monitoring** | Data drift detection and model performance dashboards using Evidently AI |
| **Docker containerisation** | Package the Streamlit app and model server into a reproducible Docker image |

---

## Conclusion

This project delivers a complete, production-oriented fraud detection system built on rigorous ML engineering principles. The pipeline demonstrates disciplined anti-leakage practices, honest evaluation on a strictly held-out test set, and model transparency through SHAP explainability.

The final XGBoost model achieves a ROC-AUC of **0.967** on unseen data — strong evidence of genuine generalisation rather than overfitting. With a Precision of 0.92 and Recall of 0.76, the model is capable of catching the majority of fraud cases while keeping the false-alert rate low enough for operational deployment.

The integration of SHAP explainability ensures the system meets the auditability requirements of regulated financial environments, making it suitable not just as a research artefact but as a foundation for a real-world fraud detection product.

---

*Built by عبدالرحمن — Machine Learning Engineer*  
*Dataset: ULB Machine Learning Group — Kaggle Credit Card Fraud Detection*
