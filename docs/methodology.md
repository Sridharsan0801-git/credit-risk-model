# Technical Methodology

## Problem Statement

Predicting whether a loan applicant will default — a binary classification task on the LendingClub dataset (~2.26M rows, 150+ features).

---

## Data

**Source:** LendingClub (2007–2018), available on Kaggle.

**Target construction:** `loan_status` is mapped to a binary label:
- `1` (Default): Charged Off, Default, Late (31–120 days)
- `0` (Good Loan): Fully Paid

Rows with ambiguous status ("Current", "In Grace Period") are excluded to prevent label noise.

---

## Class Imbalance

Roughly **80% good loans / 20% defaults** in the cleaned dataset. Standard accuracy is misleading here — a model that predicts "good loan" for everyone achieves ~80% accuracy but is useless.

**Approach:**
- Apply **SMOTE** (Synthetic Minority Over-sampling Technique) on training data only
- Primary evaluation metric: **PR-AUC** (Precision-Recall AUC), not ROC-AUC
- Report **KS statistic** — industry-standard for credit scorecards

---

## Feature Engineering

Beyond raw LendingClub features, we derive:
- `loan_to_income` = loan_amnt / annual_inc
- `dti_bucket` = binned DTI ratio
- `revol_util_clipped` = revolving utilization capped at 100%

---

## Models

| Model | Key Strength | Scaling Needed |
|---|---|---|
| Logistic Regression | Interpretable baseline | Yes |
| Decision Tree | Visualizable rules | No |
| Random Forest | Robust, low variance | No |
| XGBoost | High performance | No |
| LightGBM | Fast, handles large data | No |

---

## Explainability

**SHAP (SHapley Additive exPlanations)**
- Global: Which features matter most across all predictions?
- Local: Why did this specific applicant get a high/low risk score?

**LIME (Local Interpretable Model-Agnostic Explanations)**
- Fits a local linear model around a single prediction
- Useful for auditing individual loan decisions

---

## Evaluation Metrics

| Metric | Why It Matters |
|---|---|
| PR-AUC | Primary metric — handles imbalance correctly |
| ROC-AUC | Overall discrimination ability |
| KS Statistic | Industry-standard credit risk metric |
| F1 (default class) | Balance of precision and recall on bad loans |
| Confusion Matrix | Understand false positive vs false negative trade-offs |

---

## Limitations

- LendingClub data has **survivorship bias** — only issued loans are visible
- Some features (last payment date) are **future leakage** and must be excluded
- SMOTE generates synthetic samples that may not reflect real applicant profiles
- Model thresholds should be calibrated for the specific business cost of false positives vs false negatives
