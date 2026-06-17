# 💳 Credit Risk Modeling

> Assess creditworthiness of loan applicants using machine learning — with SMOTE for class imbalance and SHAP for model explainability.

---

## 📁 Project Structure

```
credit-risk-model/
├── data/
│   ├── raw/                   # Original LendingClub CSVs (never modified)
│   └── processed/             # Cleaned, encoded, SMOTE-balanced data
├── notebooks/
│   ├── 01_EDA.ipynb           # Exploratory Data Analysis
│   ├── 02_Preprocessing.ipynb # Cleaning + SMOTE
│   ├── 03_Modeling.ipynb      # Train & evaluate models
│   └── 04_Explainability.ipynb# SHAP / LIME explanations
├── src/
│   ├── data/
│   │   ├── __init__.py
│   │   ├── loader.py          # Load & validate raw data
│   │   └── preprocessor.py    # Clean, encode, split
│   ├── features/
│   │   ├── __init__.py
│   │   └── engineer.py        # Feature engineering + SMOTE
│   ├── models/
│   │   ├── __init__.py
│   │   ├── train.py           # Train all models
│   │   └── evaluate.py        # Metrics, ROC, PR curves
│   ├── visualization/
│   │   ├── __init__.py
│   │   └── explainer.py       # SHAP + LIME plots
│   └── utils/
│       ├── __init__.py
│       └── helpers.py         # Logging, config loader
├── tests/
│   ├── test_loader.py
│   ├── test_preprocessor.py
│   └── test_models.py
├── reports/
│   └── figures/               # Saved plots (SHAP, ROC, etc.)
├── docs/
│   └── methodology.md         # Technical write-up
├── .gitignore
├── requirements.txt
├── config.yaml                # Central config (paths, hyperparams)
├── main.py                    # End-to-end pipeline runner
└── README.md
```

---

## ⚙️ Setup Instructions

### 1. Clone the Repo
```bash
git clone https://github.com/YOUR_USERNAME/credit-risk-model.git
cd credit-risk-model
```

### 2. Create Virtual Environment
```bash
python -m venv venv

# Windows
venv\Scripts\activate

# macOS/Linux
source venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Download the Dataset

**Option A — Kaggle CLI (recommended):**
```bash
pip install kaggle
# Place your kaggle.json API key in ~/.kaggle/
kaggle datasets download -d wordsforthewise/lending-club -p data/raw/ --unzip
```

**Option B — Manual:**
Download from https://www.kaggle.com/datasets/wordsforthewise/lending-club  
Place the CSV inside `data/raw/`.

---

## 🚀 Running the Pipeline

### Full Pipeline (single command)
```bash
python main.py
```

### Step by Step
```bash
python -m src.data.loader          # Load & validate raw data
python -m src.data.preprocessor    # Clean + encode
python -m src.features.engineer    # Feature engineering + SMOTE
python -m src.models.train         # Train all models
python -m src.models.evaluate      # Evaluate + save metrics
python -m src.visualization.explainer  # SHAP + LIME plots
```

### Jupyter Notebooks (exploration)
```bash
jupyter notebook notebooks/
```

---

## 🧠 Models Used

| Model | Library | Notes |
|---|---|---|
| Logistic Regression | scikit-learn | Baseline, interpretable |
| Decision Tree | scikit-learn | Visualizable rules |
| Random Forest | scikit-learn | Best out-of-box AUC |
| XGBoost | xgboost | Gradient boosting |
| LightGBM | lightgbm | Fast, high performance |

---

## ⚖️ Handling Class Imbalance

- **SMOTE** (Synthetic Minority Over-sampling Technique) via `imbalanced-learn`
- Applied **only on training data** after the train/test split
- Evaluated with **PR-AUC** (not just accuracy — avoids misleading scores on imbalanced sets)

---

## 🔍 Explainability

- **SHAP** — Global feature importance + local instance explanations
- **LIME** — Local surrogate model for individual predictions
- Plots saved to `reports/figures/`

---

## 📊 Key Metrics

- ROC-AUC
- PR-AUC (primary — handles imbalance)
- F1-Score, Precision, Recall
- Confusion Matrix
- KS Statistic (standard in credit risk)

---

## 🧪 Testing
```bash
pytest tests/ -v
```

---

## 🐙 Git Workflow

```bash
git add .
git commit -m "feat: initial project structure"
git push origin main
```

Suggested branch strategy:
- `main` — stable, production-ready
- `dev` — active development
- `feature/eda`, `feature/modeling`, etc.

---

## 📄 License
MIT
