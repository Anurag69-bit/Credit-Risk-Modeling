# Credit Risk Modeling: Predicting Loan Default Using Machine Learning

End-to-end, reproducible CRISP-DM machine learning pipeline for credit risk assessment — assessing loan applicant creditworthiness, handling severe class imbalance with custom SMOTE, benchmarking four classifiers, explaining risk drivers, and serving an interactive Loan Officer Web Dashboard.

> **Internship Assessment Project (BCS752 2026–27)**  
> **Author:** Anurag Sahu (B.Tech CSE, Kanpur Institute of Technology, Kanpur)  
> **Organization:** Codec Technologies Pvt. Ltd. (Data Analytics Internship – AICTE & ICAC Approved)

---

## Key Highlights
- **LendingClub-Style Dataset (`30,000 × 17`)**: `10.02%` default rate with monotonic default progression across grades `A–G` and realistic missingness (`emp_length`, `revol_util`, `dti`).
- **Strict Zero-Leakage Preprocessing**: Stratified `80:20` split first (`24,000` train / `6,000` test, `seed=42`), training-only median imputation, ordinal `grade` mapping (`A→0 .. G→6`), one-hot encoding (`home_ownership`, `purpose`), and training-only `StandardScaler`.
- **Custom SMOTE (`k=5`, `seed=42`)**: Implemented with NumPy and scikit-learn `NearestNeighbors`, applied strictly to the training set (`21,594 : 2,406` → `21,594 : 21,594`).
- **Four Classifiers + SMOTE Ablation**: Logistic Regression, Decision Tree, Random Forest, and Gradient Boosting evaluated on Accuracy, Precision, Recall, F1, and ROC-AUC.
- **Explainability & Diagnostics**: Permutation importance (`ROC-AUC` drop), standardized Logistic Regression coefficients, and per-applicant linear SHAP attribution.
- **Decision Threshold & Fairness Analysis**: Cost-sensitive threshold sweep (`FN = 5x`, `FP = 1x`) and group fairness audit across `home_ownership` and `purpose`.
- **Interactive Interfaces**: Single-applicant CLI scorer (`UC1`), Jupyter Notebook walkthrough, and zero-dependency Loan Officer Web Dashboard (`http://127.0.0.1:8501`).

---

## Benchmark Results (Untouched 6,000-Loan Test Set)

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| **Logistic Regression** | 0.7150 | 0.2125 | **0.6822** | 0.3241 | **0.7710** |
| Decision Tree | 0.8055 | 0.2136 | 0.3511 | 0.2656 | 0.7094 |
| Random Forest | 0.8017 | 0.2481 | 0.4825 | **0.3277** | 0.7541 |
| Gradient Boosting | **0.8935** | **0.4188** | 0.1631 | 0.2347 | 0.7512 |

### Effect of SMOTE
| Model | Training Data | Precision | Recall | F1 | ROC-AUC |
|---|---|---:|---:|---:|---:|
| Logistic Regression | Without SMOTE | 0.5745 | 0.0899 | 0.1554 | 0.7709 |
| Logistic Regression | With SMOTE | 0.2125 | **0.6822** | **0.3241** | **0.7710** |
| Random Forest | Without SMOTE | 0.6957 | 0.0266 | 0.0513 | 0.7580 |
| Random Forest | With SMOTE | 0.2481 | **0.4825** | **0.3277** | 0.7541 |

### Visual Outputs
| ROC Curves | Permutation Importance | Threshold Optimization |
|---|---|---|
| ![ROC Curves](outputs/figures/fig_6_3_1_roc_curves.png) | ![Permutation Importance](outputs/figures/fig_6_3_3_permutation_importance.png) | ![Threshold Optimization](outputs/figures/fig_7_1_threshold_optimization.png) |

---

## Project Structure
```text
├── data/
│   └── lending_data.csv              # 30,000 x 17 LendingClub-style dataset
├── notebooks/
│   └── credit_risk_modeling.ipynb    # Interactive CRISP-DM notebook walkthrough
├── src/
│   ├── config.py                     # Constants, schemas, seed=42 & model configs
│   ├── data_generator.py             # Reproducible synthetic dataset generator
│   ├── data_loader.py                # CSV loading, inspection & range checks
│   ├── preprocessor.py               # Leak-free split, imputation, encoding & scaling
│   ├── smote.py                      # Custom NumPy + NearestNeighbors SMOTE
│   ├── modeling.py                   # Training & bundle persistence (joblib)
│   ├── evaluation.py                 # Metrics, SMOTE ablation & diagnostic figures
│   ├── explainability.py             # Permutation importance & LR coefficients
│   ├── threshold_tuning.py           # Cost-sensitive & F1 threshold optimization
│   ├── fairness.py                   # Group fairness audit (home_ownership, purpose)
│   └── predictor.py                  # UC1 single-applicant risk scoring & attribution
├── scripts/
│   ├── run_pipeline.py               # End-to-end training, evaluation & exports
│   ├── predict_applicant.py          # Single-applicant CLI scorer (UC1)
│   └── dashboard_server.py           # Loan Officer Web Dashboard & REST API
├── tests/
│   └── test_validation.py            # Automated validation suite (V01–V08, UC1, Ch7)
├── outputs/
│   ├── figures/                      # Generated EDA, ROC, CM & threshold charts
│   ├── metrics/                      # CSV/JSON metric & audit reports
│   └── models/                       # Persisted model & preprocessor bundle
├── LICENSE
├── .gitignore
└── requirements.txt
```

---

## Setup & Usage

### 1. Clone & Install Dependencies
```bash
git clone https://github.com/Anurag69-bit/Credit-Risk-Modeling.git
cd Credit-Risk-Modeling
python -m venv .venv
```

Activate and install packages:
- **Windows (PowerShell):**
  ```powershell
  .\.venv\Scripts\python.exe -m pip install -r requirements.txt
  ```
- **macOS / Linux:**
  ```bash
  source .venv/bin/activate
  pip install -r requirements.txt
  ```

### 2. Run the Full Pipeline
```powershell
.\.venv\Scripts\python.exe scripts/run_pipeline.py
```
*(Pass `--data-path path/to/your_data.csv` to run on your own LendingClub-schema CSV, or `--regenerate-data` to recreate `data/lending_data.csv`.)*

### 3. Score a Single Loan Applicant (CLI)
```powershell
.\.venv\Scripts\python.exe scripts/predict_applicant.py --grade D --int-rate 18.5 --revol-util 82 --dti 29 --annual-inc 42000 --loan-amnt 18000 --threshold 0.45
```

### 4. Launch the Loan Officer Web Dashboard
```powershell
.\.venv\Scripts\python.exe scripts/dashboard_server.py
```
Then open **http://127.0.0.1:8501** in your browser.

### 5. Run the Automated Validation Suite
```powershell
.\.venv\Scripts\python.exe -m pytest -v
```

---

## License
Distributed under the [MIT License](LICENSE).
