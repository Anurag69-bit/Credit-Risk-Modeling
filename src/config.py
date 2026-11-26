"""Configuration constants, schema definitions, and model hyperparameters."""

from pathlib import Path

RANDOM_SEED = 42

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
DEFAULT_DATA_PATH = DATA_DIR / "lending_data.csv"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
FIGURES_DIR = OUTPUTS_DIR / "figures"
METRICS_DIR = OUTPUTS_DIR / "metrics"
MODELS_DIR = OUTPUTS_DIR / "models"
MODEL_ARTIFACT_PATH = MODELS_DIR / "credit_risk_bundle.joblib"

# Dataset dimensions and missing value specifications (Section 5.2)
N_ROWS = 30_000
TARGET_DEFAULT_RATE = 0.10
MISSING_COUNTS = {
    "emp_length": 1157,
    "revol_util": 309,
    "dti": 139,
}

# Column definitions (Table 4.2, 16 attributes + 1 target = 17 columns)
NUMERIC_COLUMNS = [
    "loan_amnt",
    "term",
    "int_rate",
    "installment",
    "emp_length",
    "annual_inc",
    "dti",
    "delinq_2yrs",
    "inq_last_6mths",
    "open_acc",
    "total_acc",
    "revol_util",
    "loan_to_income",
]

ORDINAL_GRADE_COLUMN = "grade"
GRADE_ORDER = ["A", "B", "C", "D", "E", "F", "G"]
GRADE_MAP = {g: i for i, g in enumerate(GRADE_ORDER)}

ONE_HOT_COLUMNS = ["home_ownership", "purpose"]
HOME_OWNERSHIP_CATEGORIES = ["MORTGAGE", "OWN", "RENT"]
PURPOSE_CATEGORIES = [
    "credit_card",
    "debt_consolidation",
    "home_improvement",
    "major_purchase",
    "other",
    "small_business",
]

IMPUTE_COLUMNS = ["emp_length", "revol_util", "dti"]
TARGET_COLUMN = "default"

EXPECTED_COLUMNS = [
    "loan_amnt",
    "term",
    "int_rate",
    "installment",
    "grade",
    "emp_length",
    "home_ownership",
    "annual_inc",
    "dti",
    "delinq_2yrs",
    "inq_last_6mths",
    "open_acc",
    "total_acc",
    "revol_util",
    "purpose",
    "loan_to_income",
    "default",
]

# Split and SMOTE parameters
TEST_SIZE = 0.20
SMOTE_K = 5
DEFAULT_THRESHOLD = 0.50

# Risk tier thresholds for applicant scoring (UC1)
RISK_TIERS = [
    (0.30, "Low Risk"),
    (0.50, "Moderate Risk"),
    (0.70, "High Risk"),
    (1.01, "Very High Risk"),
]

# Model hyperparameters (Table 4.3 & Section 5.6)
MODEL_CONFIGS = {
    "Logistic Regression": {
        "class": "LogisticRegression",
        "params": {"max_iter": 2000, "random_state": RANDOM_SEED},
    },
    "Decision Tree": {
        "class": "DecisionTreeClassifier",
        "params": {
            "max_depth": 6,
            "min_samples_leaf": 50,
            "random_state": RANDOM_SEED,
        },
    },
    "Random Forest": {
        "class": "RandomForestClassifier",
        "params": {
            "n_estimators": 200,
            "max_depth": 10,
            "min_samples_leaf": 20,
            "random_state": RANDOM_SEED,
        },
    },
    "Gradient Boosting": {
        "class": "GradientBoostingClassifier",
        "params": {
            "n_estimators": 150,
            "max_depth": 3,
            "learning_rate": 0.1,
            "random_state": RANDOM_SEED,
        },
    },
}

