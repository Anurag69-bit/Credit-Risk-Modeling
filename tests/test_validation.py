"""Automated validation suite covering checks V01-V08 (Table 6.1) and UC1."""

import sys
from pathlib import Path
import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import RANDOM_SEED, SMOTE_K
from src.data_generator import generate_lending_dataset
from src.data_loader import inspect_dataset, validate_data_ranges
from src.evaluation import evaluate_models
from src.modeling import train_models
from src.predictor import predict_applicant_risk
from src.preprocessor import fit_transform_split
from src.smote import smote


@pytest.fixture(scope="module")
def generated_df():
    return generate_lending_dataset(output_path=None)


@pytest.fixture(scope="module")
def prepared_and_balanced(generated_df):
    prepared = fit_transform_split(generated_df)
    X_bal, y_bal = smote(
        prepared.X_train_scaled, prepared.y_train, k=SMOTE_K, seed=RANDOM_SEED
    )
    models = train_models(X_bal, y_bal)
    metrics_df, details = evaluate_models(
        models, prepared.X_test_scaled, prepared.y_test
    )
    return generated_df, prepared, X_bal, y_bal, models, metrics_df, details


def test_v01_dataset_dimensions_and_ranges(generated_df):
    """V01: Dataset loads with expected 30,000 x 17 dimensions and valid ranges."""
    summary = inspect_dataset(generated_df)
    assert summary["rows"] == 30_000
    assert summary["columns"] == 17
    assert summary["missing_counts"] == {
        "emp_length": 1157,
        "revol_util": 309,
        "dti": 139,
    }
    assert validate_data_ranges(generated_df) == []


def test_v02_zero_missing_after_imputation(prepared_and_balanced):
    """V02: Zero missing values remain in train and test sets after imputation."""
    _, prepared, _, _, _, _, _ = prepared_and_balanced
    assert int(prepared.X_train.isna().sum().sum()) == 0
    assert int(prepared.X_test.isna().sum().sum()) == 0
    assert not np.isnan(prepared.X_train_scaled).any()
    assert not np.isnan(prepared.X_test_scaled).any()


def test_v03_all_features_numeric(prepared_and_balanced):
    """V03: All categorical fields encoded to numeric float columns."""
    _, prepared, _, _, _, _, _ = prepared_and_balanced
    assert all(
        np.issubdtype(dtype, np.number) for dtype in prepared.X_train.dtypes
    )
    assert list(prepared.X_train.columns) == list(prepared.X_test.columns)


def test_v04_stratified_split_default_rates(prepared_and_balanced):
    """V04: Train and test default rates match (~10%) via stratified 80:20 split."""
    _, prepared, _, _, _, _, _ = prepared_and_balanced
    train_rate = float(prepared.y_train.mean())
    test_rate = float(prepared.y_test.mean())
    assert abs(train_rate - 0.10) < 0.005
    assert abs(test_rate - 0.10) < 0.005
    assert abs(train_rate - test_rate) < 0.002


def test_v05_smote_balances_training_classes(prepared_and_balanced):
    """V05: Training classes are equal after SMOTE."""
    _, prepared, X_bal, y_bal, _, _, _ = prepared_and_balanced
    n_paid_before = int((prepared.y_train == 0).sum())
    n_def_before = int((prepared.y_train == 1).sum())
    assert n_paid_before > n_def_before
    assert int((y_bal == 0).sum()) == n_paid_before
    assert int((y_bal == 1).sum()) == n_paid_before
    assert len(X_bal) == 2 * n_paid_before


def test_v06_test_set_untouched_and_leak_free(prepared_and_balanced):
    """V06: Test set stays at 6,000 rows and is untouched by SMOTE/scaler fitting."""
    _, prepared, _, _, _, _, _ = prepared_and_balanced
    assert len(prepared.y_test) == 6_000
    assert prepared.X_test_scaled.shape[0] == 6_000
    # Training scaled mean is ~0; test scaled mean should generally differ slightly
    assert np.allclose(prepared.X_train_scaled.mean(axis=0), 0.0, atol=1e-9)


def test_v07_predicted_probabilities_in_unit_interval(prepared_and_balanced):
    """V07: Predicted probabilities for all models lie strictly in [0, 1]."""
    _, _, _, _, _, _, details = prepared_and_balanced
    for name, d in details.items():
        probs = d["probabilities"]
        assert np.all((probs >= 0.0) & (probs <= 1.0)), f"{name} out of [0,1]"


def test_v08_reproducibility_same_seed(prepared_and_balanced):
    """V08: Two independent runs with seed 42 yield identical metrics."""
    _, _, _, _, _, metrics_run1, _ = prepared_and_balanced

    df2 = generate_lending_dataset(output_path=None)
    prep2 = fit_transform_split(df2)
    X_bal2, y_bal2 = smote(
        prep2.X_train_scaled, prep2.y_train, k=SMOTE_K, seed=RANDOM_SEED
    )
    models2 = train_models(X_bal2, y_bal2)
    metrics_run2, _ = evaluate_models(models2, prep2.X_test_scaled, prep2.y_test)

    assert np.allclose(
        metrics_run1.drop(columns=["Model"]).to_numpy(),
        metrics_run2.drop(columns=["Model"]).to_numpy(),
        atol=1e-12,
    )


def test_uc1_applicant_prediction_and_validation(prepared_and_balanced):
    """UC1: Applicant predictor handles valid, missing-median, and invalid inputs."""
    _, prepared, _, _, models, _, _ = prepared_and_balanced
    bundle = {
        "best_model_name": "Logistic Regression",
        "model": models["Logistic Regression"],
        "preprocessor_state": prepared.state,
        "feature_importance": {},
    }

    valid_applicant = {
        "loan_amnt": 12000.0,
        "term": 36,
        "int_rate": 12.5,
        "grade": "B",
        "emp_length": None,  # missing -> should fall back to training median
        "home_ownership": "MORTGAGE",
        "annual_inc": 75000.0,
        "dti": 15.0,
        "delinq_2yrs": 0,
        "inq_last_6mths": 1,
        "open_acc": 8,
        "total_acc": 16,
        "revol_util": 35.0,
        "purpose": "debt_consolidation",
    }
    res = predict_applicant_risk(valid_applicant, bundle=bundle)
    assert 0.0 <= res["default_probability"] <= 1.0
    assert res["imputed_fields_using_train_median"] == ["emp_length"]
    assert len(res["top_risk_factors"]) == 5

    invalid_applicant = dict(valid_applicant, term=48)
    with pytest.raises(ValueError, match="term"):
        predict_applicant_risk(invalid_applicant, bundle=bundle)


def test_chapter7_threshold_tuning_fairness_and_notebook_syntax(prepared_and_balanced):
    """Verify threshold tuning, fairness audit, and valid notebook structure."""
    import json
    from src.fairness import audit_group_fairness
    from src.threshold_tuning import analyze_thresholds

    _, prepared, _, _, models, _, details = prepared_and_balanced
    lr_prob = details["Logistic Regression"]["probabilities"]
    lr_pred = details["Logistic Regression"]["predictions"]

    thresh_df, summary = analyze_thresholds(prepared.y_test, lr_prob)
    assert not thresh_df.empty
    assert 0.10 <= summary["best_f1_threshold"] <= 0.90
    assert 0.10 <= summary["best_cost_threshold"] <= 0.90

    fairness_df = audit_group_fairness(
        prepared.X_test_raw, prepared.y_test, lr_pred, lr_prob
    )
    assert set(fairness_df["Attribute"].unique()) == {"home_ownership", "purpose"}
    assert int(fairness_df[fairness_df["Attribute"] == "home_ownership"]["Count"].sum()) == 6_000

    nb_path = PROJECT_ROOT / "notebooks" / "credit_risk_modeling.ipynb"
    assert nb_path.exists()
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    assert len(nb["cells"]) >= 6

