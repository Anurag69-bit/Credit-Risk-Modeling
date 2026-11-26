"""Single-applicant risk prediction and explanation interface (Use Case UC1)."""

from typing import Any
import numpy as np
import pandas as pd

from src.config import (
    DEFAULT_THRESHOLD,
    GRADE_ORDER,
    HOME_OWNERSHIP_CATEGORIES,
    MODEL_ARTIFACT_PATH,
    PURPOSE_CATEGORIES,
    RISK_TIERS,
)
from src.modeling import load_model_bundle
from src.preprocessor import transform_applicant


def _assign_risk_category(probability: float) -> str:
    """Map default probability to an interpretable lending risk tier."""
    for upper, label in RISK_TIERS:
        if probability < upper:
            return label
    return RISK_TIERS[-1][1]


def _validate_applicant_payload(payload: dict[str, Any]) -> dict[str, Any]:
    """Validate required fields and numeric/categorical ranges (UC1 alternate flow)."""
    cleaned = dict(payload)

    required_fields = [
        "loan_amnt",
        "term",
        "int_rate",
        "grade",
        "home_ownership",
        "annual_inc",
        "delinq_2yrs",
        "inq_last_6mths",
        "open_acc",
        "total_acc",
        "purpose",
    ]
    for field in required_fields:
        if field not in cleaned or cleaned[field] is None:
            raise ValueError(f"Missing required applicant field: '{field}'")

    if float(cleaned["loan_amnt"]) <= 0:
        raise ValueError("'loan_amnt' must be greater than 0.")
    if int(cleaned["term"]) not in {36, 60}:
        raise ValueError("'term' must be 36 or 60 months.")
    if float(cleaned["int_rate"]) <= 0 or float(cleaned["int_rate"]) > 50:
        raise ValueError("'int_rate' must be between 0 and 50 (%).")
    if cleaned["grade"] not in GRADE_ORDER:
        raise ValueError(f"'grade' must be one of {GRADE_ORDER}.")
    if cleaned["home_ownership"] not in HOME_OWNERSHIP_CATEGORIES:
        raise ValueError(
            f"'home_ownership' must be one of {HOME_OWNERSHIP_CATEGORIES}."
        )
    if cleaned["purpose"] not in PURPOSE_CATEGORIES:
        raise ValueError(f"'purpose' must be one of {PURPOSE_CATEGORIES}.")
    if float(cleaned["annual_inc"]) <= 0:
        raise ValueError("'annual_inc' must be greater than 0.")
    if int(cleaned["delinq_2yrs"]) < 0 or int(cleaned["inq_last_6mths"]) < 0:
        raise ValueError("'delinq_2yrs' and 'inq_last_6mths' must be non-negative.")
    if int(cleaned["open_acc"]) < 1 or int(cleaned["total_acc"]) < int(cleaned["open_acc"]):
        raise ValueError("'open_acc' >= 1 and 'total_acc' >= 'open_acc' required.")

    for non_neg in ("emp_length", "revol_util", "dti"):
        val = cleaned.get(non_neg)
        if val is not None and not (isinstance(val, float) and np.isnan(val)):
            if float(val) < 0:
                raise ValueError(f"'{non_neg}' cannot be negative.")
            if non_neg == "emp_length" and float(val) > 50:
                raise ValueError("'emp_length' is out of range (0-50).")
            if non_neg == "revol_util" and float(val) > 200:
                raise ValueError("'revol_util' is out of range (0-200%).")

    # Compute derived fields when omitted
    if cleaned.get("loan_to_income") is None:
        cleaned["loan_to_income"] = round(
            float(cleaned["loan_amnt"]) / float(cleaned["annual_inc"]), 4
        )
    if cleaned.get("installment") is None:
        r = (float(cleaned["int_rate"]) / 100.0) / 12.0
        n = int(cleaned["term"])
        p = float(cleaned["loan_amnt"])
        cleaned["installment"] = round(
            p * (r * (1.0 + r) ** n) / ((1.0 + r) ** n - 1.0), 2
        )

    for opt in ("emp_length", "revol_util", "dti"):
        if opt not in cleaned:
            cleaned[opt] = np.nan

    return cleaned


def predict_applicant_risk(
    applicant: dict[str, Any],
    bundle: dict[str, Any] | None = None,
    bundle_path: Any = MODEL_ARTIFACT_PATH,
    threshold: float = DEFAULT_THRESHOLD,
) -> dict[str, Any]:
    """Predict default probability, risk tier, and top risk factors for one applicant."""
    if bundle is None:
        bundle = load_model_bundle(bundle_path)

    cleaned = _validate_applicant_payload(applicant)
    state = bundle["preprocessor_state"]
    model = bundle["model"]

    imputed_fields = [
        col
        for col in state.medians
        if cleaned.get(col) is None
        or (isinstance(cleaned.get(col), float) and np.isnan(cleaned.get(col)))
    ]

    row_df = pd.DataFrame([cleaned])
    X_scaled = transform_applicant(row_df, state)

    prob = float(model.predict_proba(X_scaled)[0, 1])
    pred_label = int(prob >= threshold)
    risk_category = _assign_risk_category(prob)
    decision = "Flag for Review / High Risk" if pred_label == 1 else "Approve"

    # Per-applicant risk factor attribution if linear coefficients exist
    top_factors: list[dict[str, Any]] = []
    if hasattr(model, "coef_"):
        contribs = X_scaled[0] * model.coef_[0]
        order = np.argsort(np.abs(contribs))[::-1][:5]
        for idx in order:
            c = float(contribs[idx])
            top_factors.append(
                {
                    "feature": state.feature_columns[idx],
                    "contribution": round(c, 4),
                    "effect": "Increases risk" if c >= 0 else "Reduces risk",
                }
            )
    else:
        imp = bundle.get("feature_importance", {})
        for feat, score in list(imp.items())[:5]:
            top_factors.append(
                {
                    "feature": feat,
                    "contribution": round(float(score), 4),
                    "effect": "Global model importance",
                }
            )

    return {
        "model_used": bundle["best_model_name"],
        "default_probability": round(prob, 4),
        "decision_threshold": float(threshold),
        "predicted_class": pred_label,
        "risk_category": risk_category,
        "decision": decision,
        "imputed_fields_using_train_median": imputed_fields,
        "top_risk_factors": top_factors,
    }

