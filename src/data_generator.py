"""Reproducible synthetic LendingClub-style dataset generator (30,000 x 17)."""

from pathlib import Path
import numpy as np
import pandas as pd

from src.config import (
    DEFAULT_DATA_PATH,
    EXPECTED_COLUMNS,
    GRADE_ORDER,
    HOME_OWNERSHIP_CATEGORIES,
    MISSING_COUNTS,
    N_ROWS,
    PURPOSE_CATEGORIES,
    RANDOM_SEED,
    TARGET_DEFAULT_RATE,
)


def _calibrate_intercept(logits_no_bias: np.ndarray, target_rate: float) -> float:
    """Find scalar intercept via bisection so mean(sigmoid(logits + b)) == target_rate."""
    low, high = -10.0, 10.0
    for _ in range(60):
        mid = 0.5 * (low + high)
        probs = 1.0 / (1.0 + np.exp(-(logits_no_bias + mid)))
        if probs.mean() < target_rate:
            low = mid
        else:
            high = mid
    return 0.5 * (low + high)


def generate_lending_dataset(
    n_rows: int = N_ROWS,
    seed: int = RANDOM_SEED,
    output_path: Path | None = DEFAULT_DATA_PATH,
) -> pd.DataFrame:
    """Generate a synthetic 30,000 x 17 LendingClub-style dataset.

    Matches the schema, class imbalance (~10% default), missing value counts,
    feature correlations, and risk-driver structure described in the report.
    """
    rng = np.random.default_rng(seed)

    # Loan grades A (best) to G (worst)
    grade_probs = np.array([0.21, 0.29, 0.24, 0.14, 0.07, 0.035, 0.015])
    grade_idx = rng.choice(len(GRADE_ORDER), size=n_rows, p=grade_probs)
    grade = np.array(GRADE_ORDER)[grade_idx]

    # Term (36 or 60 months); higher grades slightly more likely to take 60 months
    p_60 = np.clip(0.14 + 0.065 * grade_idx, 0.10, 0.70)
    term = np.where(rng.random(n_rows) < p_60, 60, 36)

    # Interest rate strongly linked to grade (r ~ 0.93)
    int_rate = np.round(
        np.clip(6.8 + 2.95 * grade_idx + rng.normal(0.0, 1.15, n_rows), 5.0, 29.5),
        2,
    )

    # Loan amount and amortised monthly installment (r ~ 0.95)
    loan_amnt = np.round(
        np.clip(rng.normal(14500 + 650 * grade_idx, 6800, n_rows), 1000, 40000) / 100.0
    ) * 100.0
    monthly_rate = (int_rate / 100.0) / 12.0
    installment = np.round(
        loan_amnt
        * (monthly_rate * (1.0 + monthly_rate) ** term)
        / ((1.0 + monthly_rate) ** term - 1.0),
        2,
    )

    # Annual income (log-normal) and derived loan-to-income ratio
    annual_inc = np.round(
        np.clip(np.exp(rng.normal(np.log(65000), 0.48, n_rows)), 18000, 300000),
        2,
    )
    loan_to_income = np.round(loan_amnt / annual_inc, 4)

    # Employment length (0-10 years)
    emp_length = rng.integers(0, 11, size=n_rows).astype(float)

    # Categorical attributes: home_ownership and purpose
    home_ownership = rng.choice(
        HOME_OWNERSHIP_CATEGORIES, size=n_rows, p=[0.48, 0.11, 0.41]
    )
    purpose = rng.choice(
        PURPOSE_CATEGORIES,
        size=n_rows,
        p=[0.22, 0.55, 0.07, 0.05, 0.08, 0.03],
    )

    # Debt-to-income ratio, revolving utilisation, delinquencies, enquiries, accounts
    dti = np.round(
        np.clip(rng.normal(16.8 + 0.7 * grade_idx, 7.8, n_rows), 0.5, 45.0),
        2,
    )
    revol_util = np.round(
        np.clip(rng.normal(46.0 + 3.8 * grade_idx, 21.0, n_rows), 0.0, 100.0),
        1,
    )
    delinq_2yrs = np.clip(rng.poisson(0.20 + 0.07 * grade_idx, n_rows), 0, 10)
    inq_last_6mths = np.clip(rng.poisson(0.45 + 0.14 * grade_idx, n_rows), 0, 8)
    open_acc = np.clip(rng.poisson(10.5, n_rows) + 1, 2, 35)
    total_acc = open_acc + np.clip(rng.poisson(11.0, n_rows), 1, 45)

    # Latent linear log-odds model matching Table 6.4 & Table 6.5 risk drivers
    z_grade = (grade_idx - grade_idx.mean()) / grade_idx.std()
    z_revol = (revol_util - revol_util.mean()) / revol_util.std()
    z_lti = (loan_to_income - loan_to_income.mean()) / loan_to_income.std()
    z_inc = (annual_inc - annual_inc.mean()) / annual_inc.std()
    z_dti = (dti - dti.mean()) / dti.std()
    z_term = ((term == 60).astype(float) - (term == 60).mean()) / max(
        (term == 60).std(), 1e-6
    )
    z_inq = (inq_last_6mths - inq_last_6mths.mean()) / max(inq_last_6mths.std(), 1e-6)
    z_delinq = (delinq_2yrs - delinq_2yrs.mean()) / max(delinq_2yrs.std(), 1e-6)
    is_small_biz = (purpose == "small_business").astype(float)

    logits_no_bias = (
        0.52 * z_grade
        + 0.45 * z_revol
        + 0.30 * z_lti
        - 0.38 * z_inc
        + 0.35 * z_dti
        + 0.16 * z_term
        + 0.12 * z_inq
        + 0.09 * z_delinq
        + 0.45 * is_small_biz
    )
    bias = _calibrate_intercept(logits_no_bias, TARGET_DEFAULT_RATE)
    default_probs = 1.0 / (1.0 + np.exp(-(logits_no_bias + bias)))
    default = (rng.random(n_rows) < default_probs).astype(int)

    df = pd.DataFrame(
        {
            "loan_amnt": loan_amnt,
            "term": term,
            "int_rate": int_rate,
            "installment": installment,
            "grade": grade,
            "emp_length": emp_length,
            "home_ownership": home_ownership,
            "annual_inc": annual_inc,
            "dti": dti,
            "delinq_2yrs": delinq_2yrs,
            "inq_last_6mths": inq_last_6mths,
            "open_acc": open_acc,
            "total_acc": total_acc,
            "revol_util": revol_util,
            "purpose": purpose,
            "loan_to_income": loan_to_income,
            "default": default,
        }
    )[EXPECTED_COLUMNS]

    # Inject exact missing value counts per Section 5.2
    for col, count in MISSING_COUNTS.items():
        if count > 0 and count <= n_rows:
            miss_idx = rng.choice(n_rows, size=count, replace=False)
            df.loc[miss_idx, col] = np.nan

    if output_path is not None:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(output_path, index=False)

    return df

