"""Data loading, schema inspection, and input range validation."""

from pathlib import Path
from typing import Any
import pandas as pd

from src.config import (
    DEFAULT_DATA_PATH,
    EXPECTED_COLUMNS,
    GRADE_ORDER,
    HOME_OWNERSHIP_CATEGORIES,
    PURPOSE_CATEGORIES,
    TARGET_COLUMN,
)


def load_dataset(path: Path | str = DEFAULT_DATA_PATH) -> pd.DataFrame:
    """Load the lending dataset CSV and validate required columns."""
    csv_path = Path(path)
    if not csv_path.exists():
        raise FileNotFoundError(f"Dataset not found at {csv_path}")

    df = pd.read_csv(csv_path)
    missing_cols = [c for c in EXPECTED_COLUMNS if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Dataset missing expected columns: {missing_cols}")

    return df[EXPECTED_COLUMNS].copy()


def inspect_dataset(df: pd.DataFrame) -> dict[str, Any]:
    """Return summary metadata (shape, dtypes, missing counts, class balance)."""
    target_counts = df[TARGET_COLUMN].value_counts().to_dict()
    default_rate = float(df[TARGET_COLUMN].mean())
    missing_counts = {
        col: int(cnt) for col, cnt in df.isna().sum().items() if cnt > 0
    }
    return {
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
        "dtypes": {col: str(dtype) for col, dtype in df.dtypes.items()},
        "missing_counts": missing_counts,
        "total_missing": int(df.isna().sum().sum()),
        "target_counts": {int(k): int(v) for k, v in target_counts.items()},
        "default_rate": default_rate,
    }


def validate_data_ranges(df: pd.DataFrame) -> list[str]:
    """Validate domain constraints (Section 6.2.1); returns list of violations."""
    errors: list[str] = []

    if not set(df["term"].dropna().unique()).issubset({36, 60}):
        errors.append("Invalid values in 'term'; expected only 36 or 60.")
    if (df["loan_amnt"].dropna() <= 0).any():
        errors.append("'loan_amnt' must be positive.")
    if (df["annual_inc"].dropna() <= 0).any():
        errors.append("'annual_inc' must be positive.")
    if (df["int_rate"].dropna() <= 0).any():
        errors.append("'int_rate' must be positive.")
    if (df["revol_util"].dropna() < 0).any():
        errors.append("'revol_util' must be non-negative.")
    if (df["dti"].dropna() < 0).any():
        errors.append("'dti' must be non-negative.")
    if (df["emp_length"].dropna() < 0).any():
        errors.append("'emp_length' must be non-negative.")
    if not set(df["grade"].dropna().unique()).issubset(set(GRADE_ORDER)):
        errors.append(f"Invalid 'grade'; expected subset of {GRADE_ORDER}.")
    if not set(df["home_ownership"].dropna().unique()).issubset(
        set(HOME_OWNERSHIP_CATEGORIES)
    ):
        errors.append(
            f"Invalid 'home_ownership'; expected subset of {HOME_OWNERSHIP_CATEGORIES}."
        )
    if not set(df["purpose"].dropna().unique()).issubset(set(PURPOSE_CATEGORIES)):
        errors.append(
            f"Invalid 'purpose'; expected subset of {PURPOSE_CATEGORIES}."
        )
    if TARGET_COLUMN in df.columns and not set(df[TARGET_COLUMN].dropna().unique()).issubset(
        {0, 1}
    ):
        errors.append("Target 'default' must contain only 0 and 1.")

    return errors

