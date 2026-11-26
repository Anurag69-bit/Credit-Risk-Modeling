"""Leak-free preprocessing: stratified split, median imputation, encoding, and scaling."""

from dataclasses import dataclass
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from src.config import (
    GRADE_MAP,
    IMPUTE_COLUMNS,
    ONE_HOT_COLUMNS,
    ORDINAL_GRADE_COLUMN,
    RANDOM_SEED,
    TARGET_COLUMN,
    TEST_SIZE,
)


@dataclass
class PreprocessorState:
    """Fitted preprocessing state used for test evaluation and UC1 inference."""

    medians: dict[str, float]
    feature_columns: list[str]
    scaler: StandardScaler


@dataclass
class PreparedData:
    """Output of the full preprocessing & splitting step."""

    X_train: pd.DataFrame
    X_test: pd.DataFrame
    X_test_raw: pd.DataFrame
    X_train_scaled: np.ndarray
    X_test_scaled: np.ndarray
    y_train: np.ndarray
    y_test: np.ndarray
    state: PreprocessorState


def _encode_features(df: pd.DataFrame) -> pd.DataFrame:
    """Map grade ordinally and one-hot encode home_ownership and purpose."""
    encoded = df.copy()
    encoded[ORDINAL_GRADE_COLUMN] = encoded[ORDINAL_GRADE_COLUMN].map(GRADE_MAP)
    if encoded[ORDINAL_GRADE_COLUMN].isna().any():
        raise ValueError("Unrecognised grade encountered during ordinal mapping.")

    encoded = pd.get_dummies(encoded, columns=ONE_HOT_COLUMNS, drop_first=True)
    return encoded.astype(float)


def fit_transform_split(
    df: pd.DataFrame,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_SEED,
) -> PreparedData:
    """Stratify split 80:20 first, then fit medians and StandardScaler on train only."""
    features_raw = df.drop(columns=[TARGET_COLUMN]).copy()
    target = df[TARGET_COLUMN].to_numpy(dtype=int)

    X_tr_raw, X_te_raw, y_tr, y_te = train_test_split(
        features_raw,
        target,
        test_size=test_size,
        stratify=target,
        random_state=random_state,
    )

    # Fit medians strictly on training data (NFR4: no data leakage)
    medians = {col: float(X_tr_raw[col].median()) for col in IMPUTE_COLUMNS}

    X_tr_imp = X_tr_raw.copy()
    X_te_imp = X_te_raw.copy()
    for col, med in medians.items():
        X_tr_imp[col] = X_tr_imp[col].fillna(med)
        X_te_imp[col] = X_te_imp[col].fillna(med)

    X_tr_enc = _encode_features(X_tr_imp)
    X_te_enc = _encode_features(X_te_imp).reindex(
        columns=X_tr_enc.columns, fill_value=0.0
    )

    scaler = StandardScaler().fit(X_tr_enc)
    X_tr_scaled = scaler.transform(X_tr_enc)
    X_te_scaled = scaler.transform(X_te_enc)

    state = PreprocessorState(
        medians=medians,
        feature_columns=list(X_tr_enc.columns),
        scaler=scaler,
    )

    return PreparedData(
        X_train=X_tr_enc,
        X_test=X_te_enc,
        X_test_raw=X_te_raw,
        X_train_scaled=X_tr_scaled,
        X_test_scaled=X_te_scaled,
        y_train=y_tr,
        y_test=y_te,
        state=state,
    )


def transform_applicant(
    applicant_df: pd.DataFrame, state: PreprocessorState
) -> np.ndarray:
    """Apply fitted medians, encoding, column alignment, and scaler to new rows."""
    df = applicant_df.copy()
    if TARGET_COLUMN in df.columns:
        df = df.drop(columns=[TARGET_COLUMN])

    for col, med in state.medians.items():
        if col not in df.columns:
            df[col] = med
        else:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(med)

    encoded = df.copy()
    encoded[ORDINAL_GRADE_COLUMN] = encoded[ORDINAL_GRADE_COLUMN].map(GRADE_MAP)
    encoded = pd.get_dummies(encoded, columns=ONE_HOT_COLUMNS, drop_first=False)
    aligned = encoded.reindex(columns=state.feature_columns, fill_value=0.0).astype(
        float
    )
    return state.scaler.transform(aligned)

