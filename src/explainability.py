"""Model explainability via permutation importance and standardized LR coefficients."""

from pathlib import Path
from typing import Any
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance

from src.config import RANDOM_SEED


def compute_permutation_importance(
    model: Any,
    X_test_scaled: np.ndarray,
    y_test: np.ndarray,
    feature_names: list[str],
    n_repeats: int = 5,
    random_state: int = RANDOM_SEED,
) -> pd.DataFrame:
    """Compute ROC-AUC drop per feature via permutation importance (Section 5.7)."""
    pi = permutation_importance(
        model,
        X_test_scaled,
        y_test,
        scoring="roc_auc",
        n_repeats=n_repeats,
        random_state=random_state,
    )
    df = pd.DataFrame(
        {
            "Feature": feature_names,
            "Fall in ROC-AUC": pi.importances_mean,
            "Std": pi.importances_std,
        }
    ).sort_values("Fall in ROC-AUC", ascending=False, ignore_index=True)
    df.insert(0, "Rank", range(1, len(df) + 1))
    return df


def extract_logistic_coefficients(
    lr_model: Any, feature_names: list[str]
) -> pd.DataFrame:
    """Extract standardized Logistic Regression coefficients and risk direction."""
    if not hasattr(lr_model, "coef_"):
        raise ValueError("Provided model does not expose coef_.")

    coefs = lr_model.coef_[0]
    df = pd.DataFrame(
        {
            "Feature": feature_names,
            "Coefficient": coefs,
            "AbsCoefficient": np.abs(coefs),
            "Meaning": [
                "Raises default risk" if c >= 0 else "Lowers default risk"
                for c in coefs
            ],
        }
    ).sort_values("AbsCoefficient", ascending=False, ignore_index=True)
    return df


def plot_permutation_importance(
    imp_df: pd.DataFrame,
    model_name: str,
    output_path: Path,
    top_n: int = 10,
) -> Path:
    """Plot horizontal bar chart of top features by permutation importance (Fig 6.3.3)."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    top_df = imp_df.head(top_n).iloc[::-1]

    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    ax.barh(top_df["Feature"], top_df["Fall in ROC-AUC"], color="#5e3c99")
    ax.set_xlabel("Drop in AUC when feature is shuffled")
    ax.set_title(f"Permutation importance ({model_name})")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path

