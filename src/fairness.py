"""Group fairness and disparity audit across borrower segments (Section 7.1)."""

import numpy as np
import pandas as pd
from sklearn.metrics import recall_score


def audit_group_fairness(
    raw_test_df: pd.DataFrame,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray,
    group_columns: list[str] | None = None,
) -> pd.DataFrame:
    """Compute approval rate, actual default rate, TPR, and FPR per categorical group."""
    if group_columns is None:
        group_columns = ["home_ownership", "purpose"]

    eval_df = raw_test_df.reset_index(drop=True).copy()
    eval_df["_y_true"] = y_true
    eval_df["_y_pred"] = y_pred
    eval_df["_y_prob"] = y_prob

    records = []
    for col in group_columns:
        if col not in eval_df.columns:
            continue
        for group_val, grp in eval_df.groupby(col, observed=False):
            n = len(grp)
            yt = grp["_y_true"].to_numpy()
            yp = grp["_y_pred"].to_numpy()
            neg_mask = yt == 0
            fpr = float((yp[neg_mask] == 1).mean()) if neg_mask.any() else 0.0
            tpr = float(recall_score(yt, yp, zero_division=0)) if (yt == 1).any() else 0.0

            records.append(
                {
                    "Attribute": col,
                    "Group": str(group_val),
                    "Count": int(n),
                    "Actual_Default_Rate": float(yt.mean()),
                    "Predicted_Approval_Rate": float((yp == 0).mean()),
                    "Mean_Pred_Prob": float(grp["_y_prob"].mean()),
                    "TPR_Recall": tpr,
                    "FPR": fpr,
                }
            )

    return pd.DataFrame(records)

