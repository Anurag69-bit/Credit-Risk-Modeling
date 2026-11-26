"""Cost-sensitive and F1-optimal decision threshold tuning (Section 7.1 / 7.5)."""

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, precision_score, recall_score


def analyze_thresholds(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    fn_cost: float = 5.0,
    fp_cost: float = 1.0,
    thresholds: np.ndarray | None = None,
) -> tuple[pd.DataFrame, dict[str, float]]:
    """Sweep decision thresholds to quantify precision/recall/F1 and expected business cost.

    Parameters
    ----------
    y_true : np.ndarray
        True binary labels (0/1).
    y_prob : np.ndarray
        Predicted default probabilities.
    fn_cost : float
        Relative cost of approving a loan that defaults (False Negative).
    fp_cost : float
        Relative cost of rejecting/flagging a good borrower (False Positive).
    """
    if thresholds is None:
        thresholds = np.round(np.arange(0.10, 0.91, 0.05), 2)

    rows = []
    n = len(y_true)
    for th in thresholds:
        pred = (y_prob >= th).astype(int)
        fp = int(((pred == 1) & (y_true == 0)).sum())
        fn = int(((pred == 0) & (y_true == 1)).sum())
        tp = int(((pred == 1) & (y_true == 1)).sum())
        tn = int(((pred == 0) & (y_true == 0)).sum())

        total_cost = fp * fp_cost + fn * fn_cost
        rows.append(
            {
                "Threshold": float(th),
                "Precision": float(precision_score(y_true, pred, zero_division=0)),
                "Recall": float(recall_score(y_true, pred, zero_division=0)),
                "F1": float(f1_score(y_true, pred, zero_division=0)),
                "Approval_Rate": float((pred == 0).mean()),
                "FP": fp,
                "FN": fn,
                "TP": tp,
                "TN": tn,
                "Total_Cost": float(total_cost),
                "Avg_Cost_Per_Loan": float(total_cost / max(n, 1)),
            }
        )

    df = pd.DataFrame(rows)
    best_f1_row = df.sort_values("F1", ascending=False).iloc[0]
    best_cost_row = df.sort_values("Total_Cost", ascending=True).iloc[0]

    summary = {
        "best_f1_threshold": float(best_f1_row["Threshold"]),
        "best_f1_score": float(best_f1_row["F1"]),
        "best_cost_threshold": float(best_cost_row["Threshold"]),
        "min_total_cost": float(best_cost_row["Total_Cost"]),
        "fn_cost_weight": float(fn_cost),
        "fp_cost_weight": float(fp_cost),
    }
    return df, summary


def plot_threshold_analysis(
    threshold_df: pd.DataFrame,
    summary: dict[str, float],
    output_path: Path,
) -> Path:
    """Plot Precision/Recall/F1 and Expected Cost vs. decision threshold (Fig 7.1)."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3))

    axes[0].plot(
        threshold_df["Threshold"], threshold_df["Precision"], marker="o", label="Precision"
    )
    axes[0].plot(
        threshold_df["Threshold"], threshold_df["Recall"], marker="s", label="Recall"
    )
    axes[0].plot(
        threshold_df["Threshold"], threshold_df["F1"], marker="^", label="F1-score"
    )
    axes[0].axvline(
        summary["best_f1_threshold"],
        color="gray",
        linestyle="--",
        label=f"Best F1 ({summary['best_f1_threshold']:.2f})",
    )
    axes[0].set_xlabel("Decision threshold")
    axes[0].set_ylabel("Score")
    axes[0].set_title("Precision, Recall & F1 vs. Threshold")
    axes[0].legend(fontsize=8)

    axes[1].plot(
        threshold_df["Threshold"],
        threshold_df["Avg_Cost_Per_Loan"],
        marker="o",
        color="#c0392b",
        label="Avg Cost / Loan",
    )
    axes[1].axvline(
        summary["best_cost_threshold"],
        color="#27ae60",
        linestyle="--",
        label=f"Min Cost ({summary['best_cost_threshold']:.2f})",
    )
    axes[1].set_xlabel("Decision threshold")
    axes[1].set_ylabel("Average cost per loan")
    axes[1].set_title(
        f"Cost Curve (FN={summary['fn_cost_weight']:.0f}x, FP={summary['fp_cost_weight']:.0f}x)"
    )
    axes[1].legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path

