"""Model evaluation metrics, SMOTE ablation, EDA charts, and diagnostic plots."""

from pathlib import Path
from typing import Any
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from src.config import DEFAULT_THRESHOLD, GRADE_MAP, GRADE_ORDER, TARGET_COLUMN
from src.modeling import train_models


def evaluate_models(
    models: dict[str, Any],
    X_test_scaled: np.ndarray,
    y_test: np.ndarray,
    threshold: float = DEFAULT_THRESHOLD,
) -> tuple[pd.DataFrame, dict[str, dict[str, Any]]]:
    """Compute Accuracy, Precision, Recall, F1, ROC-AUC, and ROC curves on test set."""
    rows: list[dict[str, Any]] = []
    details: dict[str, dict[str, Any]] = {}

    for name, model in models.items():
        prob = model.predict_proba(X_test_scaled)[:, 1]
        pred = (prob >= threshold).astype(int)
        fpr, tpr, _ = roc_curve(y_test, prob)
        auc_val = float(roc_auc_score(y_test, prob))
        cm = confusion_matrix(y_test, pred)

        rows.append(
            {
                "Model": name,
                "Accuracy": float(accuracy_score(y_test, pred)),
                "Precision": float(precision_score(y_test, pred, zero_division=0)),
                "Recall": float(recall_score(y_test, pred, zero_division=0)),
                "F1": float(f1_score(y_test, pred, zero_division=0)),
                "ROC-AUC": auc_val,
            }
        )
        details[name] = {
            "probabilities": prob,
            "predictions": pred,
            "fpr": fpr,
            "tpr": tpr,
            "roc_auc": auc_val,
            "confusion_matrix": cm,
        }

    metrics_df = pd.DataFrame(rows)
    return metrics_df, details


def compare_smote_ablation(
    X_train_scaled: np.ndarray,
    y_train: np.ndarray,
    X_train_balanced: np.ndarray,
    y_train_balanced: np.ndarray,
    X_test_scaled: np.ndarray,
    y_test: np.ndarray,
    threshold: float = DEFAULT_THRESHOLD,
) -> pd.DataFrame:
    """Compare Logistic Regression and Random Forest with vs. without SMOTE (Table 6.3)."""
    target_models = ["Logistic Regression", "Random Forest"]
    no_smote_models = train_models(X_train_scaled, y_train, model_names=target_models)
    smote_models = train_models(
        X_train_balanced, y_train_balanced, model_names=target_models
    )

    records: list[dict[str, Any]] = []
    for name in target_models:
        for label, model in [
            ("Without SMOTE", no_smote_models[name]),
            ("With SMOTE", smote_models[name]),
        ]:
            prob = model.predict_proba(X_test_scaled)[:, 1]
            pred = (prob >= threshold).astype(int)
            records.append(
                {
                    "Model": name,
                    "Training data": label,
                    "Precision": float(precision_score(y_test, pred, zero_division=0)),
                    "Recall": float(recall_score(y_test, pred, zero_division=0)),
                    "F1": float(f1_score(y_test, pred, zero_division=0)),
                    "ROC-AUC": float(roc_auc_score(y_test, prob)),
                }
            )
    return pd.DataFrame(records)


def plot_eda_figures(df: pd.DataFrame, figures_dir: Path) -> list[Path]:
    """Generate EDA Figures 5.4.1, 5.4.2, and 5.4.3."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []

    # Fig 5.4.1: Class Distribution and Default Rate by Grade
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    counts = df[TARGET_COLUMN].value_counts().sort_index()
    bars = axes[0].bar(
        ["Fully paid", "Default"],
        [counts.get(0, 0), counts.get(1, 0)],
        color=["#2b7bba", "#e07a38"],
    )
    axes[0].set_title("Class distribution")
    axes[0].set_ylabel("Count")
    for bar in bars:
        h = bar.get_height()
        axes[0].text(
            bar.get_x() + bar.get_width() / 2.0,
            h + max(counts.values) * 0.015,
            f"{int(h):,}",
            ha="center",
            va="bottom",
            fontsize=9,
        )

    grade_rates = (
        df.groupby("grade")[TARGET_COLUMN]
        .mean()
        .reindex(GRADE_ORDER)
        .fillna(0.0)
        * 100.0
    )
    axes[1].bar(grade_rates.index, grade_rates.values, color="#1f9e89")
    axes[1].set_title("Default rate (%) by grade")
    axes[1].set_ylabel("Default rate (%)")
    axes[1].set_xlabel("Grade")
    fig.tight_layout()
    p1 = figures_dir / "fig_5_4_1_class_and_grade.png"
    fig.savefig(p1, dpi=150)
    plt.close(fig)
    saved.append(p1)

    # Fig 5.4.2: Distribution of Key Features for Paid and Defaulted Loans
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    paid_df = df[df[TARGET_COLUMN] == 0]
    def_df = df[df[TARGET_COLUMN] == 1]
    specs = [
        ("int_rate", "Interest rate (%)"),
        ("dti", "DTI"),
        ("revol_util", "Revolving utilisation (%)"),
    ]
    for ax, (col, title) in zip(axes, specs):
        ax.hist(
            paid_df[col].dropna(),
            bins=30,
            density=True,
            alpha=0.6,
            label="Paid",
            color="#2b7bba",
        )
        ax.hist(
            def_df[col].dropna(),
            bins=30,
            density=True,
            alpha=0.6,
            label="Default",
            color="#e07a38",
        )
        ax.set_title(title)
    axes[0].legend()
    fig.tight_layout()
    p2 = figures_dir / "fig_5_4_2_feature_distributions.png"
    fig.savefig(p2, dpi=150)
    plt.close(fig)
    saved.append(p2)

    # Fig 5.4.3: Correlation Heatmap
    corr_df = df.copy()
    corr_df["grade"] = corr_df["grade"].map(GRADE_MAP)
    corr_cols = [
        "loan_amnt",
        "int_rate",
        "installment",
        "grade",
        "dti",
        "revol_util",
        "delinq_2yrs",
        "inq_last_6mths",
        "annual_inc",
        "loan_to_income",
        "default",
    ]
    corr = corr_df[corr_cols].corr()
    fig, ax = plt.subplots(figsize=(9, 7.5))
    sns.heatmap(
        corr,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        center=0.0,
        square=True,
        annot_kws={"size": 8},
        ax=ax,
    )
    ax.set_title("Correlation Heatmap")
    fig.tight_layout()
    p3 = figures_dir / "fig_5_4_3_correlation_heatmap.png"
    fig.savefig(p3, dpi=150)
    plt.close(fig)
    saved.append(p3)

    return saved


def plot_evaluation_figures(
    details: dict[str, dict[str, Any]],
    best_model_name: str,
    figures_dir: Path,
) -> list[Path]:
    """Generate ROC curves (Fig 6.3.1) and best-model confusion matrix (Fig 6.3.2)."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []

    # Fig 6.3.1: ROC Curves
    fig, ax = plt.subplots(figsize=(6.5, 5.2))
    for name, d in details.items():
        ax.plot(
            d["fpr"],
            d["tpr"],
            linewidth=2,
            label=f"{name} (AUC {d['roc_auc']:.3f})",
        )
    ax.plot([0, 1], [0, 1], "k--", linewidth=1, alpha=0.7)
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title("ROC curves")
    ax.legend(loc="lower right")
    fig.tight_layout()
    p_roc = figures_dir / "fig_6_3_1_roc_curves.png"
    fig.savefig(p_roc, dpi=150)
    plt.close(fig)
    saved.append(p_roc)

    # Fig 6.3.2: Confusion Matrix of the Best Model
    cm = details[best_model_name]["confusion_matrix"]
    fig, ax = plt.subplots(figsize=(5.2, 4.4))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        cbar=False,
        xticklabels=["Paid", "Default"],
        yticklabels=["Paid", "Default"],
        ax=ax,
    )
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(best_model_name)
    fig.tight_layout()
    p_cm = figures_dir / "fig_6_3_2_confusion_matrix.png"
    fig.savefig(p_cm, dpi=150)
    plt.close(fig)
    saved.append(p_cm)

    return saved

