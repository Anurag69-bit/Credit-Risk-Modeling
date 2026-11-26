"""End-to-end Credit Risk Modeling pipeline runner (CRISP-DM implementation)."""

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (
    DEFAULT_DATA_PATH,
    FIGURES_DIR,
    METRICS_DIR,
    MODEL_ARTIFACT_PATH,
    RANDOM_SEED,
    SMOTE_K,
)
from src.data_generator import generate_lending_dataset
from src.data_loader import inspect_dataset, load_dataset, validate_data_ranges
from src.evaluation import (
    compare_smote_ablation,
    evaluate_models,
    plot_eda_figures,
    plot_evaluation_figures,
)
from src.explainability import (
    compute_permutation_importance,
    extract_logistic_coefficients,
    plot_permutation_importance,
)
from src.fairness import audit_group_fairness
from src.modeling import save_model_bundle, train_models
from src.preprocessor import fit_transform_split
from src.smote import smote
from src.threshold_tuning import analyze_thresholds, plot_threshold_analysis


def run_pipeline(data_path: Path = DEFAULT_DATA_PATH, regenerate_data: bool = False) -> dict:
    """Execute the full Credit Risk Modeling pipeline and save all outputs."""
    if regenerate_data or not data_path.exists():
        print(f"[1/6] Generating synthetic LendingClub-style dataset -> {data_path}")
        generate_lending_dataset(output_path=data_path)

    print(f"[1/6] Loading and inspecting dataset from {data_path}")
    df = load_dataset(data_path)
    summary = inspect_dataset(df)
    range_errors = validate_data_ranges(df)
    if range_errors:
        raise ValueError(f"Data validation errors: {range_errors}")

    print(
        f"      Shape: {summary['rows']:,} x {summary['columns']} | "
        f"Default rate: {summary['default_rate']:.2%} | "
        f"Missing: {summary['missing_counts']}"
    )

    print("[2/6] Generating Exploratory Data Analysis (EDA) charts...")
    plot_eda_figures(df, FIGURES_DIR)

    print("[3/6] Splitting (80:20 stratified), imputing medians, encoding & scaling...")
    prepared = fit_transform_split(df)
    print(
        f"      Train: {len(prepared.y_train):,} (paid={(prepared.y_train == 0).sum():,}, "
        f"default={(prepared.y_train == 1).sum():,}) | "
        f"Test: {len(prepared.y_test):,} (default rate={prepared.y_test.mean():.2%})"
    )

    print(f"[4/6] Balancing training set with SMOTE (k={SMOTE_K}, seed={RANDOM_SEED})...")
    X_bal, y_bal = smote(
        prepared.X_train_scaled, prepared.y_train, k=SMOTE_K, seed=RANDOM_SEED
    )
    print(
        f"      After SMOTE -> paid={(y_bal == 0).sum():,}, default={(y_bal == 1).sum():,}"
    )

    print("[5/6] Training 4 classifiers and running SMOTE ablation...")
    models = train_models(X_bal, y_bal)
    metrics_df, details = evaluate_models(
        models, prepared.X_test_scaled, prepared.y_test
    )
    ablation_df = compare_smote_ablation(
        prepared.X_train_scaled,
        prepared.y_train,
        X_bal,
        y_bal,
        prepared.X_test_scaled,
        prepared.y_test,
    )

    best_row = metrics_df.sort_values("ROC-AUC", ascending=False).iloc[0]
    best_model_name = str(best_row["Model"])
    best_model = models[best_model_name]
    print(f"      Best model by ROC-AUC: {best_model_name} ({best_row['ROC-AUC']:.3f})")

    print("[6/6] Computing explainability, plots, and persisting outputs...")
    plot_evaluation_figures(details, best_model_name, FIGURES_DIR)

    feature_names = prepared.state.feature_columns
    perm_df = compute_permutation_importance(
        best_model, prepared.X_test_scaled, prepared.y_test, feature_names
    )
    plot_permutation_importance(
        perm_df,
        best_model_name,
        FIGURES_DIR / "fig_6_3_3_permutation_importance.png",
    )

    lr_coef_df = extract_logistic_coefficients(
        models["Logistic Regression"], feature_names
    )

    best_prob = details[best_model_name]["probabilities"]
    best_pred = details[best_model_name]["predictions"]
    thresh_df, thresh_summary = analyze_thresholds(
        prepared.y_test, best_prob, fn_cost=5.0, fp_cost=1.0
    )
    plot_threshold_analysis(
        thresh_df, thresh_summary, FIGURES_DIR / "fig_7_1_threshold_optimization.png"
    )
    fairness_df = audit_group_fairness(
        prepared.X_test_raw, prepared.y_test, best_pred, best_prob
    )

    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    metrics_df.to_csv(METRICS_DIR / "model_comparison.csv", index=False)
    ablation_df.to_csv(METRICS_DIR / "smote_ablation.csv", index=False)
    perm_df.to_csv(METRICS_DIR / "permutation_importance.csv", index=False)
    lr_coef_df.to_csv(METRICS_DIR / "logistic_coefficients.csv", index=False)
    thresh_df.to_csv(METRICS_DIR / "threshold_analysis.csv", index=False)
    fairness_df.to_csv(METRICS_DIR / "fairness_audit.csv", index=False)

    with open(METRICS_DIR / "dataset_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    with open(METRICS_DIR / "threshold_summary.json", "w", encoding="utf-8") as f:
        json.dump(thresh_summary, f, indent=2)

    importance_map = dict(zip(perm_df["Feature"], perm_df["Fall in ROC-AUC"]))
    save_model_bundle(
        best_model_name=best_model_name,
        best_model=best_model,
        state=prepared.state,
        feature_importance=importance_map,
        path=MODEL_ARTIFACT_PATH,
    )

    print("\n=== Model Performance on Untouched Test Set (6,000 loans) ===")
    print(metrics_df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print("\n=== Effect of SMOTE (Table 6.3 Comparison) ===")
    print(ablation_df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print("\n=== Top Features by Permutation Importance ===")
    print(perm_df.head(6).to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print("\n=== Strongest Logistic Regression Coefficients ===")
    print(lr_coef_df.head(6)[["Feature", "Coefficient", "Meaning"]].to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print("\n=== Chapter 7: Threshold Optimization Summary ===")
    print(json.dumps(thresh_summary, indent=2))
    print("\n=== Chapter 7: Group Fairness Audit (home_ownership & purpose) ===")
    print(fairness_df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    return {
        "summary": summary,
        "metrics": metrics_df,
        "ablation": ablation_df,
        "best_model_name": best_model_name,
        "permutation_importance": perm_df,
        "lr_coefficients": lr_coef_df,
        "threshold_analysis": thresh_df,
        "threshold_summary": thresh_summary,
        "fairness_audit": fairness_df,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run the end-to-end Credit Risk Modeling pipeline."
    )
    parser.add_argument(
        "--data-path",
        type=Path,
        default=DEFAULT_DATA_PATH,
        help="Path to the lending CSV dataset.",
    )
    parser.add_argument(
        "--regenerate-data",
        action="store_true",
        help="Force regeneration of the synthetic 30,000-row dataset.",
    )
    args = parser.parse_args()
    run_pipeline(data_path=args.data_path, regenerate_data=args.regenerate_data)


if __name__ == "__main__":
    main()

