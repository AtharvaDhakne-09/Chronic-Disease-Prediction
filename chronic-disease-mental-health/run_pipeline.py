"""End-to-end reproducible runner for the MEPS Chronic Disease & Mental Health ML pipeline."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.data_loader import load_raw_datasets, inspect_datasets, write_inspection_report
from src.preprocessing import preprocess_and_merge
from src.feature_engineering import engineer_person_year_features, engineer_longitudinal_features
from src.eda import run_eda
from src.train import train_classification_suite, train_regression_suite
from src.evaluate import evaluate_classification_suite, evaluate_regression_suite
from src.longitudinal_analysis import run_longitudinal_analysis
from src.visualizations import generate_all_visualizations
from src.config import RESULTS_DIR


def main() -> None:
    print("[1/7] Loading raw MEPS datasets & writing inspection report...")
    datasets = load_raw_datasets(use_parquet_cache=True)
    inventory = inspect_datasets(datasets)
    write_inspection_report(inventory)

    print("[2/7] Preprocessing & merging HC-257 with HC-249 and HC-255...")
    py_raw, paired_raw, audit = preprocess_and_merge(datasets)

    print("[3/7] Engineering chronic disease and demographic features...")
    person_year_df = engineer_person_year_features(py_raw)
    paired_df = engineer_longitudinal_features(paired_raw)

    print("[4/7] Running exploratory data analysis & statistical tests...")
    eda_summary = run_eda(person_year_df)

    print("[5/7] Training & evaluating Classification and Regression models...")
    clf_k6_bundle = train_classification_suite(person_year_df, "target_k6_moderate_distress", "clf_k6")
    clf_k6_eval = evaluate_classification_suite(clf_k6_bundle, "clf_k6")

    clf_phq_bundle = train_classification_suite(person_year_df, "target_phq2_depression", "clf_phq2")
    clf_phq_eval = evaluate_classification_suite(clf_phq_bundle, "clf_phq2")

    reg_vmcs_bundle = train_regression_suite(person_year_df, "vmcs", "reg_vmcs")
    reg_vmcs_eval = evaluate_regression_suite(reg_vmcs_bundle, "reg_vmcs")

    reg_k6_bundle = train_regression_suite(person_year_df, "k6sum", "reg_k6sum")
    reg_k6_eval = evaluate_regression_suite(reg_k6_bundle, "reg_k6sum")

    print("[6/7] Running 2-year longitudinal analysis (2023 vs. 2024)...")
    long_summary = run_longitudinal_analysis(paired_df, person_year_df)

    print("[7/7] Generating visualizations...")
    captions = generate_all_visualizations(person_year_df, paired_df)

    # Save consolidated model comparison markdown report
    md_lines = [
        "# Model Comparison Report",
        "",
        "## 1. Classification: Moderate-to-Serious Psychological Distress (`K6SUM >= 5`)",
        f"- Train/Test Split: Participant-grouped (`DUPERSID`), 0 ID overlap; Train N={clf_k6_bundle['configs']['train_rows']:,}, Test N={clf_k6_bundle['configs']['test_rows']:,}.",
        "",
        "| Model | CV ROC-AUC | Test ROC-AUC | Test PR-AUC | Accuracy (0.5) | F1 (0.5) | F1 (Tuned) | Precision (Tuned) | Recall (Tuned) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for m, vals in clf_k6_eval["metrics"].items():
        d = vals["default_thresh_0.5"]
        t = vals["f1_tuned_threshold"]
        md_lines.append(
            f"| {m} | {vals['cv_roc_auc']:.4f} | {vals['test_roc_auc']:.4f} | {vals['test_pr_auc']:.4f} | "
            f"{d['accuracy']:.4f} | {d['f1']:.4f} | {t['f1']:.4f} | {t['precision']:.4f} | {t['recall']:.4f} |"
        )

    md_lines += [
        "",
        f"**Best Classifier (by Test ROC-AUC & PR-AUC)**: `{clf_k6_eval['best_model']}`",
        "",
        "## 2. Secondary Classification Check: Positive Depression Screen (`PHQ2 >= 3`)",
        "| Model | CV ROC-AUC | Test ROC-AUC | Test PR-AUC | F1 (Tuned) |",
        "|---|---:|---:|---:|---:|",
    ]
    for m, vals in clf_phq_eval["metrics"].items():
        md_lines.append(
            f"| {m} | {vals['cv_roc_auc']:.4f} | {vals['test_roc_auc']:.4f} | {vals['test_pr_auc']:.4f} | "
            f"{vals['f1_tuned_threshold']['f1']:.4f} |"
        )

    md_lines += [
        "",
        "## 3. Continuous Regression: VR-12 Mental Component Summary (`VMCS`) & `K6SUM`",
        "| Target | Model | CV R2 | Test MAE | Test MSE | Test RMSE | Test R2 |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for target_label, ev in [("VMCS", reg_vmcs_eval), ("K6SUM", reg_k6_eval)]:
        for m, vals in ev["metrics"].items():
            md_lines.append(
                f"| {target_label} | {m} | {vals['cv_r2']:.4f} | {vals['test_mae']:.4f} | "
                f"{vals['test_mse']:.4f} | {vals['test_rmse']:.4f} | {vals['test_r2']:.4f} |"
            )

    with open(RESULTS_DIR / "model_comparison_report.md", "w", encoding="utf-8") as f:
        f.write("\n".join(md_lines) + "\n")

    print("Pipeline complete! Figures generated:", len(captions))


if __name__ == "__main__":
    main()
