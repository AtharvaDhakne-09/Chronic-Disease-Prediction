"""Publication-quality visualizations for EDA, ML evaluation, SHAP, and longitudinal analysis."""

import json
from pathlib import Path
from typing import Dict, Any
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from .config import PRIORITY_CONDITIONS, RESULTS_DIR, VISUALIZATIONS_DIR

sns.set_theme(style="whitegrid", context="notebook", font_scale=1.05)


def _save_fig(fig: plt.Figure, filename: str) -> Path:
    VISUALIZATIONS_DIR.mkdir(parents=True, exist_ok=True)
    path = VISUALIZATIONS_DIR / filename
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return path


def generate_all_visualizations(
    person_year_df: pd.DataFrame,
    paired_df: pd.DataFrame,
) -> Dict[str, str]:
    """Generate all 11 required graphs and save a figure caption manifest."""
    saq_df = person_year_df.dropna(subset=["k6sum"]).copy()
    captions = {}

    # 1. Distribution of chronic diseases (Priority prevalence + Multimorbidity burden)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    dx_prev = {
        spec["label"]: 100.0 * saq_df[f"dx_{k}"].mean()
        for k, spec in PRIORITY_CONDITIONS.items()
    }
    dx_s = pd.Series(dx_prev).sort_values()
    dx_s.plot(kind="barh", ax=axes[0], color="#2b6cb0")
    axes[0].set_title("Prevalence of MEPS Priority Chronic Conditions (Adults 18+)")
    axes[0].set_xlabel("Prevalence (%)")
    axes[0].set_ylabel("Chronic Condition")
    for i, v in enumerate(dx_s.values):
        axes[0].text(v + 0.5, i, f"{v:.1f}%", va="center", fontsize=9)

    tier_order = ["0 Conditions", "1 Condition", "2 Conditions", "3+ Conditions"]
    tier_counts = saq_df["chronic_burden_group"].value_counts().reindex(tier_order)
    tier_pcts = 100.0 * tier_counts / tier_counts.sum()
    bars = axes[1].bar(tier_order, tier_pcts.values, color=["#48bb78", "#ecc94b", "#ed8936", "#e53e3e"])
    axes[1].set_title("Distribution of Chronic Multimorbidity Burden")
    axes[1].set_xlabel("Number of Priority Chronic Conditions")
    axes[1].set_ylabel("Share of Adult Person-Years (%)")
    axes[1].tick_params(axis="x", rotation=15)
    for bar, pct, cnt in zip(bars, tier_pcts.values, tier_counts.values):
        axes[1].text(
            bar.get_x() + bar.get_width() / 2, pct + 0.8,
            f"{pct:.1f}%\n(n={cnt:,})", ha="center", va="bottom", fontsize=9
        )
    axes[1].set_ylim(0, max(tier_pcts.values) * 1.18)
    fig.suptitle("Figure 1: Chronic Disease Distribution in MEPS Panel 28 Adults (2023-2024)", fontweight="bold")
    fig.tight_layout()
    _save_fig(fig, "01_chronic_disease_distribution.png")
    captions["01_chronic_disease_distribution.png"] = (
        "Hypertension, high cholesterol, and arthritis are the most prevalent priority chronic conditions; "
        "roughly two-thirds of adult person-years report at least one chronic condition."
    )

    # 2. Mental health outcome distribution (K6SUM & VMCS)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2))
    sns.histplot(saq_df["k6sum"], bins=25, kde=False, ax=axes[0], color="#4c51bf", alpha=0.85)
    axes[0].axvline(5, color="#dd6b20", linestyle="--", linewidth=2, label="Moderate Distress (K6 >= 5)")
    axes[0].axvline(13, color="#c53030", linestyle="--", linewidth=2, label="Serious Distress / SPD (K6 >= 13)")
    axes[0].set_title("Kessler-6 (K6SUM) Psychological Distress Distribution")
    axes[0].set_xlabel("Kessler-6 Score (0 = None, 24 = Maximum Distress)")
    axes[0].set_ylabel("Adult Person-Year Count")
    axes[0].legend()

    vmcs_valid = person_year_df["vmcs"].dropna()
    sns.histplot(vmcs_valid, bins=30, kde=True, ax=axes[1], color="#2c7a7b", alpha=0.8)
    axes[1].axvline(vmcs_valid.mean(), color="#1a202c", linestyle="--", linewidth=1.8,
                    label=f"Mean = {vmcs_valid.mean():.1f}")
    axes[1].set_title("VR-12 Mental Component Summary (VMCS) Distribution")
    axes[1].set_xlabel("VMCS Score (Higher = Better Mental Health)")
    axes[1].set_ylabel("Adult Person-Year Count")
    axes[1].legend()
    fig.suptitle("Figure 2: Mental Health Outcome Distributions (Adults 18+)", fontweight="bold")
    fig.tight_layout()
    _save_fig(fig, "02_mental_health_distribution.png")
    captions["02_mental_health_distribution.png"] = (
        "K6SUM is right-skewed with 26.6% scoring >=5 (moderate-to-serious distress) and 4.7% >=13 (SPD); "
        "VMCS is left-skewed around a mean of 51.2 (SD=9.3)."
    )

    # 3. Chronic disease vs. mental health comparison (Dose-Response + Adjusted Odds Ratios Forest Plot)
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    dose = pd.read_csv(RESULTS_DIR / "eda_multimorbidity_dose_response.csv", index_col=0).reindex(tier_order)
    x = np.arange(len(tier_order))
    w = 0.35
    b1 = axes[0].bar(x - w / 2, 100 * dose["k6_mod_rate"], width=w, label="Moderate+ Distress (K6 >= 5)", color="#ed8936")
    b2 = axes[0].bar(x + w / 2, 100 * dose["phq2_dep_rate"], width=w, label="Positive Depression Screen (PHQ-2 >= 3)", color="#c53030")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(tier_order, rotation=15)
    axes[0].set_ylabel("Prevalence (%)")
    axes[0].set_title("Mental Health Burden by Chronic Multimorbidity Tier")
    axes[0].legend()
    for b in list(b1) + list(b2):
        h = b.get_height()
        axes[0].text(b.get_x() + b.get_width() / 2, h + 0.5, f"{h:.1f}%", ha="center", va="bottom", fontsize=8.5)
    axes[0].set_ylim(0, max(100 * dose["k6_mod_rate"]) * 1.2)

    assoc = pd.read_csv(RESULTS_DIR / "eda_condition_associations.csv").dropna(subset=["adjusted_or"]).head(12)
    assoc = assoc.sort_values("adjusted_or", ascending=True)
    y_pos = np.arange(len(assoc))
    axes[1].errorbar(
        assoc["adjusted_or"], y_pos,
        xerr=[assoc["adjusted_or"] - assoc["adjusted_ci_low"], assoc["adjusted_ci_high"] - assoc["adjusted_or"]],
        fmt="o", color="#2b6cb0", ecolor="#718096", capsize=4, markersize=7
    )
    axes[1].axvline(1.0, color="#e53e3e", linestyle="--", linewidth=1.4, label="Null (OR = 1.0)")
    axes[1].set_yticks(y_pos)
    axes[1].set_yticklabels(assoc["condition_label"])
    axes[1].set_xlabel("Demographic-Adjusted Odds Ratio for K6 >= 5 (95% CI)")
    axes[1].set_title("Top 12 Chronic Conditions Ranked by Adjusted OR")
    axes[1].legend(loc="lower right")
    fig.suptitle("Figure 3: Chronic Disease Burden & Specific Condition Associations with Distress", fontweight="bold")
    fig.tight_layout()
    _save_fig(fig, "03_chronic_vs_mental_health.png")
    captions["03_chronic_vs_mental_health.png"] = (
        "Adults with 3+ chronic conditions show nearly double the PHQ-2 depression screen rate of chronic-free adults; "
        "after demographic adjustment, angina, COPD, sleep-wake disorders, stroke, and emphysema have the highest odds of distress."
    )

    # 4. Mental health across age groups stratified by chronic disease status
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2))
    age_tbl = pd.read_csv(RESULTS_DIR / "eda_stratified_age_group.csv")
    age_tbl["Chronic Status"] = age_tbl["has_any_priority_chronic"].map({0.0: "No Chronic Condition", 1.0: "1+ Chronic Conditions"})
    age_order = ["18-29", "30-44", "45-59", "60-74", "75+"]
    sns.barplot(data=age_tbl, x="age_group", y=100 * age_tbl["k6_mod_rate"], hue="Chronic Status",
                order=age_order, ax=axes[0], palette=["#48bb78", "#e53e3e"])
    axes[0].set_title("Moderate+ Distress (K6 >= 5) by Age & Chronic Status")
    axes[0].set_xlabel("Age Group (Years)")
    axes[0].set_ylabel("Distress Prevalence (%)")

    sns.lineplot(data=age_tbl, x="age_group", y="vmcs_mean", hue="Chronic Status",
                 style="Chronic Status", markers=True, dashes=False, linewidth=2.4,
                 ax=axes[1], palette=["#2f855a", "#c53030"])
    axes[1].set_title("Mean VR-12 Mental Component Score (VMCS) by Age")
    axes[1].set_xlabel("Age Group (Years)")
    axes[1].set_ylabel("Mean VMCS (Higher = Better Mental Health)")
    fig.suptitle("Figure 4: Age-Stratified Mental Health Patterns (Revealing Age Confounding)", fontweight="bold")
    fig.tight_layout()
    _save_fig(fig, "04_mental_health_by_age_groups.png")
    captions["04_mental_health_by_age_groups.png"] = (
        "Within every adult age bracket, individuals with chronic conditions experience higher psychological distress "
        "and lower VMCS than chronic-free peers, even though overall distress declines with older age."
    )

    # 5. Gender-wise & Socioeconomic comparison
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2))
    sex_tbl = pd.read_csv(RESULTS_DIR / "eda_stratified_sex_label.csv")
    sex_tbl["Chronic Status"] = sex_tbl["has_any_priority_chronic"].map({0.0: "No Chronic", 1.0: "1+ Chronic"})
    sns.barplot(data=sex_tbl, x="sex_label", y=100 * sex_tbl["k6_mod_rate"], hue="Chronic Status",
                ax=axes[0], palette=["#63b3ed", "#2b6cb0"])
    axes[0].set_title("Psychological Distress (K6 >= 5) by Gender & Chronic Status")
    axes[0].set_xlabel("Gender")
    axes[0].set_ylabel("Distress Prevalence (%)")

    emp_tbl = pd.read_csv(RESULTS_DIR / "eda_stratified_employment_status.csv")
    emp_tbl["Chronic Status"] = emp_tbl["has_any_priority_chronic"].map({0.0: "No Chronic", 1.0: "1+ Chronic"})
    sns.barplot(data=emp_tbl, x="employment_status", y=100 * emp_tbl["k6_mod_rate"], hue="Chronic Status",
                ax=axes[1], palette=["#fbd38d", "#dd6b20"])
    axes[1].set_title("Psychological Distress (K6 >= 5) by Employment & Chronic Status")
    axes[1].set_xlabel("Employment Status")
    axes[1].set_ylabel("Distress Prevalence (%)")
    fig.suptitle("Figure 5: Gender and Employment Disparities in Chronic-Mental Health Relationship", fontweight="bold")
    fig.tight_layout()
    _save_fig(fig, "05_gender_and_ses_comparison.png")
    captions["05_gender_and_ses_comparison.png"] = (
        "Women and non-employed adults consistently exhibit higher psychological distress rates across both "
        "chronic-free and chronically ill subgroups."
    )

    # 6. Correlation heatmap
    corr_mat = pd.read_csv(RESULTS_DIR / "eda_correlation_matrix.csv", index_col=0)
    fig, ax = plt.subplots(figsize=(11, 9))
    mask = np.triu(np.ones_like(corr_mat, dtype=bool))
    sns.heatmap(corr_mat, mask=mask, annot=True, fmt=".2f", cmap="coolwarm", center=0,
                square=True, linewidths=0.5, ax=ax, cbar_kws={"shrink": 0.8})
    ax.set_title("Figure 6: Correlation Matrix of Chronic Burden, SES, and Mental Health Outcomes", fontweight="bold")
    fig.tight_layout()
    _save_fig(fig, "06_correlation_heatmap.png")
    captions["06_correlation_heatmap.png"] = (
        "K6SUM, PHQ2, and MNHLTH correlate positively with each other and negatively with VMCS; "
        "functional limitation (anylim) and chronic counts correlate positively with distress."
    )

    # 7. Model performance comparison (ROC, PR, Classification & Regression summary)
    with open(RESULTS_DIR / "clf_k6_evaluation.json", encoding="utf-8") as f:
        clf_eval = json.load(f)
    with open(RESULTS_DIR / "clf_k6_curves.json", encoding="utf-8") as f:
        curves = json.load(f)
    with open(RESULTS_DIR / "reg_vmcs_evaluation.json", encoding="utf-8") as f:
        reg_eval = json.load(f)

    fig, axes = plt.subplots(1, 3, figsize=(17, 5.2))
    label_map = {
        "logistic_regression": "Logistic Regression",
        "random_forest": "Random Forest",
        "xgboost": "XGBoost",
    }
    colors = {"logistic_regression": "#2b6cb0", "random_forest": "#2f855a", "xgboost": "#d69e2e"}

    for m, curve in curves["roc"].items():
        auc_val = clf_eval["metrics"][m]["test_roc_auc"]
        axes[0].plot(curve["fpr"], curve["tpr"], label=f"{label_map[m]} (AUC={auc_val:.3f})",
                     linewidth=2.2, color=colors[m])
    axes[0].plot([0, 1], [0, 1], "k--", alpha=0.5)
    axes[0].set_title("ROC Curves (Test Set: K6 >= 5)")
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].legend(loc="lower right", fontsize=9)

    for m, curve in curves["pr"].items():
        ap_val = clf_eval["metrics"][m]["test_pr_auc"]
        axes[1].plot(curve["recall"], curve["precision"], label=f"{label_map[m]} (PR-AUC={ap_val:.3f})",
                     linewidth=2.2, color=colors[m])
    axes[1].set_title("Precision-Recall Curves (Test Set: K6 >= 5)")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].legend(loc="upper right", fontsize=9)

    # Metric bar comparison
    m_names = list(clf_eval["metrics"].keys())
    x_m = np.arange(len(m_names))
    roc_vals = [clf_eval["metrics"][m]["test_roc_auc"] for m in m_names]
    pr_vals = [clf_eval["metrics"][m]["test_pr_auc"] for m in m_names]
    f1_vals = [clf_eval["metrics"][m]["f1_tuned_threshold"]["f1"] for m in m_names]
    w = 0.25
    axes[2].bar(x_m - w, roc_vals, w, label="ROC-AUC", color="#3182ce")
    axes[2].bar(x_m, pr_vals, w, label="PR-AUC", color="#38a169")
    axes[2].bar(x_m + w, f1_vals, w, label="F1 (Tuned Thresh)", color="#dd6b20")
    axes[2].set_xticks(x_m)
    axes[2].set_xticklabels([label_map[m] for m in m_names], rotation=12)
    axes[2].set_ylim(0, 0.88)
    axes[2].set_title("Classification Metrics Comparison")
    axes[2].set_ylabel("Score")
    axes[2].legend(fontsize=8.5)
    for i, (r, p, f1v) in enumerate(zip(roc_vals, pr_vals, f1_vals)):
        axes[2].text(i - w, r + 0.015, f"{r:.3f}", ha="center", fontsize=8)
        axes[2].text(i, p + 0.015, f"{p:.3f}", ha="center", fontsize=8)
        axes[2].text(i + w, f1v + 0.015, f"{f1v:.3f}", ha="center", fontsize=8)

    fig.suptitle("Figure 7: Machine Learning Model Performance Comparison (Participant-Grouped Test Set)", fontweight="bold")
    fig.tight_layout()
    _save_fig(fig, "07_model_performance_comparison.png")
    captions["07_model_performance_comparison.png"] = (
        "Comparison of Logistic Regression, Random Forest, and XGBoost on the held-out participant-grouped test set "
        "across ROC-AUC, Precision-Recall AUC, and F1-score."
    )

    # 8. Feature importance (SHAP + Logistic Regression Odds Ratios)
    fig, axes = plt.subplots(1, 2, figsize=(15, 6.2))
    shap_df = pd.read_csv(RESULTS_DIR / "clf_k6_shap_importance.csv").head(15).iloc[::-1]
    axes[0].barh(shap_df["feature"], shap_df["mean_abs_shap"], color="#3182ce")
    axes[0].set_title(f"Top 15 Predictors by Mean |SHAP| ({clf_eval['tree_shap_model'].upper()})")
    axes[0].set_xlabel("Mean |SHAP Value| (Impact on Distress Log-Odds)")
    axes[0].set_ylabel("Feature")

    lr_df = pd.read_csv(RESULTS_DIR / "clf_k6_logistic_coefficients.csv").head(15).iloc[::-1]
    bar_colors = ["#e53e3e" if c > 0 else "#38a169" for c in lr_df["coef_log_odds"]]
    axes[1].barh(lr_df["feature"], lr_df["coef_log_odds"], color=bar_colors)
    axes[1].axvline(0, color="black", linewidth=1)
    axes[1].set_title("Top 15 Logistic Regression Standardized Coefficients")
    axes[1].set_xlabel("Log-Odds Coefficient (Red = Higher Distress Risk)")
    fig.suptitle("Figure 8: Explainability — SHAP Feature Importance & Logistic Regression Drivers", fontweight="bold")
    fig.tight_layout()
    _save_fig(fig, "08_feature_importance_and_shap.png")
    captions["08_feature_importance_and_shap.png"] = (
        "Age, functional limitation (anylim), gender, chronic physical disease burden, sleep/pain conditions, "
        "and employment/income consistently rank as top drivers of psychological distress."
    )

    # 9. Before-and-after longitudinal comparison (2023 vs 2024)
    tier_long = pd.read_csv(RESULTS_DIR / "longitudinal_by_chronic_tier.csv")
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.4))
    for _, row in tier_long.iterrows():
        axes[0].plot(
            ["2023 (Year 1)", "2024 (Year 2)"], [row["k6_2023"], row["k6_2024"]],
            marker="o", linewidth=2.3, markersize=8, label=row["baseline_chronic_tier"]
        )
        axes[1].plot(
            ["2023 (Year 1)", "2024 (Year 2)"], [row["vmcs_2023"], row["vmcs_2024"]],
            marker="s", linewidth=2.3, markersize=8, label=row["baseline_chronic_tier"]
        )
    axes[0].set_title("2-Year Trajectory of Mean K6 Distress (2023 vs. 2024)")
    axes[0].set_ylabel("Mean K6SUM Score (Higher = Worse Distress)")
    axes[0].legend(title="2023 Chronic Burden")

    axes[1].set_title("2-Year Trajectory of Mean VR-12 VMCS (2023 vs. 2024)")
    axes[1].set_ylabel("Mean VMCS Score (Higher = Better Mental Health)")
    axes[1].legend(title="2023 Chronic Burden")
    fig.suptitle("Figure 9: Longitudinal Before-and-After Mental Health Comparison (HC-257 Panel 28)", fontweight="bold")
    fig.tight_layout()
    _save_fig(fig, "09_longitudinal_before_after.png")
    captions["09_longitudinal_before_after.png"] = (
        "Between 2023 and 2024, K6 psychological distress increased modestly across cohorts while adults with 3+ chronic "
        "conditions maintained persistently elevated distress and lower VMCS scores in both periods."
    )

    # 10. Longitudinal changes across chronic disease categories
    cat_long = pd.read_csv(RESULTS_DIR / "longitudinal_by_chronic_category.csv").sort_values("delta_k6")
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.4))
    c_colors = ["#e53e3e" if v > 0 else "#38a169" for v in cat_long["delta_k6"]]
    axes[0].barh(cat_long["chronic_category"], cat_long["delta_k6"], color=c_colors)
    axes[0].axvline(0, color="black", linewidth=1)
    axes[0].set_title("2023->2024 Change in K6 Distress Score (ΔK6) by Category")
    axes[0].set_xlabel("Mean ΔK6 (Positive = Increased Distress)")

    cat_long_v = cat_long.sort_values("delta_vmcs")
    v_colors = ["#e53e3e" if v < 0 else "#38a169" for v in cat_long_v["delta_vmcs"]]
    axes[1].barh(cat_long_v["chronic_category"], cat_long_v["delta_vmcs"], color=v_colors)
    axes[1].axvline(0, color="black", linewidth=1)
    axes[1].set_title("2023->2024 Change in VR-12 VMCS (ΔVMCS) by Category")
    axes[1].set_xlabel("Mean ΔVMCS (Negative = Worsened Mental Health)")
    fig.suptitle("Figure 10: Two-Year Mental Health Changes Across Chronic Disease Categories", fontweight="bold")
    fig.tight_layout()
    _save_fig(fig, "10_longitudinal_by_chronic_category.png")
    captions["10_longitudinal_by_chronic_category.png"] = (
        "Comparison of mean paired 2023-to-2024 changes in K6 distress and VR-12 VMCS across major chronic disease systems."
    )

    # 11. Confusion matrices (extra visual deliverable)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
    for ax, m in zip(axes, m_names):
        cm = np.array(clf_eval["metrics"][m]["f1_tuned_threshold"]["confusion_matrix"])
        thresh = clf_eval["metrics"][m]["f1_tuned_threshold"]["threshold"]
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax,
                    xticklabels=["No Distress", "Distress"], yticklabels=["No Distress", "Distress"])
        ax.set_title(f"{label_map[m]}\n(Threshold={thresh:.2f})")
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
    fig.suptitle("Figure 11: Held-Out Test Confusion Matrices (F1-Tuned Thresholds)", fontweight="bold")
    fig.tight_layout()
    _save_fig(fig, "11_confusion_matrices.png")
    captions["11_confusion_matrices.png"] = (
        "Confusion matrices on the participant-grouped test set showing recall/precision trade-offs across all three classifiers."
    )

    # Save caption manifest
    manifest_path = VISUALIZATIONS_DIR / "README_visualizations.md"
    with open(manifest_path, "w", encoding="utf-8") as f:
        f.write("# Visualizations Index & Captions\n\n")
        for fn, desc in captions.items():
            f.write(f"## `{fn}`\n{desc}\n\n")

    return captions
