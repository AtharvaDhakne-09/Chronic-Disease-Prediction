"""Two-year longitudinal before-and-after analysis (2023 vs. 2024, MEPS HC-257 Panel 28)."""

import json
from typing import Dict, Any
import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.api as sm
import statsmodels.formula.api as smf
from statsmodels.stats.contingency_tables import mcnemar

from .config import RESULTS_DIR


def _paired_summary(df: pd.DataFrame, col_2023: str, col_2024: str) -> Dict[str, Any]:
    """Run paired t-test and Wilcoxon signed-rank test on complete pairs."""
    sub = df.dropna(subset=[col_2023, col_2024])
    x1 = sub[col_2023].astype(float)
    x2 = sub[col_2024].astype(float)
    diff = x2 - x1
    t_stat, t_p = stats.ttest_rel(x2, x1)
    try:
        w_stat, w_p = stats.wilcoxon(x2, x1)
    except ValueError:
        w_stat, w_p = np.nan, np.nan
    return {
        "n_pairs": int(len(sub)),
        "mean_2023": round(float(x1.mean()), 4),
        "sd_2023": round(float(x1.std()), 4),
        "mean_2024": round(float(x2.mean()), 4),
        "sd_2024": round(float(x2.std()), 4),
        "mean_change_2024_minus_2023": round(float(diff.mean()), 4),
        "sd_change": round(float(diff.std()), 4),
        "paired_t_stat": round(float(t_stat), 4),
        "paired_t_p": float(t_p),
        "wilcoxon_p": float(w_p) if not np.isnan(w_p) else None,
    }


def _mcnemar_summary(df: pd.DataFrame, col_2023: str, col_2024: str) -> Dict[str, Any]:
    """Run McNemar's test on paired binary mental health status."""
    sub = df.dropna(subset=[col_2023, col_2024])
    y1 = sub[col_2023].astype(int)
    y2 = sub[col_2024].astype(int)
    n00 = int(((y1 == 0) & (y2 == 0)).sum())
    n01 = int(((y1 == 0) & (y2 == 1)).sum())
    n10 = int(((y1 == 1) & (y2 == 0)).sum())
    n11 = int(((y1 == 1) & (y2 == 1)).sum())
    res = mcnemar([[n00, n01], [n10, n11]], exact=False, correction=True)
    return {
        "n_pairs": int(len(sub)),
        "rate_2023": round(float(y1.mean()), 4),
        "rate_2024": round(float(y2.mean()), 4),
        "persisted_neg_00": n00,
        "worsened_01": n01,
        "improved_10": n10,
        "persisted_pos_11": n11,
        "mcnemar_stat": round(float(res.statistic), 4),
        "mcnemar_p": float(res.pvalue),
    }


def run_longitudinal_analysis(
    paired_df: pd.DataFrame, person_year_df: pd.DataFrame
) -> Dict[str, Any]:
    """
    Investigate 2023 -> 2024 mental health trajectories across chronic disease status,
    multimorbidity tiers, and chronic condition categories using paired tests, change-score
    regression, GEE, and Linear Mixed-Effects models.
    """
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Overall paired comparisons (2023 vs 2024)
    overall_paired = {
        "k6sum": _paired_summary(paired_df, "k6sum_2023", "k6sum_2024"),
        "phq2": _paired_summary(paired_df, "phq2_2023", "phq2_2024"),
        "vmcs": _paired_summary(paired_df, "vmcs_2023", "vmcs_2024"),
        "mnhlth": _paired_summary(paired_df, "mnhlth_2023", "mnhlth_2024"),
        "mcnemar_k6_ge5": _mcnemar_summary(
            paired_df, "target_k6_moderate_distress_2023", "target_k6_moderate_distress_2024"
        ),
        "mcnemar_phq2_ge3": _mcnemar_summary(
            paired_df, "target_phq2_depression_2023", "target_phq2_depression_2024"
        ),
        "mcnemar_mnhlth_ge4": _mcnemar_summary(
            paired_df, "target_mnhlth_fair_poor_2023", "target_mnhlth_fair_poor_2024"
        ),
    }

    # 2. Paired changes stratified by baseline (2023) chronic disease burden
    tier_order = ["0 Conditions", "1 Condition", "2 Conditions", "3+ Conditions"]
    tier_rows = []
    for tier in tier_order:
        sub = paired_df[paired_df["chronic_burden_group_2023"] == tier]
        k6_res = _paired_summary(sub, "k6sum_2023", "k6sum_2024")
        vmcs_res = _paired_summary(sub, "vmcs_2023", "vmcs_2024")
        mn_res = _paired_summary(sub, "mnhlth_2023", "mnhlth_2024")
        mc_k6 = _mcnemar_summary(
            sub, "target_k6_moderate_distress_2023", "target_k6_moderate_distress_2024"
        )
        tier_rows.append({
            "baseline_chronic_tier": tier,
            "k6_n": k6_res["n_pairs"],
            "k6_2023": k6_res["mean_2023"],
            "k6_2024": k6_res["mean_2024"],
            "delta_k6": k6_res["mean_change_2024_minus_2023"],
            "k6_paired_p": k6_res["paired_t_p"],
            "k6_mod_rate_2023": mc_k6["rate_2023"],
            "k6_mod_rate_2024": mc_k6["rate_2024"],
            "vmcs_n": vmcs_res["n_pairs"],
            "vmcs_2023": vmcs_res["mean_2023"],
            "vmcs_2024": vmcs_res["mean_2024"],
            "delta_vmcs": vmcs_res["mean_change_2024_minus_2023"],
            "mnhlth_n": mn_res["n_pairs"],
            "delta_mnhlth": mn_res["mean_change_2024_minus_2023"],
        })
    tier_df = pd.DataFrame(tier_rows)
    tier_df.to_csv(RESULTS_DIR / "longitudinal_by_chronic_tier.csv", index=False)

    # Compare delta_k6 across baseline chronic tiers (ANOVA + Kruskal-Wallis)
    k6_groups = [
        paired_df.loc[paired_df["chronic_burden_group_2023"] == t, "delta_k6"].dropna()
        for t in tier_order
    ]
    f_delta_k6, p_anova_delta_k6 = stats.f_oneway(*k6_groups)
    kw_delta_k6, p_kw_delta_k6 = stats.kruskal(*k6_groups)

    # 3. Longitudinal changes across chronic organ-system categories (2023 baseline)
    sys_specs = [
        ("sys_cardiovascular_2023", "Cardiovascular"),
        ("sys_metabolic_2023", "Metabolic/Endocrine"),
        ("sys_respiratory_2023", "Respiratory"),
        ("sys_musculoskeletal_2023", "Musculoskeletal (Arthritis)"),
        ("sys_cancer_2023", "Cancer"),
        ("ccsr_sleep_disorder_2023", "Sleep-Wake Disorders"),
        ("ccsr_msk_pain_2023", "Chronic MSK Pain"),
    ]
    cat_rows = []
    for col, label in sys_specs:
        if col not in paired_df.columns:
            continue
        sub = paired_df[paired_df[col] == 1]
        k6_res = _paired_summary(sub, "k6sum_2023", "k6sum_2024")
        vmcs_res = _paired_summary(sub, "vmcs_2023", "vmcs_2024")
        cat_rows.append({
            "chronic_category": label,
            "k6_n": k6_res["n_pairs"],
            "k6_2023": k6_res["mean_2023"],
            "k6_2024": k6_res["mean_2024"],
            "delta_k6": k6_res["mean_change_2024_minus_2023"],
            "k6_paired_p": k6_res["paired_t_p"],
            "vmcs_2023": vmcs_res["mean_2023"],
            "vmcs_2024": vmcs_res["mean_2024"],
            "delta_vmcs": vmcs_res["mean_change_2024_minus_2023"],
            "vmcs_paired_p": vmcs_res["paired_t_p"],
        })
    cat_df = pd.DataFrame(cat_rows)
    cat_df.to_csv(RESULTS_DIR / "longitudinal_by_chronic_category.csv", index=False)

    # 4. Change-score OLS regression (predicting delta_k6 controlling for baseline K6, chronic burden, and SES)
    chg_df = paired_df.dropna(
        subset=[
            "delta_k6", "k6sum_2023", "n_priority_chronic_2023", "age_2023",
            "sex_label", "education_level_2023", "employment_status_2023", "income_group_2023",
        ]
    ).copy()
    chg_ols = smf.ols(
        "delta_k6 ~ k6sum_2023 + n_priority_chronic_2023 + delta_n_priority_chronic + "
        "age_2023 + C(sex_label) + C(education_level_2023) + C(employment_status_2023) + C(income_group_2023)",
        data=chg_df,
    ).fit(cov_type="HC3")

    chg_coef_tbl = pd.DataFrame({
        "term": chg_ols.params.index,
        "coef": np.round(chg_ols.params.values, 4),
        "se": np.round(chg_ols.bse.values, 4),
        "p_value": np.round(chg_ols.pvalues.values, 6),
    })
    chg_coef_tbl.to_csv(RESULTS_DIR / "longitudinal_change_score_ols.csv", index=False)

    # 5. Generalized Estimating Equations (GEE) & Linear Mixed-Effects Model (LMM)
    # Using person_year_adults restricted to adults observed in BOTH years for clean longitudinal panel
    both_ids = set(paired_df["DUPERSID"])
    panel_df = person_year_df[person_year_df["DUPERSID"].isin(both_ids)].dropna(
        subset=[
            "k6sum", "vmcs", "has_any_priority_chronic", "n_priority_chronic",
            "age", "is_female", "education_level", "employment_status", "income_group",
        ]
    ).sort_values(["DUPERSID", "survey_year"]).copy()
    panel_df["year_2024"] = (panel_df["survey_year"] == 2024).astype(int)

    # GEE Gaussian for K6SUM (Exchangeable correlation within participant)
    gee_k6 = smf.gee(
        "k6sum ~ year_2024 * has_any_priority_chronic + age + is_female + "
        "C(education_level) + C(employment_status) + C(income_group)",
        groups="DUPERSID",
        data=panel_df,
        family=sm.families.Gaussian(),
        cov_struct=sm.cov_struct.Exchangeable(),
    ).fit()

    # GEE Binomial for K6 >= 5 (population-averaged longitudinal Odds Ratios)
    gee_bin = smf.gee(
        "target_k6_moderate_distress ~ year_2024 * has_any_priority_chronic + age + is_female + "
        "C(education_level) + C(employment_status) + C(income_group)",
        groups="DUPERSID",
        data=panel_df,
        family=sm.families.Binomial(),
        cov_struct=sm.cov_struct.Exchangeable(),
    ).fit()

    # Linear Mixed-Effects Model (random intercept per participant) for K6SUM
    lmm_k6 = smf.mixedlm(
        "k6sum ~ year_2024 * n_priority_chronic + age + is_female + "
        "C(education_level) + C(employment_status) + C(income_group)",
        data=panel_df,
        groups=panel_df["DUPERSID"],
    ).fit(reml=False)

    gee_tbl = pd.DataFrame({
        "term": gee_bin.params.index,
        "gee_logit_beta": np.round(gee_bin.params.values, 4),
        "gee_odds_ratio": np.round(np.exp(gee_bin.params.values), 4),
        "gee_p_value": np.round(gee_bin.pvalues.values, 6),
    })
    gee_tbl.to_csv(RESULTS_DIR / "longitudinal_gee_binomial_results.csv", index=False)

    lmm_tbl = pd.DataFrame({
        "term": lmm_k6.fe_params.index,
        "lmm_beta": np.round(lmm_k6.fe_params.values, 4),
        "lmm_se": np.round(lmm_k6.bse_fe.values, 4),
        "lmm_p_value": np.round(lmm_k6.pvalues[lmm_k6.fe_params.index].values, 6),
    })
    lmm_tbl.to_csv(RESULTS_DIR / "longitudinal_lmm_k6_results.csv", index=False)

    summary = {
        "study_design_note": (
            "MEPS HC-257 Panel 28 is a 2-year longitudinal cohort (2023 Round 2 to 2024 Round 4), "
            "NOT an 8- or 9-year follow-up."
        ),
        "paired_adults_total_n": int(len(paired_df)),
        "overall_paired_tests": overall_paired,
        "delta_k6_across_chronic_tiers_anova_p": float(p_anova_delta_k6),
        "delta_k6_across_chronic_tiers_kruskal_p": float(p_kw_delta_k6),
        "change_score_ols_r2": round(float(chg_ols.rsquared), 4),
        "change_score_ols_n_chronic_2023_beta": round(float(chg_ols.params["n_priority_chronic_2023"]), 4),
        "change_score_ols_n_chronic_2023_p": float(chg_ols.pvalues["n_priority_chronic_2023"]),
        "gee_gaussian_k6": {
            "year_2024_beta": round(float(gee_k6.params["year_2024"]), 4),
            "year_2024_p": float(gee_k6.pvalues["year_2024"]),
            "has_chronic_beta": round(float(gee_k6.params["has_any_priority_chronic"]), 4),
            "has_chronic_p": float(gee_k6.pvalues["has_any_priority_chronic"]),
            "interaction_year_x_chronic_beta": round(float(gee_k6.params["year_2024:has_any_priority_chronic"]), 4),
            "interaction_p": float(gee_k6.pvalues["year_2024:has_any_priority_chronic"]),
        },
        "gee_binomial_distress_or": {
            "year_2024_or": round(float(np.exp(gee_bin.params["year_2024"])), 4),
            "year_2024_p": float(gee_bin.pvalues["year_2024"]),
            "has_chronic_or": round(float(np.exp(gee_bin.params["has_any_priority_chronic"])), 4),
            "has_chronic_p": float(gee_bin.pvalues["has_any_priority_chronic"]),
            "interaction_or": round(float(np.exp(gee_bin.params["year_2024:has_any_priority_chronic"])), 4),
            "interaction_p": float(gee_bin.pvalues["year_2024:has_any_priority_chronic"]),
        },
        "lmm_k6": {
            "n_obs": int(lmm_k6.nobs),
            "year_2024_beta": round(float(lmm_k6.fe_params["year_2024"]), 4),
            "year_2024_p": float(lmm_k6.pvalues["year_2024"]),
            "n_priority_chronic_beta": round(float(lmm_k6.fe_params["n_priority_chronic"]), 4),
            "n_priority_chronic_p": float(lmm_k6.pvalues["n_priority_chronic"]),
            "interaction_beta": round(float(lmm_k6.fe_params["year_2024:n_priority_chronic"]), 4),
            "interaction_p": float(lmm_k6.pvalues["year_2024:n_priority_chronic"]),
        },
    }
    with open(RESULTS_DIR / "longitudinal_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    return summary
