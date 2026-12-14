"""Exploratory Data Analysis (EDA) and statistical association testing."""

import json
from typing import Dict, Any, List
import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.api as sm
import statsmodels.formula.api as smf

from .config import PRIORITY_CONDITIONS, VERIFIED_CHRONIC_PHYSICAL_CCSR, NON_PRIORITY_CHRONIC_CCSR, RESULTS_DIR


def _odds_ratio_and_ci(a: int, b: int, c: int, d: int) -> Dict[str, float]:
    """Compute unadjusted Odds Ratio, 95% CI, and chi-square p-value from a 2x2 table."""
    # Add 0.5 continuity correction only if any cell is 0
    if min(a, b, c, d) == 0:
        a, b, c, d = a + 0.5, b + 0.5, c + 0.5, d + 0.5
    or_val = (a * d) / (b * c)
    se = np.sqrt(1 / a + 1 / b + 1 / c + 1 / d)
    ci_low = np.exp(np.log(or_val) - 1.96 * se)
    ci_high = np.exp(np.log(or_val) + 1.96 * se)
    _, p_val, _, _ = stats.chi2_contingency([[a, b], [c, d]])
    return {
        "odds_ratio": round(float(or_val), 3),
        "ci_95_low": round(float(ci_low), 3),
        "ci_95_high": round(float(ci_high), 3),
        "p_value": float(p_val),
    }


def run_eda(person_year_df: pd.DataFrame) -> Dict[str, Any]:
    """Perform statistical EDA on adult person-year dataset and export summary tables."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    saq_df = person_year_df.dropna(subset=["k6sum"]).copy()

    # 1. Any chronic condition vs none (using 12 priority conditions)
    grp_any = saq_df.dropna(subset=["has_any_priority_chronic"]).groupby("has_any_priority_chronic").agg(
        n=("DUPERSID", "count"),
        k6_mean=("k6sum", "mean"),
        k6_sd=("k6sum", "std"),
        k6_mod_rate=("target_k6_moderate_distress", "mean"),
        k6_spd_rate=("target_k6_spd", "mean"),
        phq2_dep_rate=("target_phq2_depression", "mean"),
        mnhlth_fp_rate=("target_mnhlth_fair_poor", "mean"),
        vmcs_mean=("vmcs", "mean"),
    ).round(4)
    grp_any.index = ["No Priority Chronic (0)", "Any Priority Chronic (1+)"]
    grp_any.to_csv(RESULTS_DIR / "eda_any_chronic_vs_mh.csv")

    # Statistical tests for any chronic vs none
    no_c = saq_df[saq_df["has_any_priority_chronic"] == 0]
    yes_c = saq_df[saq_df["has_any_priority_chronic"] == 1]
    u_k6, p_k6 = stats.mannwhitneyu(yes_c["k6sum"], no_c["k6sum"], alternative="two-sided")
    t_vmcs, p_vmcs = stats.ttest_ind(
        yes_c["vmcs"].dropna(), no_c["vmcs"].dropna(), equal_var=False
    )
    a = int((yes_c["target_k6_moderate_distress"] == 1).sum())
    b = int((yes_c["target_k6_moderate_distress"] == 0).sum())
    c = int((no_c["target_k6_moderate_distress"] == 1).sum())
    d = int((no_c["target_k6_moderate_distress"] == 0).sum())
    or_any_k6 = _odds_ratio_and_ci(a, b, c, d)

    # 2. Dose-response by chronic burden tier (0, 1, 2, 3+)
    tier_order = ["0 Conditions", "1 Condition", "2 Conditions", "3+ Conditions"]
    dose_tbl = saq_df.groupby("chronic_burden_group").agg(
        n=("DUPERSID", "count"),
        k6_mean=("k6sum", "mean"),
        k6_mod_rate=("target_k6_moderate_distress", "mean"),
        k6_spd_rate=("target_k6_spd", "mean"),
        phq2_dep_rate=("target_phq2_depression", "mean"),
        mnhlth_fp_rate=("target_mnhlth_fair_poor", "mean"),
        vmcs_mean=("vmcs", "mean"),
    ).reindex(tier_order).round(4)
    dose_tbl.to_csv(RESULTS_DIR / "eda_multimorbidity_dose_response.csv")

    spearman_r, spearman_p = stats.spearmanr(
        saq_df["n_priority_chronic"], saq_df["k6sum"], nan_policy="omit"
    )

    # 3. Individual condition associations (unadjusted OR & demographic-adjusted GEE/clustered OR)
    cond_specs: List[tuple] = [
        (f"dx_{k}", v["label"], "MEPS Priority") for k, v in PRIORITY_CONDITIONS.items()
    ] + [
        (VERIFIED_CHRONIC_PHYSICAL_CCSR[code][0], VERIFIED_CHRONIC_PHYSICAL_CCSR[code][1], "CCSR Physical")
        for code in NON_PRIORITY_CHRONIC_CCSR
    ]

    # Prepare covariate-complete subset for adjusted logistic regression (clustered SE by DUPERSID)
    adj_df = saq_df.dropna(
        subset=["target_k6_moderate_distress", "age", "is_female", "education_level",
                "employment_status", "income_group", "racethx_label", "survey_year"]
    ).copy()

    cond_rows = []
    for col, label, source in cond_specs:
        sub = saq_df.dropna(subset=[col, "target_k6_moderate_distress"])
        prevalence = float(sub[col].mean())
        pos = sub[sub[col] == 1]
        neg = sub[sub[col] == 0]
        if len(pos) < 10:
            continue

        or_unadj = _odds_ratio_and_ci(
            int((pos["target_k6_moderate_distress"] == 1).sum()),
            int((pos["target_k6_moderate_distress"] == 0).sum()),
            int((neg["target_k6_moderate_distress"] == 1).sum()),
            int((neg["target_k6_moderate_distress"] == 0).sum()),
        )

        # Adjusted OR controlling for demographics + SES + year (clustered SE by DUPERSID)
        adj_sub = adj_df.dropna(subset=[col]).copy()
        formula = (
            f"target_k6_moderate_distress ~ {col} + age + is_female + C(racethx_label) + "
            "C(education_level) + C(employment_status) + C(income_group) + C(survey_year)"
        )
        try:
            logit_mod = smf.glm(
                formula=formula, data=adj_sub, family=sm.families.Binomial()
            ).fit(cov_type="cluster", cov_kwds={"groups": adj_sub["DUPERSID"]})
            adj_or = float(np.exp(logit_mod.params[col]))
            ci = np.exp(logit_mod.conf_int().loc[col])
            adj_ci_low, adj_ci_high = float(ci[0]), float(ci[1])
            adj_p = float(logit_mod.pvalues[col])
        except Exception:
            adj_or, adj_ci_low, adj_ci_high, adj_p = np.nan, np.nan, np.nan, np.nan

        cond_rows.append({
            "feature": col,
            "condition_label": label,
            "source": source,
            "n_with_condition": int(len(pos)),
            "prevalence_pct": round(100 * prevalence, 2),
            "distress_rate_with_cond_pct": round(100 * float(pos["target_k6_moderate_distress"].mean()), 2),
            "distress_rate_without_cond_pct": round(100 * float(neg["target_k6_moderate_distress"].mean()), 2),
            "mean_k6_with_cond": round(float(pos["k6sum"].mean()), 3),
            "mean_vmcs_with_cond": round(float(pos["vmcs"].mean()), 3),
            "unadjusted_or": or_unadj["odds_ratio"],
            "unadjusted_p": or_unadj["p_value"],
            "adjusted_or": round(adj_or, 3) if not np.isnan(adj_or) else np.nan,
            "adjusted_ci_low": round(adj_ci_low, 3) if not np.isnan(adj_ci_low) else np.nan,
            "adjusted_ci_high": round(adj_ci_high, 3) if not np.isnan(adj_ci_high) else np.nan,
            "adjusted_p": adj_p,
        })

    cond_assoc_df = pd.DataFrame(cond_rows).sort_values("adjusted_or", ascending=False)
    cond_assoc_df.to_csv(RESULTS_DIR / "eda_condition_associations.csv", index=False)

    # 4. Demographic stratifications (Age, Sex, Income, Education, Employment) x Chronic Status
    demo_tables = {}
    for demo_col in ["age_group", "sex_label", "income_group", "education_level", "employment_status"]:
        tbl = (
            saq_df.dropna(subset=[demo_col, "has_any_priority_chronic"])
            .groupby([demo_col, "has_any_priority_chronic"])
            .agg(
                n=("DUPERSID", "count"),
                k6_mean=("k6sum", "mean"),
                k6_mod_rate=("target_k6_moderate_distress", "mean"),
                phq2_dep_rate=("target_phq2_depression", "mean"),
                vmcs_mean=("vmcs", "mean"),
            )
            .round(4)
            .reset_index()
        )
        tbl.to_csv(RESULTS_DIR / f"eda_stratified_{demo_col}.csv", index=False)
        demo_tables[demo_col] = tbl.to_dict(orient="records")

    # 5. Correlation matrix of key numeric variables
    corr_cols = [
        "age", "is_female", "educyr", "log_faminc", "povlev",
        "n_priority_chronic", "ccsr_nonpriority_chronic_count", "n_total_chronic_physical",
        "anylim", "k6sum", "phq2", "vmcs", "mnhlth"
    ]
    corr_mat = saq_df[corr_cols].corr().round(4)
    corr_mat.to_csv(RESULTS_DIR / "eda_correlation_matrix.csv")

    # 6. Concordance check with diagnosed MBD conditions in HC-249/HC-255 (validation only)
    mbd_check = saq_df.groupby("diag_any_mbd_ccsr").agg(
        n=("DUPERSID", "count"),
        k6_mean=("k6sum", "mean"),
        k6_mod_rate=("target_k6_moderate_distress", "mean"),
        phq2_dep_rate=("target_phq2_depression", "mean"),
        vmcs_mean=("vmcs", "mean"),
    ).round(4)

    summary = {
        "saq_person_year_n": int(len(saq_df)),
        "saq_unique_adults": int(saq_df["DUPERSID"].nunique()),
        "any_chronic_vs_none_k6_mod_or": or_any_k6,
        "any_chronic_vs_none_k6_mannwhitney_p": float(p_k6),
        "any_chronic_vs_none_vmcs_ttest_p": float(p_vmcs),
        "n_priority_chronic_vs_k6_spearman_r": round(float(spearman_r), 4),
        "n_priority_chronic_vs_k6_spearman_p": float(spearman_p),
        "top_5_adjusted_or_conditions": cond_assoc_df.head(5)[
            ["condition_label", "adjusted_or", "adjusted_ci_low", "adjusted_ci_high", "adjusted_p"]
        ].to_dict(orient="records"),
        "mbd_concordance_validation": mbd_check.to_dict(orient="index"),
    }
    with open(RESULTS_DIR / "eda_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    return summary
