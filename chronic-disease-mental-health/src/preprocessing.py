"""Preprocessing, sentinel code cleaning, condition deduplication, and merging."""

import json
from typing import Dict, Tuple, Any
import numpy as np
import pandas as pd

from .config import (
    MEPS_MISSING_CODES,
    MEPS_MISSING_STR_CODES,
    PRIORITY_CONDITIONS,
    VERIFIED_CHRONIC_PHYSICAL_CCSR,
    NON_PRIORITY_CHRONIC_CCSR,
    MENTAL_HEALTH_CCSR_PREFIX,
    PROCESSED_DIR,
    RESULTS_DIR,
)


def clean_meps_numeric(series: pd.Series, allow_genuine_negative: bool = False) -> pd.Series:
    """Replace MEPS sentinel missing codes (-1, -7, -8, -9, -10, -15) with NaN."""
    s = pd.to_numeric(series, errors="coerce")
    if allow_genuine_negative:
        return s.where(~s.isin(MEPS_MISSING_CODES), np.nan)
    return s.where(~s.isin(MEPS_MISSING_CODES) & (s >= 0), np.nan)


def clean_yes_no_flag(series: pd.Series) -> pd.Series:
    """Convert MEPS 1=Yes / 2=No indicators to binary 1.0 / 0.0 with sentinels as NaN."""
    s = pd.to_numeric(series, errors="coerce")
    return pd.Series(
        np.where(s == 1, 1.0, np.where(s == 2, 0.0, np.nan)),
        index=series.index,
        dtype="float64",
    )


def aggregate_conditions_for_year(
    cond_df: pd.DataFrame, valid_ids: set, year: int
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Aggregate person-level medical condition records (HC-249 or HC-255) for participants in HC-257.

    Carefully deduplicates by (DUPERSID, CCSR1X) so multiple healthcare encounters for the same
    condition are counted once. Strictly separates physical chronic CCSR codes from MBD* mental
    health codes to prevent target leakage.
    """
    sub = cond_df[cond_df["DUPERSID"].isin(valid_ids)].copy()
    sub["CCSR1X"] = sub["CCSR1X"].astype(str).str.strip()
    sub["ICD10CDX"] = sub["ICD10CDX"].astype(str).str.strip()

    n_raw_rows = len(sub)
    sub = sub.drop_duplicates()
    n_dedup_exact = len(sub)

    # Filter out missing CCSR1X sentinels for condition category counting
    valid_ccsr = sub[~sub["CCSR1X"].isin(MEPS_MISSING_STR_CODES) & (sub["CCSR1X"] != "nan")].copy()

    # Deduplicate by (DUPERSID, CCSR1X) to get distinct condition categories per person
    person_ccsr = valid_ccsr[["DUPERSID", "CCSR1X"]].drop_duplicates()

    # Build binary flags for verified chronic physical CCSR categories
    agg = pd.DataFrame({"DUPERSID": sorted(valid_ids)})

    # Total reported condition records (includes all medical conditions reported that year)
    rec_counts = sub.groupby("DUPERSID")["CONDIDX"].nunique().rename("total_cond_records")
    agg = agg.merge(rec_counts, on="DUPERSID", how="left")
    agg["total_cond_records"] = agg["total_cond_records"].fillna(0).astype(int)

    # Verified chronic physical CCSR indicators (excluding MBD* and acute codes)
    for ccsr_code, (col_name, _, _) in VERIFIED_CHRONIC_PHYSICAL_CCSR.items():
        ids_with_code = set(person_ccsr.loc[person_ccsr["CCSR1X"] == ccsr_code, "DUPERSID"])
        agg[col_name] = agg["DUPERSID"].isin(ids_with_code).astype(int)

    # Count of distinct verified chronic physical CCSR categories (non-priority + all verified)
    non_prio_cols = [VERIFIED_CHRONIC_PHYSICAL_CCSR[c][0] for c in NON_PRIORITY_CHRONIC_CCSR]
    all_ccsr_phys_cols = [v[0] for v in VERIFIED_CHRONIC_PHYSICAL_CCSR.values()]
    agg["ccsr_nonpriority_chronic_count"] = agg[non_prio_cols].sum(axis=1)
    agg["ccsr_verified_chronic_count"] = agg[all_ccsr_phys_cols].sum(axis=1)

    # Track MBD (Mental/Behavioral Disorder) diagnosis flags ONLY for descriptive validation (never ML features)
    mbd_rows = person_ccsr[person_ccsr["CCSR1X"].str.startswith(MENTAL_HEALTH_CCSR_PREFIX)]
    agg["diag_any_mbd_ccsr"] = agg["DUPERSID"].isin(set(mbd_rows["DUPERSID"])).astype(int)
    agg["diag_depression_ccsr"] = agg["DUPERSID"].isin(
        set(mbd_rows.loc[mbd_rows["CCSR1X"] == "MBD002", "DUPERSID"])
    ).astype(int)
    agg["diag_anxiety_ccsr"] = agg["DUPERSID"].isin(
        set(mbd_rows.loc[mbd_rows["CCSR1X"] == "MBD005", "DUPERSID"])
    ).astype(int)

    # Healthcare acuity flags from conditions file (IP/ER/OB/RX) excluding MBD* conditions
    phys_sub = sub[~sub["CCSR1X"].str.startswith(MENTAL_HEALTH_CCSR_PREFIX)].copy()
    for flag_col, out_col in [("IPCOND", "had_phys_inpatient_cond"), ("ERCOND", "had_phys_er_cond")]:
        if flag_col in phys_sub.columns:
            ids_flag = set(phys_sub.loc[pd.to_numeric(phys_sub[flag_col], errors="coerce") == 1, "DUPERSID"])
            agg[out_col] = agg["DUPERSID"].isin(ids_flag).astype(int)

    stats = {
        "year": year,
        "raw_rows_in_h257": int(n_raw_rows),
        "after_exact_dedup": int(n_dedup_exact),
        "unique_persons_with_any_cond": int(sub["DUPERSID"].nunique()),
        "unique_persons_without_cond_records": int(len(valid_ids) - sub["DUPERSID"].nunique()),
        "distinct_person_ccsr_pairs": int(len(person_ccsr)),
    }
    return agg, stats


def _extract_year_slice(h257: pd.DataFrame, cond_agg: pd.DataFrame, year: int) -> pd.DataFrame:
    """Extract and clean a single survey year (2023=Y1/R2 or 2024=Y2/R4) for adults >= 18."""
    y = 1 if year == 2023 else 2
    r_saq = 2 if year == 2023 else 4
    r_emp_alt = 1 if year == 2023 else 5

    df = pd.DataFrame({"DUPERSID": h257["DUPERSID"].values})
    df["survey_year"] = year
    df["panel"] = h257["PANEL"].values
    df["yearind"] = h257["YEARIND"].values
    df["all5rds"] = h257["ALL5RDS"].values
    df["died"] = h257["DIED"].values
    df["longwt"] = h257["LONGWT"].values
    df["lsaqwt"] = h257["LSAQWT"].values
    df["varstr"] = h257["VARSTR"].values
    df["varpsu"] = h257["VARPSU"].values

    # Demographics & SES
    df["age"] = clean_meps_numeric(h257[f"AGEY{y}X"])
    df["sex"] = clean_meps_numeric(h257["SEX"])
    df["racethx"] = clean_meps_numeric(h257["RACETHX"])
    df["marry"] = clean_meps_numeric(h257[f"MARRYY{y}X"])
    # HIDEG=8 is 'Under 16 Inapplicable'
    hideg_clean = clean_meps_numeric(h257["HIDEG"])
    df["hideg"] = hideg_clean.where(hideg_clean != 8, np.nan)
    df["educyr"] = clean_meps_numeric(h257["EDUCYR"])

    # Employment aligned to SAQ round (R2 or R4), falling back to R1/R5 if missing in R2/R4
    emp_main = clean_meps_numeric(h257[f"EMPST{r_saq}"])
    emp_alt = clean_meps_numeric(h257[f"EMPST{r_emp_alt}"])
    df["empst"] = emp_main.fillna(emp_alt)

    df["faminc"] = clean_meps_numeric(h257[f"FAMINCY{y}"], allow_genuine_negative=True)
    df["povcat"] = clean_meps_numeric(h257[f"POVCATY{y}"])
    df["povlev"] = clean_meps_numeric(h257[f"POVLEVY{y}"], allow_genuine_negative=True)
    df["inscov"] = clean_meps_numeric(h257[f"INSCOVY{y}"])
    df["region"] = clean_meps_numeric(h257[f"REGIONY{y}"])

    # General health & physical limitations (kept distinct from chronic dx for ablation transparency)
    df["rthlth"] = clean_meps_numeric(h257[f"RTHLTH{r_saq}"])
    df["anylim"] = clean_yes_no_flag(h257[f"ANYLMIY{y}"])
    df["vpcs"] = clean_meps_numeric(h257[f"VPCS{r_saq}"])

    # Priority Chronic Conditions (12 conditions)
    for cname, spec in PRIORITY_CONDITIONS.items():
        df[f"dx_{cname}"] = clean_yes_no_flag(h257[spec[f"y{y}"]])

    # Mental Health Outcomes (SAQ + Household)
    df["k6sum"] = clean_meps_numeric(h257[f"K6SUM{r_saq}"])
    df["phq2"] = clean_meps_numeric(h257[f"PHQ2{r_saq}"])
    df["vmcs"] = clean_meps_numeric(h257[f"VMCS{r_saq}"])
    df["mnhlth"] = clean_meps_numeric(h257[f"MNHLTH{r_saq}"])
    df["adintr"] = clean_meps_numeric(h257[f"ADINTR{r_saq}"])
    df["addprs"] = clean_meps_numeric(h257[f"ADDPRS{r_saq}"])

    # Merge deduplicated conditions summary for this year
    df = df.merge(cond_agg, on="DUPERSID", how="left")
    assert df["DUPERSID"].is_unique, f"Duplicate DUPERSID created during {year} merge!"

    # Restrict to adults >= 18 in that survey year
    df = df[df["age"] >= 18].copy()

    # Define validated binary clinical endpoints (NaN preserved if underlying score is NaN)
    df["target_k6_moderate_distress"] = np.where(
        df["k6sum"].notna(), (df["k6sum"] >= 5).astype(float), np.nan
    )
    df["target_k6_spd"] = np.where(
        df["k6sum"].notna(), (df["k6sum"] >= 13).astype(float), np.nan
    )
    df["target_phq2_depression"] = np.where(
        df["phq2"].notna(), (df["phq2"] >= 3).astype(float), np.nan
    )
    df["target_mnhlth_fair_poor"] = np.where(
        df["mnhlth"].notna(), (df["mnhlth"] >= 4).astype(float), np.nan
    )
    return df


def preprocess_and_merge(datasets: Dict[str, pd.DataFrame]) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    """
    Clean HC-257, aggregate/deduplicate HC-249 & HC-255, merge by DUPERSID & year,
    and produce:
      1) person_year_df: Adult (>=18) person-year analytical dataset (2023 & 2024 stacked)
      2) paired_df: Adult (>=18 in both years) longitudinal paired dataset (2023 vs 2024)
      3) audit_log: Dictionary documenting every preprocessing step and missingness decision
    """
    h257 = datasets["hc257"].copy()
    h249 = datasets["hc249"].copy()
    h255 = datasets["hc255"].copy()

    # Check duplicate participants in H257
    assert h257["DUPERSID"].is_unique, "H257 has duplicate DUPERSID rows!"
    valid_ids = set(h257["DUPERSID"].unique())

    agg_2023, stats_2023 = aggregate_conditions_for_year(h249, valid_ids, 2023)
    agg_2024, stats_2024 = aggregate_conditions_for_year(h255, valid_ids, 2024)

    df_2023 = _extract_year_slice(h257, agg_2023, 2023)
    df_2024 = _extract_year_slice(h257, agg_2024, 2024)

    person_year_df = pd.concat([df_2023, df_2024], ignore_index=True)

    # Build wide longitudinal paired dataset for adults >=18 in BOTH 2023 and 2024
    ids_both_adult = set(df_2023["DUPERSID"]) & set(df_2024["DUPERSID"])
    p23 = df_2023[df_2023["DUPERSID"].isin(ids_both_adult)].set_index("DUPERSID")
    p24 = df_2024[df_2024["DUPERSID"].isin(ids_both_adult)].set_index("DUPERSID")

    paired_df = p23.add_suffix("_2023").join(p24.add_suffix("_2024"), how="inner").reset_index()

    # Check missingness and class balance
    k6_valid = person_year_df.dropna(subset=["target_k6_moderate_distress"])
    phq_valid = person_year_df.dropna(subset=["target_phq2_depression"])
    mn_valid = person_year_df.dropna(subset=["target_mnhlth_fair_poor"])

    audit_log = {
        "hc257_total_persons": int(len(h257)),
        "adults_2023_n": int(len(df_2023)),
        "adults_2024_n": int(len(df_2024)),
        "person_year_adults_n": int(len(person_year_df)),
        "unique_adults_in_person_year": int(person_year_df["DUPERSID"].nunique()),
        "paired_adults_both_years_n": int(len(paired_df)),
        "conditions_merge_2023": stats_2023,
        "conditions_merge_2024": stats_2024,
        "target_availability_and_imbalance": {
            "k6_moderate_distress_ge5": {
                "valid_n": int(len(k6_valid)),
                "unique_persons": int(k6_valid["DUPERSID"].nunique()),
                "positive_n": int(k6_valid["target_k6_moderate_distress"].sum()),
                "positive_rate": round(float(k6_valid["target_k6_moderate_distress"].mean()), 4),
            },
            "k6_spd_ge13": {
                "valid_n": int(len(k6_valid)),
                "positive_n": int(k6_valid["target_k6_spd"].sum()),
                "positive_rate": round(float(k6_valid["target_k6_spd"].mean()), 4),
            },
            "phq2_depression_ge3": {
                "valid_n": int(len(phq_valid)),
                "unique_persons": int(phq_valid["DUPERSID"].nunique()),
                "positive_n": int(phq_valid["target_phq2_depression"].sum()),
                "positive_rate": round(float(phq_valid["target_phq2_depression"].mean()), 4),
            },
            "mnhlth_fair_poor_ge4": {
                "valid_n": int(len(mn_valid)),
                "unique_persons": int(mn_valid["DUPERSID"].nunique()),
                "positive_n": int(mn_valid["target_mnhlth_fair_poor"].sum()),
                "positive_rate": round(float(mn_valid["target_mnhlth_fair_poor"].mean()), 4),
            },
            "vmcs_continuous": {
                "valid_n": int(person_year_df["vmcs"].notna().sum()),
                "mean": round(float(person_year_df["vmcs"].mean()), 3),
                "std": round(float(person_year_df["vmcs"].std()), 3),
            },
        },
        "missingness_in_person_year_adults": {
            col: int(person_year_df[col].isna().sum())
            for col in [
                "age", "sex", "racethx", "marry", "hideg", "educyr", "empst",
                "faminc", "povcat", "inscov", "region", "rthlth", "anylim",
                "k6sum", "phq2", "vmcs", "mnhlth",
            ]
        },
        "decisions": [
            "Restricted cohort to adults aged >=18 because SAQ mental health scales (K6SUM, PHQ2, VMCS) and 10/12 priority chronic condition indicators apply only to ages 18+.",
            "Converted MEPS sentinel codes (-1, -7, -8, -9, -10, -15) to NaN while preserving genuine negative business/investment values in FAMINCY2/POVLEVY2.",
            "Treated HIDEG=8 (Under 16 Inapplicable) as NaN for adult records.",
            "Aggregated HC-249 (2023) and HC-255 (2024) by (DUPERSID, CCSR1X) before left-joining to prevent duplicate participant rows and count distinct conditions rather than raw visit counts.",
            "Excluded MBD* (Mental/Behavioral Disorders) CCSR codes and acute/injury/routine codes (INF*, INJ*, FAC*, PRG*, SYM*) from chronic physical disease predictors to eliminate target leakage.",
        ],
    }

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(RESULTS_DIR / "preprocessing_summary.json", "w", encoding="utf-8") as f:
        json.dump(audit_log, f, indent=2)

    return person_year_df, paired_df, audit_log
