"""Feature engineering for chronic diseases, multimorbidity, and demographic factors."""

from typing import Tuple, List
import numpy as np
import pandas as pd

from .config import (
    PRIORITY_CONDITIONS,
    CHRONIC_SYSTEM_GROUPS,
    NON_PRIORITY_CHRONIC_CCSR,
    VERIFIED_CHRONIC_PHYSICAL_CCSR,
    SEX_MAP,
    RACETHX_MAP,
    POVCAT_MAP,
    INSCOV_MAP,
    MNHLTH_MAP,
    PROCESSED_DIR,
)


def _add_chronic_features(df: pd.DataFrame, suffix: str = "") -> pd.DataFrame:
    """Compute priority chronic disease counts, multimorbidity tiers, and organ-system flags."""
    df = df.copy()
    dx_cols = [f"dx_{c}{suffix}" for c in PRIORITY_CONDITIONS.keys()]

    # Number of priority chronic conditions (NaN only if all priority flags are missing)
    n_prio = df[dx_cols].sum(axis=1, min_count=1)
    df[f"n_priority_chronic{suffix}"] = n_prio
    df[f"has_any_priority_chronic{suffix}"] = np.where(
        n_prio.notna(), (n_prio >= 1).astype(float), np.nan
    )
    df[f"has_multimorbidity_2plus{suffix}"] = np.where(
        n_prio.notna(), (n_prio >= 2).astype(float), np.nan
    )
    df[f"has_complex_multimorbidity_3plus{suffix}"] = np.where(
        n_prio.notna(), (n_prio >= 3).astype(float), np.nan
    )

    df[f"chronic_burden_group{suffix}"] = pd.cut(
        n_prio,
        bins=[-0.1, 0.5, 1.5, 2.5, 50],
        labels=["0 Conditions", "1 Condition", "2 Conditions", "3+ Conditions"],
    ).astype(object)

    # Combined total physical chronic burden = priority chronic count + non-priority chronic CCSR count
    non_prio_col = f"ccsr_nonpriority_chronic_count{suffix}"
    if non_prio_col in df.columns:
        df[f"n_total_chronic_physical{suffix}"] = n_prio.fillna(0) + df[non_prio_col].fillna(0)

    # Organ-system group flags
    for sys_col, members in CHRONIC_SYSTEM_GROUPS.items():
        member_cols = [f"dx_{m}{suffix}" for m in members]
        df[f"{sys_col}{suffix}"] = (df[member_cols].sum(axis=1, min_count=1) >= 1).astype(float)

    return df


def _map_education_level(hideg: pd.Series, educyr: pd.Series) -> pd.Series:
    """Create clean 4-level adult education attainment feature from HIDEG (with EDUCYR fallback)."""
    res = pd.Series(index=hideg.index, dtype="object")
    res[hideg == 1] = "Less than High School"
    res[hideg.isin([2, 3])] = "High School / GED"
    res[hideg.isin([4, 7])] = "Bachelor's / Other Degree"
    res[hideg.isin([5, 6])] = "Graduate Degree"

    # Fallback via EDUCYR if HIDEG is missing
    missing_mask = res.isna() & educyr.notna()
    res[missing_mask & (educyr < 12)] = "Less than High School"
    res[missing_mask & (educyr == 12)] = "High School / GED"
    res[missing_mask & (educyr > 12) & (educyr <= 16)] = "Bachelor's / Other Degree"
    res[missing_mask & (educyr > 16)] = "Graduate Degree"
    return res


def _map_employment_group(empst: pd.Series) -> pd.Series:
    """Map MEPS EMPST (1,2,3=Employed during period, 4=Not employed) into clean labels."""
    res = pd.Series(index=empst.index, dtype="object")
    res[empst.isin([1, 2, 3])] = "Employed"
    res[empst == 4] = "Not Employed"
    return res


def _map_marital_group(marry: pd.Series) -> pd.Series:
    """Map MEPS MARRY into 3 clean categories."""
    res = pd.Series(index=marry.index, dtype="object")
    res[marry == 1] = "Married"
    res[marry.isin([2, 3, 4])] = "Widowed/Divorced/Separated"
    res[marry == 5] = "Never Married"
    return res


def engineer_person_year_features(person_year_df: pd.DataFrame) -> pd.DataFrame:
    """Engineer demographic, socioeconomic, chronic condition, and target features for person-year data."""
    df = _add_chronic_features(person_year_df, suffix="")

    # Age groups
    df["age_group"] = pd.cut(
        df["age"],
        bins=[17.9, 29.5, 44.5, 59.5, 74.5, 120],
        labels=["18-29", "30-44", "45-59", "60-74", "75+"],
    ).astype(object)

    # Human-readable demographic categories
    df["sex_label"] = df["sex"].map(SEX_MAP)
    df["is_female"] = np.where(df["sex"].notna(), (df["sex"] == 2).astype(float), np.nan)
    df["racethx_label"] = df["racethx"].map(RACETHX_MAP)
    df["marital_group"] = _map_marital_group(df["marry"])
    df["education_level"] = _map_education_level(df["hideg"], df["educyr"])
    df["employment_status"] = _map_employment_group(df["empst"])
    df["is_employed"] = np.where(
        df["employment_status"].notna(),
        (df["employment_status"] == "Employed").astype(float),
        np.nan,
    )
    df["income_group"] = df["povcat"].map(POVCAT_MAP)
    df["is_low_income"] = np.where(df["povcat"].notna(), (df["povcat"] <= 3).astype(float), np.nan)
    df["log_faminc"] = np.log1p(np.clip(df["faminc"], a_min=0, a_max=None))
    df["insurance_group"] = df["inscov"].map(INSCOV_MAP)
    df["mnhlth_label"] = df["mnhlth"].map(MNHLTH_MAP)

    # Save processed analytical dataset
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(PROCESSED_DIR / "person_year_adults.csv", index=False)
    df.to_parquet(PROCESSED_DIR / "person_year_adults.parquet", index=False)
    return df


def engineer_longitudinal_features(paired_df: pd.DataFrame) -> pd.DataFrame:
    """Engineer baseline, follow-up, incident chronic disease, and change-score features for paired cohort."""
    df = _add_chronic_features(paired_df, suffix="_2023")
    df = _add_chronic_features(df, suffix="_2024")

    # Baseline demographics (2023)
    df["age_group_2023"] = pd.cut(
        df["age_2023"],
        bins=[17.9, 29.5, 44.5, 59.5, 74.5, 120],
        labels=["18-29", "30-44", "45-59", "60-74", "75+"],
    ).astype(object)
    df["sex_label"] = df["sex_2023"].map(SEX_MAP)
    df["income_group_2023"] = df["povcat_2023"].map(POVCAT_MAP)
    df["education_level_2023"] = _map_education_level(df["hideg_2023"], df["educyr_2023"])
    df["employment_status_2023"] = _map_employment_group(df["empst_2023"])
    df["employment_status_2024"] = _map_employment_group(df["empst_2024"])

    # Change scores (2024 minus 2023)
    df["delta_k6"] = df["k6sum_2024"] - df["k6sum_2023"]
    df["delta_phq2"] = df["phq2_2024"] - df["phq2_2023"]
    df["delta_vmcs"] = df["vmcs_2024"] - df["vmcs_2023"]
    df["delta_mnhlth"] = df["mnhlth_2024"] - df["mnhlth_2023"]
    df["delta_n_priority_chronic"] = df["n_priority_chronic_2024"] - df["n_priority_chronic_2023"]

    # Longitudinal chronic trajectory groups
    c23 = df["n_priority_chronic_2023"]
    c24 = df["n_priority_chronic_2024"]
    trajectory = pd.Series(index=df.index, dtype="object")
    trajectory[(c23 == 0) & (c24 == 0)] = "Persistently Chronic-Free (0 -> 0)"
    trajectory[(c23 == 0) & (c24 >= 1)] = "Incident Chronic Disease (0 -> 1+)"
    trajectory[(c23 >= 1) & (c24 == c23)] = "Stable Pre-existing Chronic (1+ -> Same)"
    trajectory[(c23 >= 1) & (c24 > c23)] = "Worsening Multimorbidity (1+ -> Higher)"
    trajectory[(c23 >= 1) & (c24 < c23)] = "Lower Reported Priority Count"
    df["chronic_trajectory"] = trajectory

    # Save processed longitudinal dataset
    df.to_csv(PROCESSED_DIR / "longitudinal_paired_adults.csv", index=False)
    df.to_parquet(PROCESSED_DIR / "longitudinal_paired_adults.parquet", index=False)
    return df


def get_feature_columns() -> Tuple[List[str], List[str]]:
    """
    Return clean, leakage-free predictor lists: (numeric_features, categorical_features).
    Strictly excludes MBD* mental health codes, mental health outcomes, and self-rated general/mental health
    so models evaluate true predictive power from chronic physical diseases + demographics/SES.
    """
    priority_dx_cols = [f"dx_{c}" for c in PRIORITY_CONDITIONS.keys()]
    non_prio_ccsr_cols = [VERIFIED_CHRONIC_PHYSICAL_CCSR[c][0] for c in NON_PRIORITY_CHRONIC_CCSR]
    system_cols = list(CHRONIC_SYSTEM_GROUPS.keys())

    numeric_features = [
        "age",
        "is_female",
        "educyr",
        "log_faminc",
        "povlev",
        "n_priority_chronic",
        "ccsr_nonpriority_chronic_count",
        "n_total_chronic_physical",
        "anylim",
        "had_phys_inpatient_cond",
        "had_phys_er_cond",
        "survey_year",
    ] + priority_dx_cols + non_prio_ccsr_cols + system_cols

    categorical_features = [
        "racethx_label",
        "marital_group",
        "education_level",
        "employment_status",
        "income_group",
        "insurance_group",
    ]
    return numeric_features, categorical_features
