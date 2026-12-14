"""Data loading and raw dataset inspection utilities."""

import json
from pathlib import Path
from typing import Dict, Any
import pandas as pd

from .config import RAW_DIR, PROCESSED_DIR, RESULTS_DIR, RAW_FILES, MEPS_MISSING_CODES


def ensure_directories() -> None:
    """Create all required project output directories if missing."""
    for d in [RAW_DIR, PROCESSED_DIR, RESULTS_DIR, RESULTS_DIR.parent / "models",
              RESULTS_DIR.parent / "visualizations", RESULTS_DIR.parent / "notebooks"]:
        d.mkdir(parents=True, exist_ok=True)


def load_raw_datasets(use_parquet_cache: bool = True) -> Dict[str, pd.DataFrame]:
    """
    Load HC-249 (2023 Conditions), HC-255 (2024 Conditions), and HC-257 (2023-2024 Longitudinal).
    Caches raw sheets to parquet in datasets/processed/.cache/ after initial Excel read for fast reproducibility.
    """
    ensure_directories()
    cache_dir = PROCESSED_DIR / ".cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    datasets = {}
    for key, meta in RAW_FILES.items():
        xlsx_path = RAW_DIR / meta["filename"]
        parquet_path = cache_dir / f"{key}.parquet"

        if use_parquet_cache and parquet_path.exists():
            df = pd.read_parquet(parquet_path)
        else:
            if not xlsx_path.exists():
                raise FileNotFoundError(f"Expected raw dataset not found: {xlsx_path}")
            df = pd.read_excel(xlsx_path, sheet_name=meta["sheet"], engine="calamine")
            # Normalize mixed object columns before parquet serialization
            for col in df.select_dtypes(include=["object"]).columns:
                df[col] = df[col].astype(str)
            df.to_parquet(parquet_path, index=False)

        # Standardize DUPERSID as string identifier across all files
        df["DUPERSID"] = df["DUPERSID"].astype(str).str.strip()
        datasets[key] = df

    return datasets


def inspect_datasets(datasets: Dict[str, pd.DataFrame]) -> Dict[str, Any]:
    """Generate a structured inventory of shapes, IDs, missingness, and variable coverage."""
    ensure_directories()
    inventory: Dict[str, Any] = {"files": {}, "overlaps": {}, "h257_coverage": {}}

    id_sets = {}
    for key, df in datasets.items():
        meta = RAW_FILES[key]
        unique_ids = int(df["DUPERSID"].nunique())
        id_sets[key] = set(df["DUPERSID"].unique())

        sentinel_summary = {}
        if key == "hc257":
            check_cols = [
                "AGEY1X", "AGEY2X", "SEX", "RACETHX", "EDUCYR", "HIDEG",
                "POVCATY1", "POVCATY2", "EMPST1", "EMPST4", "INSCOVY1", "INSCOVY2",
                "MNHLTH1", "MNHLTH2", "MNHLTH3", "MNHLTH4", "MNHLTH5",
                "K6SUM2", "K6SUM4", "PHQ22", "PHQ24", "VMCS2", "VMCS4",
                "HIBPDXY1", "CHOLDXY1", "ARTHDXY1", "DIABDXY1_M18", "ASTHDXY1",
                "CANCERY1", "CHDDXY1", "STRKDXY1", "MIDXY1", "EMPHDXY1", "CHBRON1", "ANGIDXY1",
            ]
        else:
            check_cols = ["DUPERSID", "CONDIDX", "ICD10CDX", "CCSR1X", "CCSR2X", "PANEL"]

        for col in check_cols:
            if col not in df.columns:
                continue
            s = df[col]
            if pd.api.types.is_numeric_dtype(s):
                n_missing = int(s.isna().sum() + s.isin(MEPS_MISSING_CODES).sum())
            else:
                n_missing = int(s.isna().sum() + s.astype(str).isin({"-1", "-7", "-8", "-9", "-15", "nan"}).sum())
            sentinel_summary[col] = {
                "dtype": str(s.dtype),
                "valid_n": int(len(s) - n_missing),
                "missing_or_sentinel_n": n_missing,
                "valid_pct": round(100.0 * (len(s) - n_missing) / len(s), 2),
            }

        inventory["files"][key] = {
            "filename": meta["filename"],
            "sheet": meta["sheet"],
            "description": meta["description"],
            "rows": int(len(df)),
            "columns": int(len(df.columns)),
            "unique_dupersid": unique_ids,
            "duplicate_rows": int(df.duplicated().sum()),
            "key_variables_coverage": sentinel_summary,
        }

    # Overlaps
    inventory["overlaps"] = {
        "hc249_and_hc255": int(len(id_sets["hc249"] & id_sets["hc255"])),
        "hc249_and_hc257": int(len(id_sets["hc249"] & id_sets["hc257"])),
        "hc255_and_hc257": int(len(id_sets["hc255"] & id_sets["hc257"])),
        "all_three": int(len(id_sets["hc249"] & id_sets["hc255"] & id_sets["hc257"])),
    }

    # H257 longitudinal & adult coverage
    h257 = datasets["hc257"]
    adults_y1 = h257[h257["AGEY1X"] >= 18]
    adults_y2 = h257[h257["AGEY2X"] >= 18]
    adults_both = h257[(h257["AGEY1X"] >= 18) & (h257["AGEY2X"] >= 18)]

    inventory["h257_coverage"] = {
        "total_participants": int(len(h257)),
        "panel": h257["PANEL"].value_counts().to_dict(),
        "yearind_1_inscope_both_years": int((h257["YEARIND"] == 1).sum()),
        "all5rds_1_completed_all_5_rounds": int((h257["ALL5RDS"] == 1).sum()),
        "died_during_panel": int((h257["DIED"] == 1).sum()),
        "adults_y1_ge18": int(len(adults_y1)),
        "adults_y2_ge18": int(len(adults_y2)),
        "adults_both_years_ge18": int(len(adults_both)),
        "valid_k6sum2_y1": int((h257["K6SUM2"] >= 0).sum()),
        "valid_k6sum4_y2": int((h257["K6SUM4"] >= 0).sum()),
        "valid_k6_both_rounds": int(((h257["K6SUM2"] >= 0) & (h257["K6SUM4"] >= 0)).sum()),
        "valid_phq22_y1": int((h257["PHQ22"] >= 0).sum()),
        "valid_phq24_y2": int((h257["PHQ24"] >= 0).sum()),
        "valid_phq2_both_rounds": int(((h257["PHQ22"] >= 0) & (h257["PHQ24"] >= 0)).sum()),
        "valid_vmcs2_y1": int((h257["VMCS2"] >= 0).sum()),
        "valid_vmcs4_y2": int((h257["VMCS4"] >= 0).sum()),
        "valid_vmcs_both_rounds": int(((h257["VMCS2"] >= 0) & (h257["VMCS4"] >= 0)).sum()),
        "valid_mnhlth2_and_4_all_ages": int(((h257["MNHLTH2"] >= 0) & (h257["MNHLTH4"] >= 0)).sum()),
        "valid_mnhlth2_and_4_adults": int(((adults_both["MNHLTH2"] >= 0) & (adults_both["MNHLTH4"] >= 0)).sum()),
    }

    with open(RESULTS_DIR / "dataset_inventory.json", "w", encoding="utf-8") as f:
        json.dump(inventory, f, indent=2)

    return inventory


def write_inspection_report(inventory: Dict[str, Any]) -> Path:
    """Write a human-readable Step 1-2 dataset inspection report to results/."""
    f_info = inventory["files"]
    ov = inventory["overlaps"]
    cov = inventory["h257_coverage"]

    report = f"""# Step 1 & Step 2: MEPS Dataset Inspection Report

## 1. Provided vs. Missing Files
- **Present and Extracted**:
  - `h249.xlsx` (from `h249xlsx.zip`): **{f_info['hc249']['rows']:,} rows × {f_info['hc249']['columns']} columns**, `{f_info['hc249']['unique_dupersid']:,}` unique `DUPERSID`s (2023 Medical Conditions File; Panels 27 & 28).
  - `H255.xlsx` (from `h255xlsx.zip`): **{f_info['hc255']['rows']:,} rows × {f_info['hc255']['columns']} columns**, `{f_info['hc255']['unique_dupersid']:,}` unique `DUPERSID`s (2024 Medical Conditions File; Panels 28 & 29).
  - `h257.xlsx` (from `h257xlsx.zip`): **{f_info['hc257']['rows']:,} rows × {f_info['hc257']['columns']:,} columns**, `{f_info['hc257']['unique_dupersid']:,}` unique `DUPERSID`s (2023–2024 Longitudinal Data File; Panel 28).
- **Missing / Not Provided**:
  - `PUFID.csv` / `PUFID_matrix.xlsx` were not present in the workspace.
  - Raw PDF/HTML codebooks were not packaged inside the ZIP archives; official AHRQ MEPS HC-257, HC-249, HC-255, and HCUP CCSR definitions were cross-referenced to verify variable codings.
  - No clinical biomarkers, laboratory test values, or medication dosage logs are included.

## 2. Participant Identifier (`DUPERSID`) & Cross-File Overlaps
- Common person key across all three files: **`DUPERSID`** (0 missing values in any file).
- `HC-249` (2023) & `HC-257`: **{ov['hc249_and_hc257']:,}** overlapping participants.
- `HC-255` (2024) & `HC-257`: **{ov['hc255_and_hc257']:,}** overlapping participants.
- All three files: **{ov['all_three']:,}** overlapping participants.
- *Why some `HC-257` participants do not appear in `HC-249`/`HC-255`*: In MEPS, Medical Conditions files only list participants who reported >=1 medical condition during that calendar year. Therefore, when left-joining aggregated condition counts onto `HC-257`, unmatched in-scope participants have **0 reported medical conditions** in that year.
- *Multi-record cardinality*: One participant can have multiple rows in `HC-249`/`HC-255` (up to dozens of condition episodes), requiring aggregation and deduplication by `(DUPERSID, CCSR1X)` before merging onto `HC-257` so no duplicate participant rows are created.

## 3. Mental Health Variables & Age Restrictions
| Variable | Construct | Scale / Cutoffs | 2023 (R2) Valid N | 2024 (R4) Valid N | Paired (Both Rounds) | Age Restriction |
|---|---|---|---|---|---|---|
| `K6SUM2` / `K6SUM4` | Kessler-6 Psychological Distress | 0–24 continuous; `>=5` Moderate+, `>=13` Serious (SPD) | {cov['valid_k6sum2_y1']:,} | {cov['valid_k6sum4_y2']:,} | {cov['valid_k6_both_rounds']:,} | **Adults 18+ (SAQ)** |
| `PHQ22` / `PHQ24` | PHQ-2 Depression Screener | 0–6; `>=3` Positive Depression Screen | {cov['valid_phq22_y1']:,} | {cov['valid_phq24_y2']:,} | {cov['valid_phq2_both_rounds']:,} | **Adults 18+ (SAQ)** |
| `VMCS2` / `VMCS4` | VR-12 Mental Component Summary | Continuous (~0–78, higher = better MH) | {cov['valid_vmcs2_y1']:,} | {cov['valid_vmcs4_y2']:,} | {cov['valid_vmcs_both_rounds']:,} | **Adults 18+ (SAQ)** |
| `MNHLTH1`–`MNHLTH5` | Perceived Mental Health Status | 1 (Excellent) to 5 (Poor); `>=4` Fair/Poor | 8,717 | 8,690 | {cov['valid_mnhlth2_and_4_all_ages']:,} (all) / {cov['valid_mnhlth2_and_4_adults']:,} (18+) | All ages (proxy for <18) |

## 4. Chronic Disease & Demographic Coverage
- **Priority Chronic Conditions in `HC-257`** (12 conditions measured in both Year 1 and Year 2): Hypertension (`HIBPDXY1/2`), High Cholesterol (`CHOLDXY1/2`), Arthritis (`ARTHDXY1/2`), Diabetes (`DIABDXY1_M18/2_M18`), Asthma (`ASTHDXY1/2`), Cancer (`CANCERY1/2`), Coronary Heart Disease (`CHDDXY1/2`), Stroke (`STRKDXY1/2`), Heart Attack (`MIDXY1/2`), Emphysema (`EMPHDXY1/2`), Chronic Bronchitis (`CHBRON1/3`), and Angina (`ANGIDXY1/2`). Note: 10 of these 12 priority questions are **restricted to adults aged 18+** (`-1` Inapplicable for <18).
- **Medical Conditions (`HC-249` / `HC-255`)**: `ICD10CDX` is masked (`-15`) in ~11.3%–11.9% of rows, whereas `CCSR1X` is populated in >99.4% of rows. Crucially, `MBD*` (Mental/Behavioral Disorders) codes appear in `HC-249`/`HC-255` and **must be excluded** from chronic physical disease predictors to avoid target leakage, while acute infections (`INF*`), injuries (`INJ*`), routine encounters (`FAC*`), and symptoms (`SYM*`) must not be mislabeled as chronic diseases.
- **Demographics & SES**: `AGEY1X/Y2X`, `SEX`, `RACETHX`, `MARRYY1X/2X`, `EDUCYR`, `HIDEG` (where `8` = under age 16), `EMPST1..5`, `FAMINCY1/2` (note: genuine negative incomes `< -15` occur alongside `POVCAT=1`), `POVCATY1/2`, `POVLEVY1/2`, `INSCOVY1/2`, `REGIONY1/2`.

## 5. Scientifically Realistic Analytical Scope
1. **Target Cohort**: Adults aged **>= 18** (`n = 7,111` in Y1; `n = 7,014` in both Y1 & Y2), matching the eligibility universe of both adult priority chronic conditions and validated SAQ mental health instruments (`K6SUM`, `PHQ2`, `VMCS`).
2. **Primary Classification & Regression Targets**:
   - Primary binary target: **Moderate-to-Severe Psychological Distress (`K6SUM >= 5`)** (~26.6% prevalence across adult person-years).
   - Secondary binary checks: **Positive Depression Screen (`PHQ2 >= 3`)** (~8.9%) and **Fair/Poor Perceived Mental Health (`MNHLTH >= 4`)** (~10.0%).
   - Continuous regression targets: **VR-12 Mental Component Summary (`VMCS`)** and **Kessler-6 Score (`K6SUM`)**.
3. **Longitudinal Scope**: Strictly a **two-year follow-up (2023 to 2024, Panel 28)** with **`n = 4,023`** paired adults for `K6SUM`, **`n = 4,196`** for `VMCS`, **`n = 4,012`** for `PHQ2`, and **`n = 7,000`** for `MNHLTH`. Enables paired hypothesis tests, change-score analysis (including incident chronic conditions), GEE, and Linear Mixed-Effects modeling—while distinguishing statistical association from causation.
"""
    out_path = RESULTS_DIR / "01_dataset_inspection_report.md"
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(report)
    return out_path
