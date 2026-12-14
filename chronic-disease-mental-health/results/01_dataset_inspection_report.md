# Step 1 & Step 2: MEPS Dataset Inspection Report

## 1. Provided vs. Missing Files
- **Present and Extracted**:
  - `h249.xlsx` (from `h249xlsx.zip`): **63,656 rows × 29 columns**, `13,490` unique `DUPERSID`s (2023 Medical Conditions File; Panels 27 & 28).
  - `H255.xlsx` (from `h255xlsx.zip`): **67,705 rows × 29 columns**, `13,728` unique `DUPERSID`s (2024 Medical Conditions File; Panels 28 & 29).
  - `h257.xlsx` (from `h257xlsx.zip`): **8,872 rows × 2,837 columns**, `8,872` unique `DUPERSID`s (2023–2024 Longitudinal Data File; Panel 28).
- **Missing / Not Provided**:
  - `PUFID.csv` / `PUFID_matrix.xlsx` were not present in the workspace.
  - Raw PDF/HTML codebooks were not packaged inside the ZIP archives; official AHRQ MEPS HC-257, HC-249, HC-255, and HCUP CCSR definitions were cross-referenced to verify variable codings.
  - No clinical biomarkers, laboratory test values, or medication dosage logs are included.

## 2. Participant Identifier (`DUPERSID`) & Cross-File Overlaps
- Common person key across all three files: **`DUPERSID`** (0 missing values in any file).
- `HC-249` (2023) & `HC-257`: **6,568** overlapping participants.
- `HC-255` (2024) & `HC-257`: **6,292** overlapping participants.
- All three files: **5,652** overlapping participants.
- *Why some `HC-257` participants do not appear in `HC-249`/`HC-255`*: In MEPS, Medical Conditions files only list participants who reported >=1 medical condition during that calendar year. Therefore, when left-joining aggregated condition counts onto `HC-257`, unmatched in-scope participants have **0 reported medical conditions** in that year.
- *Multi-record cardinality*: One participant can have multiple rows in `HC-249`/`HC-255` (up to dozens of condition episodes), requiring aggregation and deduplication by `(DUPERSID, CCSR1X)` before merging onto `HC-257` so no duplicate participant rows are created.

## 3. Mental Health Variables & Age Restrictions
| Variable | Construct | Scale / Cutoffs | 2023 (R2) Valid N | 2024 (R4) Valid N | Paired (Both Rounds) | Age Restriction |
|---|---|---|---|---|---|---|
| `K6SUM2` / `K6SUM4` | Kessler-6 Psychological Distress | 0–24 continuous; `>=5` Moderate+, `>=13` Serious (SPD) | 4,746 | 5,396 | 4,023 | **Adults 18+ (SAQ)** |
| `PHQ22` / `PHQ24` | PHQ-2 Depression Screener | 0–6; `>=3` Positive Depression Screen | 4,768 | 5,354 | 4,012 | **Adults 18+ (SAQ)** |
| `VMCS2` / `VMCS4` | VR-12 Mental Component Summary | Continuous (~0–78, higher = better MH) | 4,895 | 5,502 | 4,196 | **Adults 18+ (SAQ)** |
| `MNHLTH1`–`MNHLTH5` | Perceived Mental Health Status | 1 (Excellent) to 5 (Poor); `>=4` Fair/Poor | 8,717 | 8,690 | 8,617 (all) / 7,000 (18+) | All ages (proxy for <18) |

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
