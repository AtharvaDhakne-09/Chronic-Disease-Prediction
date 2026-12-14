# Final Project Report: Chronic Diseases and Mental Health Over Time (MEPS 2023–2024)

## 1. Executive Summary
Using the Medical Expenditure Panel Survey (**MEPS**) Panel 28 Longitudinal Data File (**HC-257**, `n = 8,872` participants) merged with the 2023 and 2024 Medical Conditions Files (**HC-249** and **HC-255**), this project examines how chronic physical conditions and socioeconomic demographics relate to validated adult mental health outcomes across a two-year period (2023–2024).

**Headline Findings (Observational Associations, Not Causal Proof):**
1. **Stronger Risk After Age Adjustment**: Because older adults have higher chronic disease prevalence but lower baseline Kessler-6 (`K6`) distress than younger adults, the unadjusted association between having *any* priority chronic condition and moderate-to-serious distress (`K6 >= 5`) appears modest (`OR = 1.134`, `p = 0.0119`). Once stratified by age or adjusted for demographics (`age`, `sex`, `race/ethnicity`, `education`, `employment`, `income`), chronic physical disease strongly increases distress risk (**GEE adjusted OR = `1.847`**, `p = 1.61e-13`; **Linear Mixed Model `+0.573` K6 points per priority chronic condition**, `p = 6.06e-55`).
2. **Multimorbidity Dose-Response**: Adults with **3+ priority chronic conditions** have double the positive depression screen rate (`PHQ-2 >= 3`: **`13.16%`** vs. **`6.52%`**) and more than double the fair/poor perceived mental health rate (`MNHLTH >= 4`: **`16.32%`** vs. **`6.66%`**) compared to adults with 0 conditions.
3. **Strongest Specific Disease Associations**: Controlling for demographics and survey year, the strongest physical chronic predictors of psychological distress (`K6 >= 5`) are **Angina** (`aOR = 3.21`, 95% CI `2.21–4.67`), **COPD & Bronchiectasis** (`aOR = 2.43`, `1.80–3.28`), **Sleep-Wake Disorders** (`aOR = 2.16`, `1.82–2.55`), **Stroke** (`aOR = 1.98`, `1.57–2.50`), **Emphysema** (`aOR = 1.95`, `1.37–2.78`), **Heart Attack / MI** (`aOR = 1.85`), **Chronic Bronchitis** (`aOR = 1.84`), and **Arthritis** (`aOR = 1.81`).
4. **Two-Year Longitudinal Change (2023 → 2024)**: Overall `K6` distress increased modestly (`3.16 → 3.38`, `Δ = +0.224`, `p = 6.61e-6`), with `K6 >= 5` prevalence rising from `24.16%` to `26.52%` (McNemar `p = 0.00026`). Chronically ill adults maintained persistently worse mental health across both years, with significant within-group increases in `K6` among **Musculoskeletal/Arthritis** (`+0.341`), **Cardiovascular** (`+0.283`), and **Metabolic/Endocrine** (`+0.233`) cohorts. However, the `year × chronic_status` interaction was non-significant (`p = 0.94` GEE Gaussian; `p = 0.58` GEE Binomial), indicating parallel persistence rather than rapid divergence over two years.
5. **Predictive Modeling**: **XGBoost** achieved the highest held-out participant-grouped test performance across all tasks (`ROC-AUC = 0.7016`, `PR-AUC = 0.4662` for `K6 >= 5`; `ROC-AUC = 0.7638`, `PR-AUC = 0.2807` for `PHQ-2 >= 3`; `R² = 0.1480` for `VMCS` and `0.1764` for `K6SUM`), outperforming Logistic Regression / Ridge and Random Forest by capturing non-linear interactions between age, functional limitation, chronic burden, and poverty.

---

## 2. Dataset Audit & Scope Decisions
- **Sources Inspected**:
  - `HC-257` (`h257.xlsx`): `8,872` unique `DUPERSID` participants (Panel 28, 2023 Year 1 and 2024 Year 2), `2,837` variables.
  - `HC-249` (`h249.xlsx`): `63,656` condition records (`13,490` unique `DUPERSID`; `6,568` overlap with `HC-257`).
  - `HC-255` (`H255.xlsx`): `67,705` condition records (`13,728` unique `DUPERSID`; `6,292` overlap with `HC-257`).
  - *Note*: `PUFID.csv` / `PUFID_matrix.xlsx` were not provided.
- **Age & Eligibility Justification**: Validated SAQ mental health instruments (`K6SUM`, `PHQ2`, `VMCS`) and 10 of the 12 priority chronic condition indicators apply strictly to **adults aged 18+**. Restricting the analytical cohort to adults `>= 18` produced **`14,225` person-year observations** (`7,211` unique adults; `7,014` adults observed in both 2023 and 2024), with **`10,142` valid K6**, **`10,122` valid PHQ-2**, and **`10,397` valid VR-12 VMCS** person-year records.
- **Leakage & Sentinel Handling**:
  - MEPS reserved codes (`-1, -7, -8, -9, -10, -15`) were converted to `NaN`, while preserving genuine negative business/investment values in `FAMINCY2` (`-38,565`, `-1,500`) that correspond to `POVCATY2 = 1` (Poor).
  - `HC-249` and `HC-255` were deduplicated by `(DUPERSID, CCSR1X)` prior to left-joining so repeat visits did not inflate disease counts or duplicate participant rows.
  - Mental/Behavioral CCSR codes (`MBD*`) were strictly excluded from all predictive features (used solely to verify concordance: `MBD`-diagnosed adults averaged `K6 = 5.97` vs. `2.63` without `MBD`). Acute infections (`INF*`), injuries (`INJ*`), routine exams (`FAC*`), and symptoms (`SYM*`) were excluded from chronic disease counts.

---

## 3. Target Selection & Class Imbalance
- **Primary Classification Target**: **Moderate-to-Serious Psychological Distress (`K6SUM >= 5`)**, using the clinically validated Prochaska et al. (2012) threshold (`26.58%` positive rate, `2,696 / 10,142`).
- **Secondary Classification Check**: **Positive Depression Screen (`PHQ2 >= 3`)**, Kroenke et al. (2003) cutoff (`8.95%` positive rate, `906 / 10,122` — high class imbalance).
- **Continuous Regression Targets**: **VR-12 Mental Component Summary (`VMCS`, mean `51.22`, SD `9.27`)** and **continuous `K6SUM` (`0–24`)**.

---

## 4. Machine Learning Results & Explainability
All splits and 5-fold cross-validation used `GroupShuffleSplit` and `GroupKFold` grouped by **`DUPERSID`** (`Train N = 8,098`, `Test N = 2,044` for `K6 >= 5`, zero participant overlap). Probability thresholds were calibrated solely on out-of-fold CV training predictions.

### Classification Summary (`K6SUM >= 5` & `PHQ2 >= 3`)
| Endpoint | Model | CV ROC-AUC | Test ROC-AUC | Test PR-AUC | Accuracy (0.5) | F1 (0.5) | F1 (OOF-Tuned) |
|---|---|---:|---:|---:|---:|---:|---:|
| `K6 >= 5` | Logistic Regression | 0.7163 | 0.6764 | 0.4472 | 0.6267 | 0.4394 | 0.4555 |
| `K6 >= 5` | Random Forest | 0.7286 | 0.6979 | 0.4585 | 0.6781 | 0.4650 | 0.4637 |
| `K6 >= 5` | **XGBoost** | **0.7321** | **0.7016** | **0.4662** | 0.6453 | **0.4689** | **0.4688** |
| `PHQ2 >= 3` | Logistic Regression | 0.7480 | 0.7564 | 0.2535 | 0.9161 | 0.0449 | 0.3151 |
| `PHQ2 >= 3` | Random Forest | 0.7477 | 0.7539 | 0.2539 | 0.9151 | 0.0000 | 0.3153 |
| `PHQ2 >= 3` | **XGBoost** | **0.7497** | **0.7638** | **0.2807** | 0.9156 | 0.0229 | **0.3195** |

*Why Accuracy Alone Fails*: On imbalanced `PHQ-2 >= 3` (`8.95%` positive), Random Forest at a `0.50` threshold achieves **`91.51%` accuracy** while identifying **0% of depressed cases (`F1 = 0.000`)**. Evaluating ROC-AUC, PR-AUC, and OOF-calibrated F1 shows **XGBoost** is the strongest model across both endpoints.

### Regression Summary (`VMCS` & `K6SUM`)
| Target | Model | CV R² | Test MAE | Test RMSE | Test R² |
|---|---|---:|---:|---:|---:|
| `VMCS` | Ridge Linear Regression | 0.1306 | 6.9290 | 8.9118 | 0.1147 |
| `VMCS` | Random Forest Regressor | 0.1520 | **6.7650** | 8.7619 | 0.1443 |
| `VMCS` | **XGBoost Regressor** | **0.1586** | 6.7674 | **8.7427** | **0.1480** |
| `K6SUM` | Ridge Linear Regression | 0.1524 | 2.8645 | 3.9418 | 0.1440 |
| `K6SUM` | Random Forest Regressor | 0.1761 | 2.8208 | 3.8815 | 0.1700 |
| `K6SUM` | **XGBoost Regressor** | **0.1852** | **2.8082** | **3.8664** | **0.1764** |

### Key Explainability & Demographic Insights (SHAP + Logistic Regression)
- **Top SHAP Drivers (`K6 >= 5`)**: `age` (mean `|SHAP| = 0.608`), functional limitation `anylim` (`0.365`), total physical chronic count `n_total_chronic_physical` (`0.157`), family poverty ratio `povlev` (`0.140`), marital status (`0.082`), survey year (`0.071`), `log_faminc` (`0.064`), female sex `is_female` (`0.062`), education years (`0.059`), and `ccsr_sleep_disorder` (`0.055`).
- **Demographic Vulnerability**:
  - **Income**: Among adults below `<100% FPL`, `K6 >= 5` rises from `29.21%` (no chronic condition) to **`44.35%`** (1+ chronic conditions), and `PHQ-2 >= 3` reaches **`21.65%`** (vs. `4.60%` in chronically ill high-income adults `>=400% FPL`).
  - **Gender & Employment**: Women and non-employed adults consistently experience higher distress; non-employed adults with 1+ chronic conditions report `12.97%` positive depression screens vs. `6.99%` among employed adults with 1+ chronic conditions.

---

## 5. Two-Year Longitudinal Findings (`HC-257` Panel 28: 2023 vs. 2024)
- **Paired Cohort**: `4,023` adults with paired `K6SUM`, `4,012` with `PHQ2`, `4,196` with `VMCS`, and `7,000` with `MNHLTH`. *(Explicitly a 2-year follow-up; not an 8–9 year panel.)*
- **Overall Trajectory**: Mean `K6SUM` rose from `3.157` (2023) to `3.382` (2024) (`paired t = 4.51`, `p = 6.61e-6`), and `MNHLTH` increased from `2.275` to `2.326` (`p = 2.61e-6`), while `PHQ2` (`p = 0.20`) and `VMCS` (`p = 0.20`) changed minimally.
- **Change-Score & Longitudinal Regression**:
  - **Change-Score OLS (`R² = 0.1623`)**: Controlling for baseline `K6SUM` (regression-to-the-mean) and demographics, higher baseline chronic disease count (`n_priority_chronic_2023`) predicted a statistically significant positive increase in 2024 distress (`β = +0.2238` K6 points per condition, `p = 2.88e-10`).
  - **GEE & Linear Mixed-Effects Models**: Chronic disease remained a powerful persistent predictor (`GEE Binomial OR = 1.847`, `p = 1.61e-13`; `LMM β = +0.573` per priority condition, `p = 6.06e-55`), while the non-significant `year × chronic` interaction confirms parallel elevation over 2023–2024.

---

## 6. Limitations & Causality Disclaimer
1. **Association, Not Causation**: Observational MEPS survey data cannot prove that chronic diseases *cause* mental illness; bidirectional mechanisms (e.g., depression worsening cardiovascular/metabolic self-care, or shared socioeconomic/biological risk factors) likely contribute.
2. **Short Two-Year Follow-Up**: Panel 28 spans only 2023–2024; very few adults newly acquired a lifetime priority chronic diagnosis between Year 1 and Year 2 (`n = 2` transitioning from `0` to `1+`), limiting power for incident-disease causal comparisons.
3. **Survey Self-Report & SAQ Non-Response**: SAQ mental health scales (`K6SUM`, `PHQ2`, `VMCS`) exclude children (`<18`) and SAQ non-respondents (`~30%` of adults); `ICD10CDX` is masked (`-15`) in ~11.5% of condition records (mitigated via `CCSR1X`).
4. **Unweighted ML Modeling**: Predictive models were trained unweighted for individual-level risk discrimination; future population-inference work can incorporate MEPS `LSAQWT`, `VARSTR`, and `VARPSU` Taylor-series variance estimation.

## 7. Conclusion
Chronic physical diseases—especially cardiopulmonary conditions (angina, COPD, stroke, MI, emphysema), sleep-wake disorders, arthritis, and multimorbidity (`3+` conditions)—exhibit strong, statistically robust associations with psychological distress and depressive symptoms in US adults, amplified substantially by poverty, functional limitations, and non-employment. Tree-based gradient boosting (**XGBoost**) provides the best predictive performance and interpretable non-linear risk stratification across all classification and regression benchmarks.
