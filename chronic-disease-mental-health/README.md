# Relationship Between Chronic Diseases and Mental Health Over Time (MEPS 2023–2024)

A reproducible end-to-end Data Science and Machine Learning project investigating the statistical and predictive relationship between chronic physical diseases, demographic/socioeconomic factors, and mental health outcomes using Medical Expenditure Panel Survey (**MEPS**) Panel 28 data (**HC-257**, **HC-249**, and **HC-255**).

## Project Structure

```text
chronic-disease-mental-health/
├── datasets/
│   ├── raw/                  # Extracted HC-249 (h249.xlsx), HC-255 (H255.xlsx), HC-257 (h257.xlsx)
│   └── processed/            # Cleaned person_year_adults & longitudinal_paired_adults (.csv / .parquet)
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   ├── 02_data_preprocessing.ipynb
│   ├── 03_feature_engineering.ipynb
│   ├── 04_model_training.ipynb
│   └── 05_longitudinal_analysis.ipynb
├── src/
│   ├── config.py             # Paths, random seed (42), MEPS sentinel codes, CCSR mappings
│   ├── data_loader.py        # Raw Excel ingestion, parquet caching, Step 1-2 dataset inspection
│   ├── preprocessing.py      # Sentinel cleaning, condition deduplication, DUPERSID merging
│   ├── feature_engineering.py# Multimorbidity tiers, chronic organ systems, SES & demographic features
│   ├── eda.py                # Hypothesis tests, clustered adjusted Odds Ratios, correlations
│   ├── train.py              # Participant-grouped splits, GroupKFold CV, LR / RF / XGBoost & Regressors
│   ├── evaluate.py           # Test metrics, OOF threshold calibration, permutation importance & SHAP
│   ├── longitudinal_analysis.py # Paired tests, McNemar, change-score OLS, GEE & Linear Mixed-Effects
│   └── visualizations.py     # Generates 11 publication-grade charts in visualizations/
├── models/                   # Saved .joblib pipelines for classification and regression
├── results/                  # Inspection report, model comparison, statistical tables, JSON summaries
├── visualizations/           # 11 PNG figures + README_visualizations.md
├── run_pipeline.py           # Full end-to-end pipeline runner
├── requirements.txt          # Python dependencies
└── FINAL_REPORT.md           # Full scientific report of methodology, findings, and limitations
```

## Setup & Execution

1. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```
2. **Ensure raw MEPS files are in `datasets/raw/`**:
   - `h249.xlsx` (2023 Medical Conditions)
   - `H255.xlsx` (2024 Medical Conditions)
   - `h257.xlsx` (2023–2024 Longitudinal Panel 28)
3. **Run the complete reproducible pipeline** (random seed = `42`):
   ```bash
   python run_pipeline.py
   ```
4. **Explore interactively** via Jupyter notebooks in `notebooks/` (`01_data_exploration.ipynb` through `05_longitudinal_analysis.ipynb`).

## Key Deliverables Produced
- **Dataset Inspection Report**: `results/01_dataset_inspection_report.md`
- **Cleaned Analytical Datasets**: `datasets/processed/person_year_adults.csv` and `datasets/processed/longitudinal_paired_adults.csv`
- **Model Comparison Report**: `results/model_comparison_report.md`
- **Trained Models**: `models/*.joblib`
- **Visualizations**: `visualizations/01_*.png` through `visualizations/11_*.png`
- **Final Scientific Report**: `FINAL_REPORT.md`
