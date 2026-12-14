# Visualizations Index & Captions

## `01_chronic_disease_distribution.png`
Hypertension, high cholesterol, and arthritis are the most prevalent priority chronic conditions; roughly two-thirds of adult person-years report at least one chronic condition.

## `02_mental_health_distribution.png`
K6SUM is right-skewed with 26.6% scoring >=5 (moderate-to-serious distress) and 4.7% >=13 (SPD); VMCS is left-skewed around a mean of 51.2 (SD=9.3).

## `03_chronic_vs_mental_health.png`
Adults with 3+ chronic conditions show nearly double the PHQ-2 depression screen rate of chronic-free adults; after demographic adjustment, angina, COPD, sleep-wake disorders, stroke, and emphysema have the highest odds of distress.

## `04_mental_health_by_age_groups.png`
Within every adult age bracket, individuals with chronic conditions experience higher psychological distress and lower VMCS than chronic-free peers, even though overall distress declines with older age.

## `05_gender_and_ses_comparison.png`
Women and non-employed adults consistently exhibit higher psychological distress rates across both chronic-free and chronically ill subgroups.

## `06_correlation_heatmap.png`
K6SUM, PHQ2, and MNHLTH correlate positively with each other and negatively with VMCS; functional limitation (anylim) and chronic counts correlate positively with distress.

## `07_model_performance_comparison.png`
Comparison of Logistic Regression, Random Forest, and XGBoost on the held-out participant-grouped test set across ROC-AUC, Precision-Recall AUC, and F1-score.

## `08_feature_importance_and_shap.png`
Age, functional limitation (anylim), gender, chronic physical disease burden, sleep/pain conditions, and employment/income consistently rank as top drivers of psychological distress.

## `09_longitudinal_before_after.png`
Between 2023 and 2024, K6 psychological distress increased modestly across cohorts while adults with 3+ chronic conditions maintained persistently elevated distress and lower VMCS scores in both periods.

## `10_longitudinal_by_chronic_category.png`
Comparison of mean paired 2023-to-2024 changes in K6 distress and VR-12 VMCS across major chronic disease systems.

## `11_confusion_matrices.png`
Confusion matrices on the participant-grouped test set showing recall/precision trade-offs across all three classifiers.

