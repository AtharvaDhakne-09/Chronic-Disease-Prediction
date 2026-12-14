"""Central configuration, constants, MEPS codebooks, and chronic disease definitions."""

from pathlib import Path

RANDOM_SEED = 42

# Project paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASETS_DIR = PROJECT_ROOT / "datasets"
RAW_DIR = DATASETS_DIR / "raw"
PROCESSED_DIR = DATASETS_DIR / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
RESULTS_DIR = PROJECT_ROOT / "results"
VISUALIZATIONS_DIR = PROJECT_ROOT / "visualizations"
NOTEBOOKS_DIR = PROJECT_ROOT / "notebooks"

# Raw Excel filenames and sheets
RAW_FILES = {
    "hc249": {"filename": "h249.xlsx", "sheet": "H249", "year": 2023, "description": "2023 Medical Conditions File"},
    "hc255": {"filename": "H255.xlsx", "sheet": "H255", "year": 2024, "description": "2024 Medical Conditions File"},
    "hc257": {"filename": "h257.xlsx", "sheet": "H257", "years": [2023, 2024], "description": "2023-2024 Longitudinal Panel 28 File"},
}

# MEPS reserved missing/sentinel codes (NOTE: FAMINCY2/POVLEVY2 can have genuine negative values < -15)
MEPS_MISSING_CODES = {-1, -7, -8, -9, -10, -15}
MEPS_MISSING_STR_CODES = {"-1", "-7", "-8", "-9", "-10", "-15"}

# 12 MEPS Priority Chronic Conditions measured for adults (18+) across Y1 (2023) & Y2 (2024)
# Note: CHBRON is measured in Round 1 (Y1) and Round 3 (transition/Y2 baseline); DIABDXY* & ASTHDXY* cover all ages.
PRIORITY_CONDITIONS = {
    "hypertension": {"y1": "HIBPDXY1", "y2": "HIBPDXY2", "label": "Hypertension (High BP)", "system": "Cardiovascular"},
    "high_cholesterol": {"y1": "CHOLDXY1", "y2": "CHOLDXY2", "label": "High Cholesterol", "system": "Metabolic/Endocrine"},
    "arthritis": {"y1": "ARTHDXY1", "y2": "ARTHDXY2", "label": "Arthritis", "system": "Musculoskeletal"},
    "diabetes": {"y1": "DIABDXY1_M18", "y2": "DIABDXY2_M18", "label": "Diabetes", "system": "Metabolic/Endocrine"},
    "asthma": {"y1": "ASTHDXY1", "y2": "ASTHDXY2", "label": "Asthma", "system": "Respiratory"},
    "cancer": {"y1": "CANCERY1", "y2": "CANCERY2", "label": "Cancer", "system": "Oncologic"},
    "coronary_heart_disease": {"y1": "CHDDXY1", "y2": "CHDDXY2", "label": "Coronary Heart Disease", "system": "Cardiovascular"},
    "stroke": {"y1": "STRKDXY1", "y2": "STRKDXY2", "label": "Stroke", "system": "Cardiovascular"},
    "heart_attack": {"y1": "MIDXY1", "y2": "MIDXY2", "label": "Heart Attack (MI)", "system": "Cardiovascular"},
    "emphysema": {"y1": "EMPHDXY1", "y2": "EMPHDXY2", "label": "Emphysema", "system": "Respiratory"},
    "chronic_bronchitis": {"y1": "CHBRON1", "y2": "CHBRON3", "label": "Chronic Bronchitis", "system": "Respiratory"},
    "angina": {"y1": "ANGIDXY1", "y2": "ANGIDXY2", "label": "Angina", "system": "Cardiovascular"},
}

CHRONIC_SYSTEM_GROUPS = {
    "sys_cardiovascular": ["hypertension", "coronary_heart_disease", "stroke", "heart_attack", "angina"],
    "sys_metabolic": ["diabetes", "high_cholesterol"],
    "sys_respiratory": ["asthma", "emphysema", "chronic_bronchitis"],
    "sys_musculoskeletal": ["arthritis"],
    "sys_cancer": ["cancer"],
}

# Verified chronic physical CCSR categories from HC-249 (2023) & HC-255 (2024)
# STRICTLY EXCLUDES MBD* (Mental/Behavioral Disorders) to prevent target leakage,
# and excludes acute infections (INF*), injuries (INJ*), pregnancy (PRG*), routine exams (FAC*), symptoms (SYM*).
VERIFIED_CHRONIC_PHYSICAL_CCSR = {
    "END001": ("ccsr_thyroid", "Thyroid Disorders", "Metabolic/Endocrine"),
    "DIG004": ("ccsr_gerd_esophageal", "Esophageal / GERD Disorders", "Digestive"),
    "MUS006": ("ccsr_osteoarthritis", "Osteoarthritis", "Musculoskeletal"),
    "MUS010": ("ccsr_msk_pain", "Chronic Musculoskeletal Pain", "Musculoskeletal"),
    "MUS011": ("ccsr_spondylopathy", "Spondylopathies / Spine Disorders", "Musculoskeletal"),
    "NVS010": ("ccsr_migraine_headache", "Headache / Migraine", "Neurological"),
    "NVS016": ("ccsr_sleep_disorder", "Sleep-Wake Disorders (e.g., Sleep Apnea)", "Neurological"),
    "RSP008": ("ccsr_copd", "COPD & Bronchiectasis", "Respiratory"),
    "CIR007": ("ccsr_hypertension", "Essential Hypertension (Treated)", "Cardiovascular"),
    "CIR011": ("ccsr_coronary_athero", "Coronary Atherosclerosis (Treated)", "Cardiovascular"),
    "END002": ("ccsr_diabetes_uncomp", "Diabetes w/o Complication (Treated)", "Metabolic/Endocrine"),
    "END005": ("ccsr_diabetes_comp", "Diabetes w/ Complication (Treated)", "Metabolic/Endocrine"),
    "END010": ("ccsr_hyperlipidemia", "Lipid Metabolism Disorders (Treated)", "Metabolic/Endocrine"),
    "RSP009": ("ccsr_asthma", "Asthma (Treated)", "Respiratory"),
    "GEN003": ("ccsr_ckd", "Chronic Kidney Disease", "Renal/Genitourinary"),
}

# Non-priority chronic physical CCSR codes (conditions NOT directly asked in the 12 H257 priority flags)
NON_PRIORITY_CHRONIC_CCSR = [
    "END001", "DIG004", "MUS006", "MUS010", "MUS011", "NVS010", "NVS016", "RSP008", "GEN003"
]

# Mental/Behavioral CCSR codes (tracked ONLY for descriptive validation, NEVER used as features)
MENTAL_HEALTH_CCSR_PREFIX = "MBD"

# Categorical codebook mappings (MEPS HC-257)
SEX_MAP = {1: "Male", 2: "Female"}
RACETHX_MAP = {
    1: "Hispanic",
    2: "Non-Hispanic White",
    3: "Non-Hispanic Black",
    4: "Non-Hispanic Asian",
    5: "Non-Hispanic Other/Multiple",
}
POVCAT_MAP = {
    1: "Poor (<100% FPL)",
    2: "Near Poor (100-124% FPL)",
    3: "Low Income (125-199% FPL)",
    4: "Middle Income (200-399% FPL)",
    5: "High Income (>=400% FPL)",
}
INSCOV_MAP = {
    1: "Any Private",
    2: "Public Only",
    3: "Uninsured",
}
MNHLTH_MAP = {
    1: "Excellent",
    2: "Very Good",
    3: "Good",
    4: "Fair",
    5: "Poor",
}
