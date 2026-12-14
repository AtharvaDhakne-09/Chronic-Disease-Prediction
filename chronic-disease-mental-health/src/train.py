"""Model training pipeline with participant-grouped splitting and hyperparameter tuning."""

import json
from typing import Dict, Any, Tuple
import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.model_selection import GroupShuffleSplit, GroupKFold, GridSearchCV
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from xgboost import XGBClassifier, XGBRegressor

from .config import RANDOM_SEED, MODELS_DIR, RESULTS_DIR
from .feature_engineering import get_feature_columns


def build_preprocessor(num_cols, cat_cols) -> ColumnTransformer:
    """Create leak-free ColumnTransformer for numeric and categorical predictors."""
    num_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    cat_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    return ColumnTransformer(
        transformers=[
            ("num", num_pipe, num_cols),
            ("cat", cat_pipe, cat_cols),
        ],
        remainder="drop",
    )


def _split_by_participant(df: pd.DataFrame, target_col: str, test_size: float = 0.20) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Split dataset into train and test sets grouped by DUPERSID to prevent participant leakage."""
    sub = df.dropna(subset=[target_col]).reset_index(drop=True)
    gss = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=RANDOM_SEED)
    train_idx, test_idx = next(gss.split(sub, sub[target_col], groups=sub["DUPERSID"]))
    train_df = sub.iloc[train_idx].reset_index(drop=True)
    test_df = sub.iloc[test_idx].reset_index(drop=True)

    overlap = set(train_df["DUPERSID"]) & set(test_df["DUPERSID"])
    assert len(overlap) == 0, f"Participant leakage detected: {len(overlap)} IDs in both train and test!"
    return train_df, test_df


def train_classification_suite(
    person_year_df: pd.DataFrame,
    target_col: str = "target_k6_moderate_distress",
    prefix: str = "clf_k6",
) -> Dict[str, Any]:
    """Train and tune Logistic Regression, Random Forest, and XGBoost classifiers."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    num_cols, cat_cols = get_feature_columns()
    feature_cols = num_cols + cat_cols

    train_df, test_df = _split_by_participant(person_year_df, target_col)
    X_train, y_train, groups_train = train_df[feature_cols], train_df[target_col].astype(int), train_df["DUPERSID"]
    X_test, y_test = test_df[feature_cols], test_df[target_col].astype(int)

    pos_rate = float(y_train.mean())
    neg_pos_ratio = float((1.0 - pos_rate) / max(pos_rate, 1e-6))
    cv = GroupKFold(n_splits=5)

    models_config = {
        "logistic_regression": {
            "estimator": LogisticRegression(max_iter=2000, random_state=RANDOM_SEED),
            "param_grid": {
                "model__C": [0.01, 0.1, 1.0, 5.0],
                "model__class_weight": [None, "balanced"],
            },
        },
        "random_forest": {
            "estimator": RandomForestClassifier(random_state=RANDOM_SEED, n_jobs=-1),
            "param_grid": {
                "model__n_estimators": [250, 400],
                "model__max_depth": [6, 10, 14],
                "model__min_samples_leaf": [10, 25],
                "model__class_weight": ["balanced_subsample", None],
            },
        },
        "xgboost": {
            "estimator": XGBClassifier(
                random_state=RANDOM_SEED,
                eval_metric="logloss",
                n_jobs=-1,
                tree_method="hist",
            ),
            "param_grid": {
                "model__n_estimators": [150, 300],
                "model__max_depth": [3, 5],
                "model__learning_rate": [0.03, 0.07],
                "model__subsample": [0.8],
                "model__colsample_bytree": [0.8],
                "model__scale_pos_weight": [1.0, round(neg_pos_ratio, 2)],
            },
        },
    }

    trained = {}
    configs_record = {
        "target": target_col,
        "train_rows": int(len(train_df)),
        "test_rows": int(len(test_df)),
        "train_unique_participants": int(train_df["DUPERSID"].nunique()),
        "test_unique_participants": int(test_df["DUPERSID"].nunique()),
        "train_positive_rate": round(pos_rate, 4),
        "test_positive_rate": round(float(y_test.mean()), 4),
        "models": {},
    }

    for name, spec in models_config.items():
        pipe = Pipeline([
            ("prep", build_preprocessor(num_cols, cat_cols)),
            ("model", spec["estimator"]),
        ])
        gs = GridSearchCV(
            estimator=pipe,
            param_grid=spec["param_grid"],
            scoring="roc_auc",
            cv=cv,
            n_jobs=-1,
            refit=True,
        )
        gs.fit(X_train, y_train, groups=groups_train)
        best_pipe = gs.best_estimator_
        joblib.dump(best_pipe, MODELS_DIR / f"{prefix}_{name}.joblib")

        trained[name] = best_pipe
        configs_record["models"][name] = {
            "best_params": gs.best_params_,
            "best_cv_roc_auc": round(float(gs.best_score_), 4),
        }

    with open(RESULTS_DIR / f"{prefix}_configs.json", "w", encoding="utf-8") as f:
        json.dump(configs_record, f, indent=2)

    return {
        "trained_models": trained,
        "train_df": train_df,
        "test_df": test_df,
        "feature_cols": feature_cols,
        "target_col": target_col,
        "configs": configs_record,
    }


def train_regression_suite(
    person_year_df: pd.DataFrame,
    target_col: str = "vmcs",
    prefix: str = "reg_vmcs",
) -> Dict[str, Any]:
    """Train and tune Ridge Linear Regression, Random Forest Regressor, and XGBoost Regressor."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    num_cols, cat_cols = get_feature_columns()
    feature_cols = num_cols + cat_cols

    train_df, test_df = _split_by_participant(person_year_df, target_col)
    X_train, y_train, groups_train = train_df[feature_cols], train_df[target_col].astype(float), train_df["DUPERSID"]

    cv = GroupKFold(n_splits=5)

    models_config = {
        "linear_ridge": {
            "estimator": Ridge(random_state=RANDOM_SEED),
            "param_grid": {"model__alpha": [0.1, 1.0, 10.0, 50.0, 100.0]},
        },
        "random_forest_regressor": {
            "estimator": RandomForestRegressor(random_state=RANDOM_SEED, n_jobs=-1),
            "param_grid": {
                "model__n_estimators": [250],
                "model__max_depth": [6, 10, 14],
                "model__min_samples_leaf": [10, 25],
            },
        },
        "xgboost_regressor": {
            "estimator": XGBRegressor(
                random_state=RANDOM_SEED,
                n_jobs=-1,
                tree_method="hist",
            ),
            "param_grid": {
                "model__n_estimators": [150, 300],
                "model__max_depth": [3, 5],
                "model__learning_rate": [0.03, 0.07],
                "model__subsample": [0.8],
                "model__colsample_bytree": [0.8],
            },
        },
    }

    trained = {}
    configs_record = {
        "target": target_col,
        "train_rows": int(len(train_df)),
        "test_rows": int(len(test_df)),
        "train_unique_participants": int(train_df["DUPERSID"].nunique()),
        "test_unique_participants": int(test_df["DUPERSID"].nunique()),
        "models": {},
    }

    for name, spec in models_config.items():
        pipe = Pipeline([
            ("prep", build_preprocessor(num_cols, cat_cols)),
            ("model", spec["estimator"]),
        ])
        gs = GridSearchCV(
            estimator=pipe,
            param_grid=spec["param_grid"],
            scoring="r2",
            cv=cv,
            n_jobs=-1,
            refit=True,
        )
        gs.fit(X_train, y_train, groups=groups_train)
        best_pipe = gs.best_estimator_
        joblib.dump(best_pipe, MODELS_DIR / f"{prefix}_{name}.joblib")

        trained[name] = best_pipe
        configs_record["models"][name] = {
            "best_params": gs.best_params_,
            "best_cv_r2": round(float(gs.best_score_), 4),
        }

    with open(RESULTS_DIR / f"{prefix}_configs.json", "w", encoding="utf-8") as f:
        json.dump(configs_record, f, indent=2)

    return {
        "trained_models": trained,
        "train_df": train_df,
        "test_df": test_df,
        "feature_cols": feature_cols,
        "target_col": target_col,
        "configs": configs_record,
    }
