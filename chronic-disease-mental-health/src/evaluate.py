"""Model evaluation, explainability (SHAP, permutation importance, LR coefficients), and reporting."""

import json
from typing import Dict, Any
import numpy as np
import pandas as pd
import shap

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    roc_curve,
    precision_recall_curve,
)
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.base import clone
from sklearn.inspection import permutation_importance

from .config import RANDOM_SEED, RESULTS_DIR


def _get_feature_names(pipe) -> list:
    """Extract clean feature names after ColumnTransformer preprocessing."""
    prep = pipe.named_steps["prep"]
    names = []
    for name, trans, cols in prep.transformers_:
        if name == "num":
            names.extend(list(cols))
        elif name == "cat":
            ohe = trans.named_steps["ohe"]
            names.extend(list(ohe.get_feature_names_out(cols)))
    return names


def evaluate_classification_suite(bundle: Dict[str, Any], prefix: str = "clf_k6") -> Dict[str, Any]:
    """Evaluate classification models on held-out participant-grouped test set + extract explainability."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    train_df = bundle["train_df"]
    test_df = bundle["test_df"]
    feature_cols = bundle["feature_cols"]
    target_col = bundle["target_col"]

    X_train = train_df[feature_cols]
    y_train = train_df[target_col].astype(int).values
    groups_train = train_df["DUPERSID"]

    X_test = test_df[feature_cols]
    y_test = test_df[target_col].astype(int).values

    results = {}
    roc_curves = {}
    pr_curves = {}
    conf_matrices = {}
    cv = GroupKFold(n_splits=5)

    for name, pipe in bundle["trained_models"].items():
        # Calibrate F1-optimal probability threshold strictly on OOF CV training predictions (zero test leakage)
        oof_prob = cross_val_predict(
            clone(pipe), X_train, y_train, groups=groups_train, cv=cv, method="predict_proba", n_jobs=-1
        )[:, 1]
        oof_precs, oof_recs, oof_threshs = precision_recall_curve(y_train, oof_prob)
        oof_f1s = 2 * oof_precs[:-1] * oof_recs[:-1] / np.maximum(oof_precs[:-1] + oof_recs[:-1], 1e-9)
        best_thresh = float(oof_threshs[int(np.argmax(oof_f1s))])

        y_prob = pipe.predict_proba(X_test)[:, 1]
        y_pred_default = (y_prob >= 0.50).astype(int)
        y_pred_opt = (y_prob >= best_thresh).astype(int)
        precs, recs, _ = precision_recall_curve(y_test, y_prob)

        cm_def = confusion_matrix(y_test, y_pred_default).tolist()
        cm_opt = confusion_matrix(y_test, y_pred_opt).tolist()

        results[name] = {
            "cv_roc_auc": bundle["configs"]["models"][name]["best_cv_roc_auc"],
            "test_roc_auc": round(float(roc_auc_score(y_test, y_prob)), 4),
            "test_pr_auc": round(float(average_precision_score(y_test, y_prob)), 4),
            "default_thresh_0.5": {
                "accuracy": round(float(accuracy_score(y_test, y_pred_default)), 4),
                "precision": round(float(precision_score(y_test, y_pred_default, zero_division=0)), 4),
                "recall": round(float(recall_score(y_test, y_pred_default, zero_division=0)), 4),
                "f1": round(float(f1_score(y_test, y_pred_default, zero_division=0)), 4),
                "confusion_matrix": cm_def,
            },
            "f1_tuned_threshold": {
                "threshold": round(best_thresh, 4),
                "accuracy": round(float(accuracy_score(y_test, y_pred_opt)), 4),
                "precision": round(float(precision_score(y_test, y_pred_opt, zero_division=0)), 4),
                "recall": round(float(recall_score(y_test, y_pred_opt, zero_division=0)), 4),
                "f1": round(float(f1_score(y_test, y_pred_opt, zero_division=0)), 4),
                "confusion_matrix": cm_opt,
            },
        }
        conf_matrices[name] = cm_def
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        roc_curves[name] = {"fpr": fpr.tolist(), "tpr": tpr.tolist()}
        pr_curves[name] = {"precision": precs.tolist(), "recall": recs.tolist()}

    # Explainability 1: Logistic Regression coefficients & odds ratios
    if "logistic_regression" in bundle["trained_models"]:
        lr_pipe = bundle["trained_models"]["logistic_regression"]
        feat_names = _get_feature_names(lr_pipe)
        coefs = lr_pipe.named_steps["model"].coef_[0]
        lr_df = pd.DataFrame({
            "feature": feat_names,
            "coef_log_odds": np.round(coefs, 4),
            "odds_ratio": np.round(np.exp(coefs), 4),
            "abs_coef": np.round(np.abs(coefs), 4),
        }).sort_values("abs_coef", ascending=False)
        lr_df.to_csv(RESULTS_DIR / f"{prefix}_logistic_coefficients.csv", index=False)

    # Explainability 2: Best model by test ROC-AUC -> Permutation Importance + SHAP
    best_name = max(results.keys(), key=lambda k: results[k]["test_roc_auc"])
    best_pipe = bundle["trained_models"][best_name]

    perm = permutation_importance(
        best_pipe, X_test, y_test, n_repeats=10, random_state=RANDOM_SEED, scoring="roc_auc", n_jobs=-1
    )
    perm_df = pd.DataFrame({
        "feature": feature_cols,
        "perm_importance_mean": np.round(perm.importances_mean, 5),
        "perm_importance_std": np.round(perm.importances_std, 5),
    }).sort_values("perm_importance_mean", ascending=False)
    perm_df.to_csv(RESULTS_DIR / f"{prefix}_permutation_importance.csv", index=False)

    # SHAP values on transformed features for tree model (XGBoost or Random Forest)
    tree_name = "xgboost" if "xgboost" in bundle["trained_models"] else "random_forest"
    tree_pipe = bundle["trained_models"][tree_name]
    prep = tree_pipe.named_steps["prep"]
    tree_model = tree_pipe.named_steps["model"]
    trans_names = _get_feature_names(tree_pipe)
    X_test_trans = prep.transform(X_test)

    # Subsample up to 1,500 test rows for crisp SHAP computation
    rng = np.random.default_rng(RANDOM_SEED)
    shap_idx = rng.choice(len(X_test_trans), size=min(1500, len(X_test_trans)), replace=False)
    X_shap = X_test_trans[shap_idx]

    explainer = shap.TreeExplainer(tree_model)
    shap_vals = explainer.shap_values(X_shap)
    # RandomForest TreeExplainer may return list [neg, pos] or 3D array (n, p, 2)
    if isinstance(shap_vals, list):
        shap_vals = shap_vals[1]
    elif isinstance(shap_vals, np.ndarray) and shap_vals.ndim == 3:
        shap_vals = shap_vals[:, :, 1]

    mean_abs_shap = np.abs(shap_vals).mean(axis=0)
    shap_df = pd.DataFrame({
        "feature": trans_names,
        "mean_abs_shap": np.round(mean_abs_shap, 5),
    }).sort_values("mean_abs_shap", ascending=False)
    shap_df.to_csv(RESULTS_DIR / f"{prefix}_shap_importance.csv", index=False)

    # Save raw SHAP values & sample matrix for plotting
    np.savez(
        RESULTS_DIR / f"{prefix}_shap_values.npz",
        shap_values=shap_vals,
        X_sample=X_shap,
        feature_names=np.array(trans_names, dtype=object),
    )

    out = {
        "best_model": best_name,
        "tree_shap_model": tree_name,
        "metrics": results,
        "top_10_shap_features": shap_df.head(10).to_dict(orient="records"),
        "top_10_perm_features": perm_df.head(10).to_dict(orient="records"),
    }
    with open(RESULTS_DIR / f"{prefix}_evaluation.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    with open(RESULTS_DIR / f"{prefix}_curves.json", "w", encoding="utf-8") as f:
        json.dump({"roc": roc_curves, "pr": pr_curves}, f)

    return out


def evaluate_regression_suite(bundle: Dict[str, Any], prefix: str = "reg_vmcs") -> Dict[str, Any]:
    """Evaluate regression models on held-out participant-grouped test set."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    test_df = bundle["test_df"]
    feature_cols = bundle["feature_cols"]
    target_col = bundle["target_col"]
    X_test = test_df[feature_cols]
    y_test = test_df[target_col].astype(float).values

    results = {}
    for name, pipe in bundle["trained_models"].items():
        y_pred = pipe.predict(X_test)
        mse = float(mean_squared_error(y_test, y_pred))
        results[name] = {
            "cv_r2": bundle["configs"]["models"][name]["best_cv_r2"],
            "test_mae": round(float(mean_absolute_error(y_test, y_pred)), 4),
            "test_mse": round(mse, 4),
            "test_rmse": round(float(np.sqrt(mse)), 4),
            "test_r2": round(float(r2_score(y_test, y_pred)), 4),
        }

    best_name = max(results.keys(), key=lambda k: results[k]["test_r2"])
    out = {"best_model": best_name, "target": target_col, "metrics": results}
    with open(RESULTS_DIR / f"{prefix}_evaluation.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    return out
