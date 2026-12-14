from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance

LOGGER = logging.getLogger(__name__)


def get_feature_names(pipeline) -> list[str]:
    preprocessor = pipeline.named_steps["preprocessor"]
    return list(preprocessor.get_feature_names_out())


def _compute_shap_matrix(pipeline, X: pd.DataFrame, max_samples: int = 400) -> tuple[np.ndarray, list[str], np.ndarray]:
    """Compute real SHAP values for tree or linear models without fabricating zeros."""
    import shap

    feature_names = get_feature_names(pipeline)
    transformed = pipeline.named_steps["preprocessor"].transform(X)
    if hasattr(transformed, "toarray"):
        transformed = transformed.toarray()

    sample = np.asarray(transformed[: min(max_samples, transformed.shape[0])], dtype=float)
    model = pipeline.named_steps["model"]
    model_cls = model.__class__.__name__

    if model_cls in {"RandomForestClassifier", "GradientBoostingClassifier", "XGBClassifier"}:
        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(sample, check_additivity=False)
        if isinstance(shap_values, list):
            values = np.asarray(shap_values[1], dtype=float)
        else:
            values = np.asarray(shap_values, dtype=float)
            if values.ndim == 3:
                values = values[:, :, 1]
    elif model_cls == "LogisticRegression":
        explainer = shap.LinearExplainer(model, sample)
        values = np.asarray(explainer.shap_values(sample), dtype=float)
    else:
        background = sample[: min(50, len(sample))]
        explainer = shap.KernelExplainer(lambda z: model.predict_proba(z)[:, 1], background)
        values = np.asarray(explainer.shap_values(sample[: min(100, len(sample))]), dtype=float)
        sample = sample[: len(values)]

    return values, feature_names, sample


def create_explainability_reports(pipeline, X_test: pd.DataFrame, y_test, output_dir: Path) -> dict:
    """Create genuine SHAP and permutation importance reports."""
    output_dir.mkdir(parents=True, exist_ok=True)
    reports: dict = {}

    try:
        values, feature_names, sample = _compute_shap_matrix(pipeline, X_test)
        mean_abs = np.abs(values).mean(axis=0)
        shap_importance = (
            pd.DataFrame({"feature": feature_names, "mean_abs_shap": mean_abs})
            .sort_values("mean_abs_shap", ascending=False)
            .reset_index(drop=True)
        )
        shap_importance.to_csv(output_dir / "shap_feature_importance.csv", index=False)
        reports["shap_importance"] = shap_importance
        reports["shap_values"] = values
        reports["shap_sample"] = sample
        reports["shap_feature_names"] = feature_names
        reports["shap_status"] = "ok"
    except Exception as exc:
        LOGGER.error("SHAP computation failed: %s", exc)
        reports["shap_importance"] = pd.DataFrame(columns=["feature", "mean_abs_shap"])
        reports["shap_status"] = f"error: {exc}"

    permutation = permutation_importance(
        pipeline, X_test, y_test, scoring="roc_auc", n_repeats=8, random_state=42, n_jobs=1
    )
    perm_df = (
        pd.DataFrame(
            {
                "feature": X_test.columns,
                "importance_mean": permutation.importances_mean,
                "importance_std": permutation.importances_std,
            }
        )
        .sort_values("importance_mean", ascending=False)
        .reset_index(drop=True)
    )
    perm_df.to_csv(output_dir / "eli5_permutation_importance.csv", index=False)
    reports["eli5_importance"] = perm_df
    return reports


def explain_individual_predictions(pipeline, X: pd.DataFrame, top_k: int = 4) -> list[list[str]]:
    """Return top per-customer SHAP drivers for each row in X."""
    try:
        values, feature_names, _ = _compute_shap_matrix(pipeline, X, max_samples=len(X))
    except Exception as exc:
        LOGGER.warning("Individual SHAP explanation fallback: %s", exc)
        return [[] for _ in range(len(X))]

    explanations: list[list[str]] = []
    for row_vals in values:
        top_idx = np.argsort(np.abs(row_vals))[::-1][:top_k]
        drivers = []
        for idx in top_idx:
            raw_name = feature_names[idx].replace("num__", "").replace("cat__", "")
            direction = "increases risk" if row_vals[idx] > 0 else "reduces risk"
            drivers.append(f"{raw_name} ({direction})")
        explanations.append(drivers)
    return explanations
