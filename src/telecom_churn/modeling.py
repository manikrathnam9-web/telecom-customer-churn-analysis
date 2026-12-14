from __future__ import annotations

import json
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.calibration import calibration_curve
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from telecom_churn.features import LEAKAGE_AND_ID_COLUMNS

LOGGER = logging.getLogger(__name__)


def split_features_target(df: pd.DataFrame, target: str) -> tuple[pd.DataFrame, pd.Series]:
    X = df.drop(columns=[target])
    y = df[target].astype(int)
    return X, y


def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    numeric_features = X.select_dtypes(include=["number", "bool"]).columns.tolist()
    categorical_features = X.select_dtypes(exclude=["number", "bool"]).columns.tolist()
    numeric_transformer = Pipeline(
        steps=[("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]
    )
    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_features),
            ("cat", categorical_transformer, categorical_features),
        ]
    )


def get_models(random_state: int = 42, scale_pos_weight: float = 1.0) -> dict[str, object]:
    models: dict[str, object] = {
        "Logistic Regression": LogisticRegression(
            max_iter=1500, class_weight="balanced", random_state=random_state
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=250,
            max_depth=12,
            min_samples_leaf=3,
            class_weight="balanced_subsample",
            random_state=random_state,
            n_jobs=1,
        ),
        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=200,
            max_depth=3,
            learning_rate=0.05,
            subsample=0.9,
            random_state=random_state,
        ),
    }
    try:
        from xgboost import XGBClassifier

        models["XGBoost"] = XGBClassifier(
            n_estimators=220,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.9,
            colsample_bytree=0.9,
            scale_pos_weight=scale_pos_weight,
            eval_metric="logloss",
            random_state=random_state,
            n_jobs=1,
        )
    except Exception as exc:  # pragma: no cover - optional dependency
        LOGGER.warning("XGBoost unavailable: %s", exc)
    return models


def find_optimal_threshold(y_true: pd.Series | np.ndarray, y_proba: np.ndarray) -> float:
    """Find probability threshold maximizing F1 on the validation set."""
    precisions, recalls, thresholds = precision_recall_curve(y_true, y_proba)
    if len(thresholds) == 0:
        return 0.5
    f1_scores = (2 * precisions[:-1] * recalls[:-1]) / np.clip(
        precisions[:-1] + recalls[:-1], 1e-12, None
    )
    best_idx = int(np.argmax(f1_scores))
    return float(np.clip(thresholds[best_idx], 0.1, 0.9))


def train_and_evaluate(df: pd.DataFrame, target: str, random_state: int = 42):
    """Train candidate models using stratified train/validation/test splits."""
    feature_df = df.drop(columns=[*LEAKAGE_AND_ID_COLUMNS, "_revenue_provided"], errors="ignore")

    if "split" in df.columns and set(df["split"].unique()) >= {"train", "test"}:
        train_mask = df["split"].eq("train")
        test_mask = df["split"].eq("test")
        X_train_full = feature_df.loc[train_mask].drop(columns=[target], errors="ignore")
        y_train_full = feature_df.loc[train_mask, target].astype(int)
        X_test = feature_df.loc[test_mask].drop(columns=[target], errors="ignore")
        y_test = feature_df.loc[test_mask, target].astype(int)
    else:
        X, y = split_features_target(feature_df, target)
        X_train_full, X_test, y_train_full, y_test = train_test_split(
            X, y, test_size=0.2, stratify=y, random_state=random_state
        )

    # Validation split for model selection and threshold tuning (test remains untouched)
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_full,
        y_train_full,
        test_size=0.2,
        stratify=y_train_full,
        random_state=random_state,
    )

    neg_count = int((y_train == 0).sum())
    pos_count = max(int((y_train == 1).sum()), 1)
    scale_pos_weight = round(neg_count / pos_count, 3)

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)
    rows = []
    fitted_models = {}
    val_thresholds = {}

    for name, estimator in get_models(random_state, scale_pos_weight=scale_pos_weight).items():
        # Independent preprocessor per model
        val_pipeline = Pipeline(
            [("preprocessor", build_preprocessor(X_train)), ("model", estimator)]
        )
        cv_results = cross_validate(
            val_pipeline,
            X_train,
            y_train,
            cv=cv,
            scoring={"roc_auc": "roc_auc", "pr_auc": "average_precision"},
            n_jobs=1,
        )
        val_pipeline.fit(X_train, y_train)
        val_proba = val_pipeline.predict_proba(X_val)[:, 1]
        val_roc = float(roc_auc_score(y_val, val_proba))
        val_pr = float(average_precision_score(y_val, val_proba))
        val_brier = float(brier_score_loss(y_val, val_proba))
        opt_thresh = find_optimal_threshold(y_val, val_proba)
        val_thresholds[name] = opt_thresh

        # Refit on full training split (train + val) and evaluate once on held-out test
        full_pipeline = Pipeline(
            [("preprocessor", build_preprocessor(X_train_full)), ("model", estimator)]
        )
        full_pipeline.fit(X_train_full, y_train_full)
        y_proba = full_pipeline.predict_proba(X_test)[:, 1]
        y_pred = (y_proba >= opt_thresh).astype(int)

        rows.append(
            {
                "model": name,
                "val_roc_auc": val_roc,
                "val_pr_auc": val_pr,
                "val_brier_score": val_brier,
                "optimal_threshold": round(opt_thresh, 4),
                "accuracy": float(accuracy_score(y_test, y_pred)),
                "precision": float(precision_score(y_test, y_pred, zero_division=0)),
                "recall": float(recall_score(y_test, y_pred, zero_division=0)),
                "f1": float(f1_score(y_test, y_pred, zero_division=0)),
                "roc_auc": float(roc_auc_score(y_test, y_proba)),
                "pr_auc": float(average_precision_score(y_test, y_proba)),
                "brier_score": float(brier_score_loss(y_test, y_proba)),
                "cv_roc_auc_mean": float(np.mean(cv_results["test_roc_auc"])),
                "cv_roc_auc_std": float(np.std(cv_results["test_roc_auc"])),
                "cv_pr_auc_mean": float(np.mean(cv_results["test_pr_auc"])),
            }
        )
        fitted_models[name] = full_pipeline

    # Select best model strictly by validation ROC-AUC (never test set)
    metrics = pd.DataFrame(rows).sort_values("val_roc_auc", ascending=False).reset_index(drop=True)
    best_name = str(metrics.loc[0, "model"])
    best_model = fitted_models[best_name]
    best_threshold = float(metrics.loc[0, "optimal_threshold"])

    y_proba = best_model.predict_proba(X_test)[:, 1]
    y_pred = (y_proba >= best_threshold).astype(int)
    fpr, tpr, thresholds = roc_curve(y_test, y_proba)
    prob_true, prob_pred = calibration_curve(y_test, y_proba, n_bins=8, strategy="uniform")
    cls_report = classification_report(y_test, y_pred, output_dict=True, zero_division=0)

    diagnostics = {
        "best_model_name": best_name,
        "best_threshold": best_threshold,
        "confusion_matrix": confusion_matrix(y_test, y_pred),
        "classification_report": cls_report,
        "calibration_curve": pd.DataFrame(
            {"mean_predicted_prob": prob_pred, "fraction_of_positives": prob_true}
        ),
        "roc_curve": pd.DataFrame({"fpr": fpr, "tpr": tpr, "threshold": thresholds}),
        "X_train": X_train_full,
        "X_test": X_test,
        "y_train": y_train_full,
        "y_test": y_test,
        "y_pred": y_pred,
        "y_proba": y_proba,
        "fitted_models": fitted_models,
        "class_distribution": {
            "full_dataset_rows": int(len(df)),
            "full_dataset_churned": int(df[target].astype(int).sum()),
            "full_dataset_churn_rate": float(df[target].astype(int).mean()),
            "train_positive_rate": float(y_train_full.mean()),
            "test_positive_rate": float(y_test.mean()),
            "train_rows": int(len(y_train)),
            "val_rows": int(len(y_val)),
            "test_rows": int(len(y_test)),
            "train_full_rows": int(len(y_train_full)),
        },
    }
    return best_model, metrics, diagnostics


def save_model_metadata(
    output_path: Path,
    metrics: pd.DataFrame,
    diagnostics: dict,
    feature_columns: list[str],
    dataset_source: str,
) -> dict:
    """Persist model metadata JSON alongside the serialized model."""
    best_row = metrics.iloc[0].to_dict()
    metadata = {
        "model_type": diagnostics["best_model_name"],
        "prediction_threshold": float(diagnostics["best_threshold"]),
        "training_date_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_source": dataset_source,
        "class_distribution": diagnostics["class_distribution"],
        "feature_count": len(feature_columns),
        "feature_schema": feature_columns,
        "evaluation_metrics": {k: (float(v) if isinstance(v, (int, float, np.floating)) else v) for k, v in best_row.items()},
        "confusion_matrix": diagnostics["confusion_matrix"].tolist(),
        "dependency_versions": {
            "python": sys.version.split()[0],
            "pandas": pd.__version__,
            "numpy": np.__version__,
            "scikit_learn": sklearn.__version__,
        },
    }
    output_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return metadata
