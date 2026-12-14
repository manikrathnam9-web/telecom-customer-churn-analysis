from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path.cwd() / ".matplotlib_cache"))

import matplotlib
import pandas as pd
import seaborn as sns

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sns.set_theme(style="whitegrid", palette="Set2")


def save_eda_charts(model_df: pd.DataFrame, metrics: pd.DataFrame, diagnostics: dict, reports: dict, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    _bar(model_df, "churn", "Churn Distribution", output_dir / "01_churn_distribution.png")

    tenure_col = "account_length" if "account_length" in model_df.columns else "tenure_months"
    _box(model_df, "churn", tenure_col, "Account Tenure by Churn", output_dir / "02_tenure_by_churn.png")

    usage_col = "total_minutes" if "total_minutes" in model_df.columns else "network_quality_score"
    usage_title = "Total Call Minutes by Churn" if usage_col == "total_minutes" else "Network Quality by Churn"
    _box(model_df, "churn", usage_col, usage_title, output_dir / "03_network_quality_by_churn.png")

    complaint_col = "customer_service_calls" if "customer_service_calls" in model_df.columns else "complaints_90d"
    _box(model_df, "churn", complaint_col, "Service Calls / Complaints by Churn", output_dir / "04_complaints_by_churn.png")

    candidate_cols = [
        "account_length",
        "total_charges",
        "total_minutes",
        "customer_service_calls",
        "complaint_intensity",
        "bill_pressure",
        "tenure_months",
        "monthly_bill",
        "network_quality_score",
        "data_usage_actual_gb",
        "churn",
    ]
    numeric_cols = [col for col in candidate_cols if col in model_df.columns]
    plt.figure(figsize=(10, 7))
    sns.heatmap(model_df[numeric_cols].corr(), annot=True, fmt=".2f", cmap="vlag", center=0)
    plt.title("Correlation Heatmap")
    plt.tight_layout()
    plt.savefig(output_dir / "05_correlation_heatmap.png", dpi=180)
    plt.close()

    plt.figure(figsize=(9, 5))
    sns.barplot(data=metrics, x="roc_auc", y="model", color="#3A7CA5")
    plt.xlim(0.5, 1.0)
    plt.title("Model ROC-AUC Comparison (Test Set)")
    plt.tight_layout()
    plt.savefig(output_dir / "06_model_comparison.png", dpi=180)
    plt.close()

    cm = diagnostics["confusion_matrix"]
    plt.figure(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False)
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title(f"Confusion Matrix - {diagnostics['best_model_name']}")
    plt.tight_layout()
    plt.savefig(output_dir / "07_confusion_matrix.png", dpi=180)
    plt.close()

    roc_df = diagnostics["roc_curve"]
    plt.figure(figsize=(6, 5))
    sns.lineplot(data=roc_df, x="fpr", y="tpr", linewidth=2.5)
    plt.plot([0, 1], [0, 1], linestyle="--", color="gray")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve")
    plt.tight_layout()
    plt.savefig(output_dir / "08_roc_curve.png", dpi=180)
    plt.close()

    shap_df = reports.get("shap_importance", pd.DataFrame())
    if not shap_df.empty and shap_df["mean_abs_shap"].sum() > 0:
        top_shap = shap_df.head(15).copy()
        top_shap["feature"] = top_shap["feature"].str.replace("num__", "", regex=False).str.replace("cat__", "", regex=False)
        plt.figure(figsize=(9, 6))
        sns.barplot(data=top_shap, x="mean_abs_shap", y="feature", color="#F28E2B")
        plt.title("Top SHAP Feature Importance (Mean |SHAP|)")
        plt.tight_layout()
        plt.savefig(output_dir / "09_shap_feature_importance.png", dpi=180)
        plt.close()

    eli5_df = reports["eli5_importance"].head(15)
    plt.figure(figsize=(9, 6))
    sns.barplot(data=eli5_df, x="importance_mean", y="feature", color="#59A14F")
    plt.title("Permutation Importance (ROC-AUC Drop)")
    plt.tight_layout()
    plt.savefig(output_dir / "10_eli5_permutation_importance.png", dpi=180)
    plt.close()


def _bar(df: pd.DataFrame, column: str, title: str, path: Path) -> None:
    plt.figure(figsize=(7, 5))
    sns.countplot(data=df, x=column)
    plt.title(title)
    plt.tight_layout()
    plt.savefig(path, dpi=180)
    plt.close()


def _box(df: pd.DataFrame, x: str, y: str, title: str, path: Path) -> None:
    plt.figure(figsize=(7, 5))
    sns.boxplot(data=df, x=x, y=y)
    plt.title(title)
    plt.tight_layout()
    plt.savefig(path, dpi=180)
    plt.close()
