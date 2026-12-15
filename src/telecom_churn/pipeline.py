from __future__ import annotations

import logging
from pathlib import Path

import joblib
import pandas as pd

from telecom_churn.config import (
    FIGURES_DIR,
    INTERIM_DATA_DIR,
    MODELS_DIR,
    PROCESSED_DATA_DIR,
    RANDOM_STATE,
    RAW_DATA_DIR,
    REPORTS_DIR,
    SHAP_DIR,
    SQL_DIR,
    TARGET,
)
from telecom_churn.data import generate_synthetic_telecom_data, load_external_telecom_dataset
from telecom_churn.explainability import create_explainability_reports
from telecom_churn.features import build_modeling_table
from telecom_churn.modeling import save_model_metadata, train_and_evaluate
from telecom_churn.reporting import write_reports
from telecom_churn.segmentation import score_and_segment
from telecom_churn.sql_analytics import load_tables_to_sqlite, run_sql_scripts, write_sql_summary
from telecom_churn.visualization import save_eda_charts

logging.basicConfig(level=logging.INFO, format="%(levelname)s:%(name)s:%(message)s")
LOGGER = logging.getLogger(__name__)


def run_pipeline(project_root: Path | None = None) -> dict[str, object]:
    """Run the full telecom churn project from data to reports."""
    for folder in [RAW_DATA_DIR, INTERIM_DATA_DIR, PROCESSED_DATA_DIR, MODELS_DIR, REPORTS_DIR, FIGURES_DIR, SHAP_DIR]:
        folder.mkdir(parents=True, exist_ok=True)

    external_dir = RAW_DATA_DIR / "external"
    if (external_dir / "full_customers.csv").exists():
        tables = load_external_telecom_dataset(external_dir)
    else:
        tables = generate_synthetic_telecom_data(RAW_DATA_DIR, random_state=RANDOM_STATE)
    database_path = INTERIM_DATA_DIR / "telecom_churn.sqlite"
    load_tables_to_sqlite(tables, database_path)
    sql_outputs = run_sql_scripts(database_path, SQL_DIR)
    for name, frame in sql_outputs.items():
        frame.to_csv(PROCESSED_DATA_DIR / f"{name}.csv", index=False)
    write_sql_summary(sql_outputs, REPORTS_DIR / "sql_summary.json")

    model_df = build_modeling_table(tables)
    model_df.to_csv(PROCESSED_DATA_DIR / "modeling_table.csv", index=False)

    best_model, metrics, diagnostics = train_and_evaluate(model_df, TARGET, RANDOM_STATE)
    metrics.to_csv(REPORTS_DIR / "model_metrics.csv", index=False)
    joblib.dump(best_model, MODELS_DIR / "best_churn_model.joblib")
    dataset_source = "external (data/raw/external)" if (external_dir / "full_customers.csv").exists() else "synthetic (data/raw)"
    save_model_metadata(
        MODELS_DIR / "model_metadata.json",
        metrics=metrics,
        diagnostics=diagnostics,
        feature_columns=list(diagnostics["X_train"].columns),
        dataset_source=dataset_source,
    )

    explainability_reports = create_explainability_reports(
        best_model, diagnostics["X_test"], diagnostics["y_test"], SHAP_DIR
    )
    segmented = score_and_segment(
        best_model, model_df, threshold=diagnostics["best_threshold"]
    )
    segmented.to_csv(PROCESSED_DATA_DIR / "segmented_customers.csv", index=False)

    save_eda_charts(model_df, metrics, diagnostics, explainability_reports, FIGURES_DIR)
    write_reports(
        metrics,
        segmented,
        explainability_reports["shap_importance"],
        REPORTS_DIR,
        explainability_reports["eli5_importance"],
    )

    leaderboard = segmented.groupby("customer_segment").agg(
        customers=("customer_id", "count"),
        avg_churn_risk=("churn_risk_score", "mean"),
        avg_monthly_bill=("monthly_bill", "mean"),
        total_revenue_at_risk=("revenue_at_risk", "sum"),
    ).reset_index()
    leaderboard.to_csv(REPORTS_DIR / "segment_leaderboard.csv", index=False)

    LOGGER.info("Pipeline complete. Best model: %s", diagnostics["best_model_name"])
    return {
        "metrics": metrics,
        "leaderboard": leaderboard,
        "segmented_customers": segmented,
        "sql_outputs": sql_outputs,
        "diagnostics": diagnostics,
        "explainability_reports": explainability_reports,
    }


if __name__ == "__main__":
    run_pipeline()
