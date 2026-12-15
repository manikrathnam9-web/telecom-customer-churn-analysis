from __future__ import annotations

import sqlite3
from pathlib import Path

import pandas as pd
import pytest

from telecom_churn.config import RAW_DATA_DIR, SQL_DIR
from telecom_churn.data import (
    generate_synthetic_telecom_data,
    load_external_telecom_dataset,
    validate_customer_table,
    validate_train_test_split,
)
from telecom_churn.explainability import create_explainability_reports
from telecom_churn.features import LEAKAGE_AND_ID_COLUMNS, build_modeling_table
from telecom_churn.modeling import train_and_evaluate
from telecom_churn.segmentation import score_and_segment
from telecom_churn.sql_analytics import load_tables_to_sqlite, run_sql_scripts


def test_feature_table_has_target(tmp_path):
    tables = generate_synthetic_telecom_data(tmp_path, n_customers=100, random_state=7)
    model_df = build_modeling_table(tables)
    assert "churn" in model_df.columns
    assert model_df["customer_id"].is_unique
    assert len(model_df) == 100


def test_validate_rejects_duplicate_ids():
    df = pd.DataFrame({"customer_id": [1, 1], "account_length": [10, 20]})
    with pytest.raises(ValueError, match="duplicate"):
        validate_customer_table(df, "dup_test")


def test_validate_train_test_split_catches_overlap():
    train = pd.DataFrame({"customer_id": [1, 2]})
    test = pd.DataFrame({"customer_id": [2, 3]})
    with pytest.raises(ValueError, match="overlap"):
        validate_train_test_split(train, test)


def test_external_modeling_table_has_no_target_leakage():
    ext_dir = RAW_DATA_DIR / "external"
    if not (ext_dir / "full_customers.csv").exists():
        pytest.skip("External dataset not available")
    tables = load_external_telecom_dataset(ext_dir)
    model_df = build_modeling_table(tables)

    forbidden = set(LEAKAGE_AND_ID_COLUMNS) - {"customer_id", "split"}
    forbidden.update({"days_since_last_recharge", "recharge_gap_risk"})
    assert forbidden.isdisjoint(model_df.columns), f"Leaked columns found: {forbidden.intersection(model_df.columns)}"
    assert model_df["customer_id"].is_unique
    assert len(model_df) == len(tables["full_customers"])


def test_training_explainability_and_segmentation_on_synthetic(tmp_path):
    tables = generate_synthetic_telecom_data(tmp_path, n_customers=180, random_state=11)
    model_df = build_modeling_table(tables)
    best_model, metrics, diagnostics = train_and_evaluate(model_df, "churn", random_state=11)

    assert {"val_roc_auc", "pr_auc", "brier_score", "roc_auc"}.issubset(metrics.columns)
    assert ((diagnostics["y_proba"] >= 0) & (diagnostics["y_proba"] <= 1)).all()
    dist = diagnostics["class_distribution"]
    assert dist["train_rows"] + dist["val_rows"] + dist["test_rows"] == dist["full_dataset_rows"]
    assert dist["train_full_rows"] == dist["train_rows"] + dist["val_rows"]

    reports = create_explainability_reports(
        best_model, diagnostics["X_test"], diagnostics["y_test"], tmp_path / "shap"
    )
    assert reports["shap_status"] == "ok"
    assert reports["shap_importance"]["mean_abs_shap"].sum() > 0

    segmented = score_and_segment(best_model, model_df, threshold=diagnostics["best_threshold"])
    assert set(segmented["customer_segment"]).issubset({"At Risk", "Dormant", "Loyal"})
    assert (segmented["revenue_at_risk"] >= 0).all()


def test_sql_analytics_matches_pandas(tmp_path):
    ext_dir = RAW_DATA_DIR / "external"
    if not (ext_dir / "full_customers.csv").exists():
        pytest.skip("External dataset not available")
    tables = load_external_telecom_dataset(ext_dir)
    db_path = tmp_path / "test.sqlite"
    load_tables_to_sqlite(tables, db_path)
    sql_outputs = run_sql_scripts(db_path, SQL_DIR)

    assert len(sql_outputs["01_call_duration_analysis"]) == len(tables["full_customers"])
    pandas_total = round(float(tables["full_customers"]["total_minutes"].sum()), 2)
    sql_total = round(float(sql_outputs["01_call_duration_analysis"]["total_call_minutes"].sum()), 2)
    assert abs(pandas_total - sql_total) < 5.0


def test_sql_summary_previews_privacy_and_aggregation():
    import json
    from telecom_churn.config import PROCESSED_DATA_DIR, REPORTS_DIR
    from telecom_churn.sql_analytics import build_sql_summary_payload

    summary_path = REPORTS_DIR / "sql_summary.json"
    assert summary_path.exists()
    payload = json.loads(summary_path.read_text(encoding="utf-8"))
    reports = {r["id"]: r for r in payload["reports"]}

    for stem in [
        "01_call_duration_analysis",
        "02_recharge_frequency_analysis",
        "03_complaint_analysis",
        "04_customer_usage_aggregation",
    ]:
        assert stem in reports
        rep = reports[stem]
        assert len(rep["preview"]) > 0
        assert len(rep["preview"]) <= 5
        for row in rep["preview"]:
            assert "customer_id" not in row
            assert "feedback_text" not in row
            assert int(row["customers"]) > 0
            assert 0.0 <= float(row["churn_rate"]) <= 1.0

    # Verify missing optional column handling safely
    partial_df = pd.DataFrame({"state": ["NY", "CA"], "day_minutes": [120.0, 200.0]})
    partial_payload = build_sql_summary_payload({"01_call_duration_analysis": partial_df})
    r1 = partial_payload["reports"][0]
    assert len(r1["preview"]) == 2
    assert r1["preview"][0]["churn_rate"] == 0.0
