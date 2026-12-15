from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pandas as pd

SQL_REPORT_TITLES = [
    ("01_call_duration_analysis", "Total Call Duration Analysis"),
    ("02_recharge_frequency_analysis", "Customer Value & Revenue Analysis"),
    ("03_complaint_analysis", "Complaint & Service Call Analysis"),
    ("04_customer_usage_aggregation", "Customer Usage Aggregation"),
]


def load_tables_to_sqlite(tables: dict[str, pd.DataFrame], database_path: Path) -> None:
    """Persist dataframes to SQLite for SQL-based analytics."""
    database_path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(database_path) as conn:
        for table_name, frame in tables.items():
            frame.to_sql(table_name, conn, if_exists="replace", index=False)


def run_sql_scripts(database_path: Path, sql_dir: Path) -> dict[str, pd.DataFrame]:
    """Run every SQL script and return each result as a dataframe."""
    outputs: dict[str, pd.DataFrame] = {}
    with sqlite3.connect(database_path) as conn:
        for script_path in sorted(sql_dir.glob("*.sql")):
            query = script_path.read_text(encoding="utf-8")
            outputs[script_path.stem] = pd.read_sql_query(query, conn)
    return outputs


def _safe_group_agg(
    df: pd.DataFrame,
    group_cols: list[str],
    metrics: dict[str, tuple[str, str, int]],
    top_n: int = 5,
) -> list[dict]:
    """Aggregate dataframe by group_cols without exposing any customer_id or PII."""
    available_groups = [c for c in group_cols if c in df.columns]
    if not available_groups or df.empty:
        return []

    work = df.copy()
    for col in available_groups:
        work[col] = work[col].fillna("unknown")

    grouped = work.groupby(available_groups, dropna=False)
    out = pd.DataFrame(index=grouped.size().index)
    out["customers"] = grouped.size().astype(int)

    for out_col, (src_col, agg_fn, decimals) in metrics.items():
        if src_col in work.columns:
            series = pd.to_numeric(work[src_col], errors="coerce")
            work[f"__tmp_{out_col}"] = series
            out[out_col] = grouped[f"__tmp_{out_col}"].agg(agg_fn).round(decimals).fillna(0.0)
        else:
            out[out_col] = 0.0

    out = out.reset_index().sort_values("customers", ascending=False).head(top_n)
    return out.to_dict(orient="records")


def build_sql_summary_payload(sql_outputs: dict[str, pd.DataFrame]) -> dict:
    """Build privacy-safe aggregated summary metadata for all SQL reports."""
    reports = []
    for stem, title in SQL_REPORT_TITLES:
        df = sql_outputs.get(stem)
        if df is None:
            reports.append(
                {
                    "id": stem,
                    "title": title,
                    "row_count": 0,
                    "columns": [],
                    "preview": [],
                    "note": "Report not generated.",
                }
            )
            continue

        if stem == "01_call_duration_analysis":
            preview = _safe_group_agg(
                df,
                ["state"],
                {
                    "avg_day_minutes": ("day_minutes", "mean", 2),
                    "avg_total_call_minutes": ("total_call_minutes", "mean", 2),
                    "avg_minutes_per_call": ("avg_minutes_per_call", "mean", 3),
                    "churn_rate": ("churn", "mean", 4),
                },
            )
            note = "Privacy-safe aggregated preview grouped by state (no customer IDs)."
        elif stem == "02_recharge_frequency_analysis":
            preview = _safe_group_agg(
                df,
                ["customer_value_segment", "usage_intensity"],
                {
                    "avg_total_charges": ("total_charges", "mean", 2),
                    "avg_estimated_clv": ("estimated_clv", "mean", 2),
                    "avg_retention_cost": ("retention_cost", "mean", 2),
                    "churn_rate": ("churn", "mean", 4),
                },
            )
            note = "Privacy-safe aggregated preview grouped by value segment and usage intensity (no customer IDs)."
        elif stem == "03_complaint_analysis":
            preview = _safe_group_agg(
                df,
                ["high_service_calls", "feedback_category"],
                {
                    "avg_service_calls": ("customer_service_calls", "mean", 2),
                    "avg_complaint_intensity": ("complaint_intensity", "mean", 2),
                    "churn_rate": ("churn", "mean", 4),
                },
            )
            note = "Privacy-safe aggregated preview grouped by high service calls and feedback category (no customer IDs)."
        else:
            preview = df.head(5).fillna("").to_dict(orient="records")
            note = "Aggregated usage summary (no customer IDs)."

        reports.append(
            {
                "id": stem,
                "title": title,
                "row_count": int(len(df)),
                "columns": list(df.columns),
                "preview": preview,
                "note": note,
            }
        )
    return {"reports": reports}


def write_sql_summary(sql_outputs: dict[str, pd.DataFrame], output_path: Path) -> dict:
    """Write reports/sql_summary.json safely."""
    payload = build_sql_summary_payload(sql_outputs)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload
