from __future__ import annotations

import io
import json
import logging
import os
import sqlite3
import sys
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, Response
from fastapi.staticfiles import StaticFiles

ROOT = Path(__file__).resolve().parent
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from telecom_churn.config import (  # noqa: E402
    FIGURES_DIR,
    INTERIM_DATA_DIR,
    MODELS_DIR,
    PROCESSED_DATA_DIR,
    PROJECT_ROOT,
    REPORTS_DIR,
    SHAP_DIR,
    SQL_DIR,
)
from telecom_churn.data import validate_uploaded_dataframe  # noqa: E402
from telecom_churn.explainability import explain_individual_predictions  # noqa: E402
from telecom_churn.features import build_modeling_table  # noqa: E402
from telecom_churn.segmentation import score_and_segment  # noqa: E402

LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO").upper()
logging.basicConfig(level=getattr(logging, LOG_LEVEL, logging.INFO), format="%(levelname)s:%(name)s:%(message)s")
LOGGER = logging.getLogger(__name__)

MAX_UPLOAD_MB = int(os.getenv("MAX_UPLOAD_MB", "5"))
MAX_UPLOAD_BYTES = MAX_UPLOAD_MB * 1024 * 1024
ALLOWED_ORIGINS = [
    origin.strip()
    for origin in os.getenv("ALLOWED_ORIGINS", "http://127.0.0.1:8000,http://localhost:8000").split(",")
    if origin.strip()
]

app = FastAPI(
    title="Telecom Churn Analytics API",
    description="Production API for telecom customer churn prediction, explainability, segmentation, and SQL analytics.",
    version="2.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)

# Mount ONLY the generated figures directory (never PROJECT_ROOT)
FIGURES_DIR.mkdir(parents=True, exist_ok=True)
app.mount("/static/reports/figures", StaticFiles(directory=FIGURES_DIR), name="figures")

FIGURE_FILES = [
    ("01_churn_distribution.png", "Churn Distribution"),
    ("02_tenure_by_churn.png", "Account Tenure by Churn"),
    ("03_network_quality_by_churn.png", "Total Call Minutes by Churn"),
    ("04_complaints_by_churn.png", "Service Calls by Churn"),
    ("05_correlation_heatmap.png", "Correlation Heatmap"),
    ("06_model_comparison.png", "Model Comparison"),
    ("07_confusion_matrix.png", "Confusion Matrix"),
    ("08_roc_curve.png", "ROC Curve"),
    ("09_shap_feature_importance.png", "SHAP Feature Importance"),
    ("10_eli5_permutation_importance.png", "Permutation Importance"),
]

SQL_REPORTS = [
    ("01_call_duration_analysis", "Total Call Duration Analysis"),
    ("02_recharge_frequency_analysis", "Customer Value & Revenue Analysis"),
    ("03_complaint_analysis", "Complaint & Service Call Analysis"),
    ("04_customer_usage_aggregation", "Customer Usage Aggregation"),
]


def _serialize_customer_id(value) -> int | str | None:
    if pd.isna(value):
        return None
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)) and float(value).is_integer():
        return int(value)
    return str(value)


def _tables_from_upload(df: pd.DataFrame, schema: str) -> dict[str, pd.DataFrame]:
    if schema == "external":
        return {"full_customers": df}
    empty = pd.DataFrame()
    return {
        "customers": df,
        "calls": empty,
        "recharges": empty,
        "complaints": empty,
        "usage": empty,
    }


def _load_csv(path: Path) -> pd.DataFrame | None:
    if path.exists():
        return pd.read_csv(path)
    return None


@lru_cache(maxsize=1)
def _load_model_cached(model_path_str: str, meta_path_str: str):
    model = joblib.load(model_path_str)
    threshold = 0.5
    meta_path = Path(meta_path_str)
    if meta_path.exists():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            threshold = float(meta.get("prediction_threshold", 0.5))
        except Exception:
            pass
    return model, threshold


def _load_model_and_threshold():
    model_path = MODELS_DIR / "best_churn_model.joblib"
    if not model_path.exists():
        raise HTTPException(status_code=503, detail="Trained model artifact is not available.")
    meta_path = MODELS_DIR / "model_metadata.json"
    try:
        return _load_model_cached(str(model_path), str(meta_path))
    except Exception as exc:
        LOGGER.error("Failed to load model: %s", exc)
        raise HTTPException(status_code=500, detail="Unable to load prediction model.") from exc


def _percent(value: float) -> float:
    return round(float(value) * 100, 2)


def _clean_csv_content(content_bytes: bytes) -> bytes:
    try:
        text = content_bytes.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise HTTPException(status_code=400, detail="CSV must be UTF-8 encoded text.") from exc
    lines = [line for line in text.splitlines() if line.strip()]
    if not lines:
        raise HTTPException(status_code=400, detail="Uploaded CSV is empty.")
    start_idx = 0
    for i, line in enumerate(lines):
        if "customer_id" in line:
            start_idx = i
            break
    return "\n".join(lines[start_idx:]).encode("utf-8")


@app.get("/favicon.ico", include_in_schema=False)
async def favicon() -> Response:
    svg = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64">'
        '<rect width="64" height="64" rx="14" fill="#7c3aed"/>'
        '<path d="M16 42L26 30L36 36L48 20" stroke="#ffffff" stroke-width="6" '
        'fill="none" stroke-linecap="round" stroke-linejoin="round"/>'
        "</svg>"
    )
    return Response(content=svg, media_type="image/svg+xml")


@app.get("/static/styles.css")
async def serve_css():
    return FileResponse(PROJECT_ROOT / "styles.css", media_type="text/css")


@app.get("/static/script.js")
async def serve_js():
    return FileResponse(PROJECT_ROOT / "script.js", media_type="application/javascript")


@app.get("/", response_class=HTMLResponse)
async def index() -> HTMLResponse:
    html_path = PROJECT_ROOT / "index.html"
    return HTMLResponse(content=html_path.read_text(encoding="utf-8"))


@app.get("/health")
@app.get("/api/health")
async def health() -> dict:
    model_ready = False
    error_detail = None
    try:
        _load_model_and_threshold()
        model_ready = True
    except HTTPException as exc:
        error_detail = exc.detail
    payload = {
        "status": "ok" if model_ready else "degraded",
        "model_ready": model_ready,
        "version": app.version,
    }
    if error_detail:
        payload["detail"] = error_detail
    return payload


@app.get("/api/model")
async def model_info() -> dict:
    meta_path = MODELS_DIR / "model_metadata.json"
    metrics_df = _load_csv(REPORTS_DIR / "model_metrics.csv")
    metadata = {}
    if meta_path.exists():
        metadata = json.loads(meta_path.read_text(encoding="utf-8"))
    models = metrics_df.to_dict(orient="records") if metrics_df is not None else []
    return {"metadata": metadata, "models": models}


@app.get("/api/explainability")
async def explainability_info() -> dict:
    shap_df = _load_csv(SHAP_DIR / "shap_feature_importance.csv")
    perm_df = _load_csv(SHAP_DIR / "eli5_permutation_importance.csv")
    shap_items = []
    if shap_df is not None and not shap_df.empty:
        shap_items = [
            {
                "feature": str(r["feature"]).replace("num__", "").replace("cat__", ""),
                "mean_abs_shap": round(float(r["mean_abs_shap"]), 5),
            }
            for _, r in shap_df.head(12).iterrows()
        ]
    perm_items = []
    if perm_df is not None and not perm_df.empty:
        perm_items = [
            {
                "feature": str(r["feature"]),
                "importance_mean": round(float(r["importance_mean"]), 5),
                "importance_std": round(float(r["importance_std"]), 5),
            }
            for _, r in perm_df.head(12).iterrows()
        ]
    return {"shap": shap_items, "permutation": perm_items}


@app.get("/api/sql-analytics")
async def sql_analytics() -> dict:
    db_path = INTERIM_DATA_DIR / "telecom_churn.sqlite"
    reports_out = []
    summary_path = REPORTS_DIR / "sql_summary.json"
    summary_map = {}
    if summary_path.exists():
        try:
            summary_data = json.loads(summary_path.read_text(encoding="utf-8"))
            summary_map = {item["id"]: item for item in summary_data.get("reports", [])}
        except Exception:
            summary_map = {}

    for stem, title in SQL_REPORTS:
        csv_path = PROCESSED_DATA_DIR / f"{stem}.csv"
        df = _load_csv(csv_path)
        if df is None and db_path.exists() and (SQL_DIR / f"{stem}.sql").exists():
            query = (SQL_DIR / f"{stem}.sql").read_text(encoding="utf-8")
            with sqlite3.connect(db_path) as conn:
                df = pd.read_sql_query(query, conn)

        if df is not None:
            reports_out.append(
                {
                    "id": stem,
                    "title": title,
                    "row_count": int(len(df)),
                    "columns": list(df.columns),
                    "preview": df.head(5).fillna("").to_dict(orient="records"),
                    "source": "live_db",
                    "note": "Queried from local SQLite/processed analytics.",
                }
            )
        elif stem in summary_map:
            item = summary_map[stem]
            reports_out.append(
                {
                    "id": stem,
                    "title": title,
                    "row_count": int(item.get("row_count", 0)),
                    "columns": item.get("columns", []),
                    "preview": item.get("preview", []),
                    "source": "pipeline_summary",
                    "note": item.get(
                        "note",
                        "Summary metadata from pipeline run (customer-level rows omitted in public container).",
                    ),
                }
            )
        else:
            reports_out.append(
                {
                    "id": stem,
                    "title": title,
                    "row_count": 0,
                    "columns": [],
                    "preview": [],
                    "source": "unavailable",
                    "note": "SQLite database not present in ephemeral container.",
                }
            )
    return {"reports": reports_out}


@app.get("/api/dashboard")
async def dashboard() -> dict:
    metrics_df = _load_csv(REPORTS_DIR / "model_metrics.csv")
    leaderboard_df = _load_csv(REPORTS_DIR / "segment_leaderboard.csv")
    shap_df = _load_csv(SHAP_DIR / "shap_feature_importance.csv")
    eli5_df = _load_csv(SHAP_DIR / "eli5_permutation_importance.csv")
    segmented_df = _load_csv(PROCESSED_DATA_DIR / "segmented_customers.csv")

    best_model = "Random Forest"
    metrics = {}
    model_comparison = []
    if metrics_df is not None and not metrics_df.empty:
        best_model = str(metrics_df.iloc[0]["model"])
        best_row = metrics_df.iloc[0]
        metrics = {
            "accuracy": _percent(best_row["accuracy"]),
            "precision": _percent(best_row["precision"]),
            "recall": _percent(best_row["recall"]),
            "f1": _percent(best_row["f1"]),
            "roc_auc": _percent(best_row["roc_auc"]),
            "pr_auc": _percent(best_row["pr_auc"]) if "pr_auc" in best_row else None,
        }
        model_comparison = [
            {
                "name": str(row["model"]),
                "score": _percent(row["roc_auc"]),
            }
            for _, row in metrics_df.iterrows()
        ]

    shap_factors = []
    if shap_df is not None and not shap_df.empty and shap_df["mean_abs_shap"].sum() > 0:
        shap_factors = [
            {
                "feature": str(row["feature"]).replace("num__", "").replace("cat__", ""),
                "importance": round(float(row["mean_abs_shap"]), 4),
            }
            for _, row in shap_df.head(8).iterrows()
        ]

    importance = []
    if eli5_df is not None and not eli5_df.empty:
        importance = [
            str(row["feature"])
            for _, row in eli5_df.head(8).iterrows()
            if float(row.get("importance_mean", 0)) > 0
        ]

    segment_counts: dict[str, int] = {}
    portfolio_kpis = {
        "total_customers": 0,
        "churned_customers": 0,
        "churn_rate": 0.0,
        "at_risk_customers": 0,
        "revenue_at_risk": 0.0,
    }
    if segmented_df is not None and not segmented_df.empty:
        if "customer_segment" in segmented_df.columns:
            segment_counts = {
                str(k): int(v) for k, v in segmented_df["customer_segment"].value_counts().to_dict().items()
            }
        total = int(len(segmented_df))
        churned = int(segmented_df["churn"].sum()) if "churn" in segmented_df.columns else 0
        at_risk = int(segment_counts.get("At Risk", 0))
        rev_at_risk = (
            round(float(segmented_df["revenue_at_risk"].sum()), 2)
            if "revenue_at_risk" in segmented_df.columns
            else 0.0
        )
        portfolio_kpis = {
            "total_customers": total,
            "churned_customers": churned,
            "churn_rate": round((churned / total) * 100, 2) if total else 0.0,
            "at_risk_customers": at_risk,
            "revenue_at_risk": rev_at_risk,
        }

    leaderboard = []
    if leaderboard_df is not None and not leaderboard_df.empty:
        leaderboard = leaderboard_df.to_dict(orient="records")
        if portfolio_kpis["total_customers"] == 0:
            total_lb = int(leaderboard_df["customers"].sum())
            at_risk_row = leaderboard_df[leaderboard_df["customer_segment"] == "At Risk"]
            at_risk_lb = int(at_risk_row["customers"].sum()) if not at_risk_row.empty else 0
            rev_lb = (
                round(float(leaderboard_df["total_revenue_at_risk"].sum()), 2)
                if "total_revenue_at_risk" in leaderboard_df.columns
                else 0.0
            )
            segment_counts = {
                str(r["customer_segment"]): int(r["customers"])
                for _, r in leaderboard_df.iterrows()
            }
            meta_path = MODELS_DIR / "model_metadata.json"
            churn_rate_lb = 0.0
            churned_lb = 0
            if meta_path.exists():
                try:
                    meta = json.loads(meta_path.read_text(encoding="utf-8"))
                    dist = meta.get("class_distribution", {})
                    if "full_dataset_churned" in dist:
                        churned_lb = int(dist["full_dataset_churned"])
                        full_rows = int(dist.get("full_dataset_rows", total_lb)) or total_lb
                        churn_rate_lb = round((churned_lb / full_rows) * 100, 2)
                    else:
                        pos_rate = float(dist.get("train_positive_rate", 0.0))
                        churn_rate_lb = round(pos_rate * 100, 2)
                        churned_lb = int(round(total_lb * pos_rate))
                except Exception:
                    pass
            portfolio_kpis = {
                "total_customers": total_lb,
                "churned_customers": churned_lb,
                "churn_rate": churn_rate_lb,
                "at_risk_customers": at_risk_lb,
                "revenue_at_risk": rev_lb,
            }

    figures = [
        {
            "file": filename,
            "title": title,
            "url": f"/static/reports/figures/{filename}",
            "available": (FIGURES_DIR / filename).exists(),
        }
        for filename, title in FIGURE_FILES
    ]

    model_ready = (MODELS_DIR / "best_churn_model.joblib").exists()

    return {
        "model_ready": model_ready,
        "best_model": best_model,
        "metrics": metrics,
        "model_comparison": model_comparison,
        "importance_factors": importance,
        "shap_factors": shap_factors,
        "segment_counts": segment_counts,
        "segment_leaderboard": leaderboard,
        "portfolio_kpis": portfolio_kpis,
        "sql_reports": [title for _, title in SQL_REPORTS],
        "figures": figures,
    }


@app.post("/api/analyze")
async def analyze(
    file: UploadFile | None = File(default=None),
    csv_text: str | None = Form(default=None),
) -> dict:
    if file is None and (csv_text is None or not csv_text.strip()):
        raise HTTPException(status_code=400, detail="Submit a CSV file or CSV text.")

    if file is not None:
        filename = (file.filename or "").lower()
        if filename and not filename.endswith(".csv"):
            raise HTTPException(status_code=400, detail="Only .csv files are accepted.")
        content = await file.read()
    else:
        content = (csv_text or "").encode("utf-8")

    if len(content) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=413,
            detail=f"Uploaded CSV exceeds maximum allowed size of {MAX_UPLOAD_MB} MB.",
        )

    cleaned = _clean_csv_content(content)
    try:
        df = pd.read_csv(io.BytesIO(cleaned))
    except Exception as exc:
        raise HTTPException(status_code=400, detail="Unable to parse CSV format.") from exc

    try:
        df, schema = validate_uploaded_dataframe(df)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    model, threshold = _load_model_and_threshold()

    try:
        modeling_table = build_modeling_table(_tables_from_upload(df, schema))
        scored = score_and_segment(model, modeling_table, threshold=threshold)
    except Exception as exc:
        LOGGER.error("Scoring failed: %s", exc)
        raise HTTPException(status_code=400, detail="Unable to score uploaded dataset.") from exc

    scored["prediction"] = np.where(scored["churn_probability"] >= threshold, "Churn", "No Churn")

    # Compute genuine SHAP explanations for top 10 highest-risk customers
    top_scored = scored.head(10)
    if hasattr(model, "feature_names_in_"):
        X_top = top_scored.reindex(columns=model.feature_names_in_, fill_value=0)
    else:
        X_top = top_scored
    shap_drivers = explain_individual_predictions(model, X_top, top_k=4)

    explanations = [
        {
            "customer_id": _serialize_customer_id(row["customer_id"]),
            "top_drivers": drivers if drivers else [str(row["recommended_action"])],
        }
        for (_, row), drivers in zip(top_scored.iterrows(), shap_drivers)
    ]

    results = [
        {
            "customer_id": _serialize_customer_id(row["customer_id"]),
            "churn_probability": round(float(row["churn_probability"]), 4),
            "prediction": str(row["prediction"]),
            "risk_category": str(row.get("risk_category", "Low")),
            "segment": str(row.get("customer_segment", "Loyal")),
            "monthly_revenue": round(float(row.get("monthly_revenue", 0.0)), 2),
            "revenue_at_risk": round(float(row.get("revenue_at_risk", 0.0)), 2),
            "revenue_status": str(row.get("revenue_status", "provided")),
            "recommended_action": str(row.get("recommended_action", "")),
        }
        for _, row in scored.iterrows()
    ]

    segment_counts = {str(k): int(v) for k, v in scored["customer_segment"].value_counts().to_dict().items()}
    risk_counts = {str(k): int(v) for k, v in scored["risk_category"].value_counts().to_dict().items()}
    churned_count = int((scored["prediction"] == "Churn").sum())
    total_count = int(len(scored))
    churn_rate = round((churned_count / total_count) * 100, 2) if total_count else 0.0
    total_rev_at_risk = round(float(scored["revenue_at_risk"].sum()), 2)
    revenue_data_available = bool((scored.get("revenue_status", "provided") != "missing").any())

    return {
        "results": results,
        "summary": {
            "total_customers": total_count,
            "churned_customers": churned_count,
            "churn_rate": churn_rate,
            "at_risk_customers": int(segment_counts.get("At Risk", 0)),
            "total_revenue_at_risk": total_rev_at_risk,
            "revenue_data_available": revenue_data_available,
            "segment_counts": segment_counts,
            "risk_counts": risk_counts,
            "threshold_used": round(threshold, 4),
        },
        "explanations": explanations,
    }


@app.get("/api/sample")
async def sample() -> dict:
    sample_path = PROJECT_ROOT / "data" / "raw" / "external" / "test.csv"
    if not sample_path.exists():
        sample_path = PROJECT_ROOT / "data" / "raw" / "customers.csv"
    if sample_path.exists():
        try:
            with open(sample_path, "r", encoding="utf-8") as f:
                lines = [f.readline() for _ in range(11)]
            return {"csv_text": "".join(lines)}
        except Exception as exc:
            LOGGER.error("Error reading sample data: %s", exc)
            raise HTTPException(status_code=500, detail="Error reading sample data.") from exc
    sample_csv = (
        "customer_id,state,account_length,international_plan,voice_mail_plan,customer_service_calls,total_day_minutes,total_day_calls,total_day_charge,total_eve_charge,total_night_charge,total_intl_charge,total_charges\n"
        "SAMPLE_101,KS,128,No,Yes,1,265.1,110,45.07,16.78,11.01,2.70,75.56\n"
        "SAMPLE_102,NY,65,Yes,No,4,295.0,120,50.15,18.20,9.50,3.24,81.09\n"
        "SAMPLE_103,CA,210,No,No,0,140.5,85,23.89,14.10,8.20,1.89,48.08\n"
        "SAMPLE_104,TX,42,Yes,No,5,280.2,115,47.63,17.40,10.10,2.97,78.10\n"
        "SAMPLE_105,FL,95,No,Yes,2,190.0,98,32.30,15.60,9.00,2.16,59.06\n"
    )
    return {"csv_text": sample_csv}


@app.post("/api/predict_customer")
async def predict_customer(
    customer_id: str = Form("CUST_INDIVIDUAL"),
    state: str = Form("NY"),
    account_length: int = Form(100),
    international_plan: str = Form("No"),
    voice_mail_plan: str = Form("No"),
    customer_service_calls: int = Form(1),
    total_day_minutes: float = Form(180.0),
    total_day_calls: int = Form(100),
) -> dict:
    if account_length < 0 or customer_service_calls < 0 or total_day_minutes < 0 or total_day_calls < 0:
        raise HTTPException(status_code=400, detail="Numeric customer inputs must be non-negative.")

    data = {
        "customer_id": [customer_id],
        "state": [state],
        "account_length": [account_length],
        "area_code": [415],
        "international_plan": [international_plan],
        "voice_mail_plan": [voice_mail_plan],
        "number_vmail_messages": [25 if voice_mail_plan == "Yes" else 0],
        "total_day_minutes": [total_day_minutes],
        "total_day_calls": [total_day_calls],
        "total_day_charge": [round(total_day_minutes * 0.17, 2)],
        "total_eve_minutes": [200.0],
        "total_eve_calls": [100],
        "total_eve_charge": [17.0],
        "total_night_minutes": [200.0],
        "total_night_calls": [100],
        "total_night_charge": [9.0],
        "total_intl_minutes": [10.0],
        "total_intl_calls": [3],
        "total_intl_charge": [2.7],
        "customer_service_calls": [customer_service_calls],
    }
    df = pd.DataFrame(data)
    model, threshold = _load_model_and_threshold()

    try:
        modeling_table = build_modeling_table({"full_customers": df})
        scored = score_and_segment(model, modeling_table, threshold=threshold)
    except Exception as exc:
        LOGGER.error("Single prediction failed: %s", exc)
        raise HTTPException(status_code=500, detail="Single customer prediction failed.") from exc

    row = scored.iloc[0]
    prediction = "Churn" if float(row["churn_probability"]) >= threshold else "No Churn"
    X_single = scored.reindex(columns=model.feature_names_in_, fill_value=0) if hasattr(model, "feature_names_in_") else scored
    drivers_list = explain_individual_predictions(model, X_single, top_k=4)
    top_drivers = drivers_list[0] if drivers_list and drivers_list[0] else [str(row["recommended_action"])]

    return {
        "customer_id": _serialize_customer_id(row["customer_id"]),
        "churn_probability": round(float(row["churn_probability"]), 4),
        "prediction": prediction,
        "risk_category": str(row.get("risk_category", "Low")),
        "segment": str(row.get("customer_segment", "Loyal")),
        "revenue_at_risk": round(float(row.get("revenue_at_risk", 0.0)), 2),
        "recommended_action": str(row.get("recommended_action", "")),
        "top_drivers": top_drivers,
    }


if __name__ == "__main__":
    import uvicorn

    port = int(os.getenv("PORT", "8000"))
    uvicorn.run(app, host="127.0.0.1", port=port)
