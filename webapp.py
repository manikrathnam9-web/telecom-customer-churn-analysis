from __future__ import annotations

import io
import logging
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles

ROOT = Path(__file__).resolve().parent
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from telecom_churn.config import (  # noqa: E402
    FIGURES_DIR,
    MODELS_DIR,
    PROCESSED_DATA_DIR,
    PROJECT_ROOT,
    REPORTS_DIR,
    SHAP_DIR,
)
from telecom_churn.features import build_modeling_table  # noqa: E402
from telecom_churn.segmentation import score_and_segment  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(levelname)s:%(name)s:%(message)s")
LOGGER = logging.getLogger(__name__)
LATEST_ANALYSIS = None

app = FastAPI(title="Telecom Churn Analytics")
app.mount("/static", StaticFiles(directory=PROJECT_ROOT), name="static")

FIGURE_FILES = [
    ("01_churn_distribution.png", "Churn Distribution"),
    ("02_tenure_by_churn.png", "Tenure by Churn"),
    ("03_network_quality_by_churn.png", "Network Quality by Churn"),
    ("04_complaints_by_churn.png", "Complaints by Churn"),
    ("05_correlation_heatmap.png", "Correlation Heatmap"),
    ("06_model_comparison.png", "Model Comparison"),
    ("07_confusion_matrix.png", "Confusion Matrix"),
    ("08_roc_curve.png", "ROC Curve"),
    ("09_shap_feature_importance.png", "SHAP Feature Importance"),
    ("10_eli5_permutation_importance.png", "ELI5 Permutation Importance"),
]

SQL_REPORTS = [
    "Total call duration",
    "Recharge frequency",
    "Complaint analysis",
    "Customer usage aggregation",
]


def _serialize_customer_id(value) -> int | str | None:
    if pd.isna(value):
        return None
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)) and float(value).is_integer():
        return int(value)
    return str(value)


def _detect_upload_schema(df: pd.DataFrame) -> str:
    external_markers = {"account_length", "total_minutes", "total_charges", "customer_service_calls"}
    if external_markers.intersection(df.columns):
        return "external"
    return "synthetic"


def _tables_from_upload(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    if _detect_upload_schema(df) == "external":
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


def _percent(value: float) -> float:
    return round(float(value) * 100, 2)


@app.get("/", response_class=HTMLResponse)
async def index() -> HTMLResponse:
    html_path = PROJECT_ROOT / "index.html"
    return HTMLResponse(content=html_path.read_text(encoding="utf-8"))


@app.get("/api/dashboard")
async def dashboard() -> dict:
    metrics_df = _load_csv(REPORTS_DIR / "model_metrics.csv")
    leaderboard_df = _load_csv(REPORTS_DIR / "segment_leaderboard.csv")
    shap_df = _load_csv(SHAP_DIR / "shap_feature_importance.csv")
    eli5_df = _load_csv(SHAP_DIR / "eli5_permutation_importance.csv")
    segmented_df = _load_csv(PROCESSED_DATA_DIR / "segmented_customers.csv")

    best_model = "Gradient Boosting"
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
        }
        model_comparison = [
            {
                "name": str(row["model"]),
                "score": _percent(row["roc_auc"]),
            }
            for _, row in metrics_df.iterrows()
        ]

    importance = []
    if eli5_df is not None and not eli5_df.empty:
        importance = [
            str(row["feature"])
            for _, row in eli5_df.head(8).iterrows()
            if float(row.get("importance_mean", 0)) > 0
        ]
    if not importance and shap_df is not None and not shap_df.empty:
        importance = [
            str(row["feature"])
            for _, row in shap_df.head(8).iterrows()
            if float(row.get("mean_abs_shap", 0)) > 0
        ]

    segment_counts = {}

    global LATEST_ANALYSIS

    if LATEST_ANALYSIS is not None:
        segment_counts = LATEST_ANALYSIS["segment_counts"]
    elif segmented_df is not None and "customer_segment" in segmented_df.columns:
        segment_counts = segmented_df["customer_segment"].value_counts().to_dict()

        leaderboard = []
        if leaderboard_df is not None and not leaderboard_df.empty:
            leaderboard = leaderboard_df.to_dict(orient="records")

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
        "segment_counts": segment_counts,
        "segment_leaderboard": leaderboard,
        "sql_reports": SQL_REPORTS,
        "figures": figures,
        "outputs": {
    "model": "models/best_churn_model.joblib",
    "executive_summary": "reports/executive_summary.md",
    "presentation": "reports/telecom_churn_report.pptx",
    "segmented_customers": "data/processed/segmented_customers.csv",
    "uploaded_customers": (
        LATEST_ANALYSIS["total_customers"]
        if LATEST_ANALYSIS
        else 0
    ),
    "uploaded_churn_rate": (
        LATEST_ANALYSIS["churn_rate"]
        if LATEST_ANALYSIS
        else 0
    ),
},
    }


def _clean_csv_content(content_bytes: bytes) -> bytes:
    try:
        text = content_bytes.decode("utf-8")
        lines = text.splitlines()
        start_idx = 0
        for i, line in enumerate(lines):
            if "customer_id" in line:
                start_idx = i
                break
        return "\n".join(lines[start_idx:]).encode("utf-8")
    except Exception:
        return content_bytes


@app.post("/api/analyze")
async def analyze(
    file: UploadFile | None = File(default=None),
    csv_text: str | None = Form(default=None),
) -> dict:
    if file is None and not csv_text:
        raise HTTPException(status_code=400, detail="Submit a CSV file or CSV text.")

    content = await file.read() if file is not None else csv_text.encode("utf-8")
    content = _clean_csv_content(content)
    try:
        df = pd.read_csv(io.BytesIO(content))
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Unable to parse CSV: {exc}") from exc

    if "customer_id" not in df.columns:
        raise HTTPException(status_code=400, detail="CSV must contain a customer_id column.")

    model_path = MODELS_DIR / "best_churn_model.joblib"
    if not model_path.exists():
        raise HTTPException(
            status_code=500,
            detail="Model not trained. Run: python -m telecom_churn.pipeline",
        )

    try:
        model = joblib.load(model_path)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Unable to load model: {exc}") from exc

    try:
        modeling_table = build_modeling_table(_tables_from_upload(df))
        print("\n========== MODELING TABLE ==========")
        print(modeling_table.head())
        print(modeling_table.shape)
        print(modeling_table.columns.tolist())
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Unable to build modeling table: {exc}") from exc

    try:
        scored = score_and_segment(model, modeling_table)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {exc}") from exc

    scored = scored.fillna(0)
    scored["prediction"] = np.where(scored["churn_probability"] >= 0.5, "Churn", "No Churn")

    results = [
        {
            "customer_id": _serialize_customer_id(row["customer_id"]),
            "churn_probability": float(row["churn_probability"]),
            "prediction": row["prediction"],
            "segment": str(row.get("customer_segment", "Unknown")),
        }
        for _, row in scored.iterrows()
    ]

    segment_counts = scored["customer_segment"].value_counts().to_dict()

    churn_rate = round(
    (scored["prediction"] == "Churn").mean() * 100,
    2
)
    explanations = []
    for _, row in scored.head(10).iterrows():
        top_drivers = []

        if row.get("complaint_intensity", 0) > 0.5:
            top_drivers.append("High complaint intensity")

        if row.get("recharge_gap_risk", 0) == 1:
            top_drivers.append("Recharge gap risk")

        if row.get("network_complaint_risk", 0) == 1:
            top_drivers.append("Network complaint risk")

        if row.get("data_usage_actual_gb", 0) < 5:
            top_drivers.append("Low data usage")

        if row.get("voice_minutes_30d", 0) < 40:
            top_drivers.append("Low voice usage")

        if not top_drivers:
            top_drivers.append("Stable engagement profile")

        explanations.append(
            {
                "customer_id": _serialize_customer_id(row["customer_id"]),
                "top_drivers": top_drivers,
            }
        )

    global LATEST_ANALYSIS

    LATEST_ANALYSIS = {
        "segment_counts": segment_counts,
        "total_customers": len(scored),
        "churn_rate": churn_rate,
        "results": results,
        "explanations": explanations,
    }

    return {
        "results": results,
        "summary": {
            "total_customers": len(scored),
            "churn_rate": churn_rate,
            "segment_counts": segment_counts,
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
                lines = [f.readline() for _ in range(6)]
            return {"csv_text": "".join(lines)}
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"Error reading sample data: {exc}") from exc
    return {"csv_text": ""}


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
        "churn": [0],
        "split": ["test"],
        "has_international_plan": [1 if international_plan == "Yes" else 0],
        "has_voice_mail_plan": [1 if voice_mail_plan == "Yes" else 0],
        "total_minutes": [total_day_minutes + 200.0 + 200.0 + 10.0],
        "total_calls": [total_day_calls + 100 + 100 + 3],
        "total_charges": [round(total_day_minutes * 0.17 + 17.0 + 9.0 + 2.7, 2)],
        "avg_charge_per_minute": [0.09],
        "support_call_rate": [round(customer_service_calls / max(1, total_day_calls + 100 + 100 + 3), 4)],
        "high_service_calls": [1 if customer_service_calls >= 4 else 0],
        "usage_intensity": ["medium_usage"],
        "customer_value_segment": ["medium_value"],
        "rule_based_churn_risk_score": [10],
        "rule_based_churn_risk_level": ["low"],
    }
    df = pd.DataFrame(data)

    model_path = MODELS_DIR / "best_churn_model.joblib"
    if not model_path.exists():
        raise HTTPException(
            status_code=500,
            detail="Model not trained. Run: python -m telecom_churn.pipeline",
        )

    try:
        model = joblib.load(model_path)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Unable to load model: {exc}") from exc

    try:
        modeling_table = build_modeling_table({"full_customers": df})
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Unable to build modeling table: {exc}") from exc

    try:
        scored = score_and_segment(model, modeling_table)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {exc}") from exc

    scored = scored.fillna(0)
    scored["prediction"] = np.where(scored["churn_probability"] >= 0.5, "Churn", "No Churn")
    row = scored.iloc[0]

    top_drivers = []
    if row.get("complaint_intensity", 0) > 0.5:
        top_drivers.append("High complaint intensity")
    if row.get("recharge_gap_risk", 0) == 1:
        top_drivers.append("Recharge gap risk")
    if row.get("network_complaint_risk", 0) == 1:
        top_drivers.append("Network complaint risk")
    if row.get("data_usage_actual_gb", 0) < 5:
        top_drivers.append("Low data usage")
    if row.get("voice_minutes_30d", 0) < 40:
        top_drivers.append("Low voice usage")
    if not top_drivers:
        top_drivers.append("Stable engagement profile")

    return {
        "customer_id": _serialize_customer_id(row["customer_id"]),
        "churn_probability": float(row["churn_probability"]),
        "prediction": row["prediction"],
        "segment": str(row.get("customer_segment", "Unknown")),
        "top_drivers": top_drivers,
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8000)
