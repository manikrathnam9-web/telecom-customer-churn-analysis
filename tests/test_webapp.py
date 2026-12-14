from __future__ import annotations

import io
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from webapp import app

PROJECT_ROOT = Path(__file__).resolve().parents[1]
client = TestClient(app)


def test_health_endpoint():
    res = client.get("/health")
    assert res.status_code == 200
    payload = res.json()
    assert payload["status"] in {"ok", "degraded"}
    assert "model_ready" in payload


def test_static_does_not_expose_workspace():
    assert client.get("/static/src/telecom_churn/config.py").status_code == 404
    assert client.get("/static/.env.example").status_code == 404
    assert client.get("/static/styles.css").status_code == 200
    assert client.get("/static/script.js").status_code == 200


def test_dashboard_and_analytics_endpoints():
    for path in ["/api/dashboard", "/api/model", "/api/explainability", "/api/sql-analytics"]:
        res = client.get(path)
        assert res.status_code == 200, f"{path} failed: {res.text}"

    dash = client.get("/api/dashboard").json()
    assert dash["portfolio_kpis"]["total_customers"] == 3333
    assert dash["portfolio_kpis"]["churned_customers"] == 483
    assert dash["portfolio_kpis"]["churn_rate"] == 14.49

    sql_res = client.get("/api/sql-analytics").json()
    assert len(sql_res["reports"]) == 4
    assert all(r["row_count"] > 0 and len(r["columns"]) > 0 for r in sql_res["reports"])


def test_analyze_external_schema_and_request_isolation():
    sample_path = PROJECT_ROOT / "data" / "raw" / "external" / "test.csv"
    if not sample_path.exists():
        pytest.skip("External dataset not available")
    if not (PROJECT_ROOT / "models" / "best_churn_model.joblib").exists():
        pytest.skip("Trained model not available")

    lines = sample_path.read_text(encoding="utf-8").splitlines()
    csv_a = "\n".join([lines[0], *lines[1:6]])
    csv_b = "\n".join([lines[0], *lines[6:11]])

    res_a = client.post("/api/analyze", data={"csv_text": csv_a})
    res_b = client.post(
        "/api/analyze",
        files={"file": ("batch_b.csv", io.BytesIO(csv_b.encode("utf-8")), "text/csv")},
    )
    assert res_a.status_code == 200, res_a.text
    assert res_b.status_code == 200, res_b.text

    ids_a = {r["customer_id"] for r in res_a.json()["results"]}
    ids_b = {r["customer_id"] for r in res_b.json()["results"]}
    assert len(ids_a) == 5
    assert len(ids_b) == 5
    assert ids_a.isdisjoint(ids_b)

    # Verify /api/dashboard still succeeds after /api/analyze (regression check for UnboundLocalError)
    dash_res = client.get("/api/dashboard")
    assert dash_res.status_code == 200


def test_analyze_invalid_csv_cases():
    assert client.post("/api/analyze", data={"csv_text": "age,monthly_bill\n45,500"}).status_code == 400
    assert client.post("/api/analyze", data={"csv_text": "   "}).status_code == 400
    assert (
        client.post(
            "/api/analyze",
            files={"file": ("bad.txt", io.BytesIO(b"customer_id\n1"), "text/plain")},
        ).status_code
        == 400
    )
    dup_csv = "customer_id,state,account_length,international_plan,voice_mail_plan,customer_service_calls,total_day_minutes,total_day_calls\n1,NY,50,No,No,1,100,80\n1,CA,60,Yes,No,2,120,90"
    assert client.post("/api/analyze", data={"csv_text": dup_csv}).status_code == 400


def test_predict_customer_endpoint():
    if not (PROJECT_ROOT / "models" / "best_churn_model.joblib").exists():
        pytest.skip("Trained model not available")
    res = client.post(
        "/api/predict_customer",
        data={
            "customer_id": "CUST_TEST_1",
            "state": "NY",
            "account_length": "45",
            "international_plan": "Yes",
            "voice_mail_plan": "No",
            "customer_service_calls": "5",
            "total_day_minutes": "290",
            "total_day_calls": "110",
        },
    )
    assert res.status_code == 200, res.text
    payload = res.json()
    assert payload["customer_id"] == "CUST_TEST_1"
    assert 0.0 <= payload["churn_probability"] <= 1.0
    assert len(payload["top_drivers"]) > 0


def test_analyze_revenue_valid_missing_and_zero():
    if not (PROJECT_ROOT / "models" / "best_churn_model.joblib").exists():
        pytest.skip("Trained model not available")

    # 1. Valid revenue via total_charges & component charges
    csv_valid = (
        "customer_id,state,account_length,international_plan,voice_mail_plan,customer_service_calls,total_day_minutes,total_day_calls,total_day_charge,total_eve_charge\n"
        "REV_1,NY,60,Yes,No,4,280.0,110,47.60,18.00\n"
    )
    res_valid = client.post("/api/analyze", data={"csv_text": csv_valid})
    assert res_valid.status_code == 200
    body_valid = res_valid.json()
    row_valid = body_valid["results"][0]
    assert row_valid["monthly_revenue"] == 65.6
    assert row_valid["revenue_at_risk"] == round(65.6 * row_valid["churn_probability"], 2)
    assert row_valid["revenue_status"] == "provided"
    assert body_valid["summary"]["revenue_data_available"] is True

    # 2. Valid revenue via monthly_bill column
    csv_bill = (
        "customer_id,state,account_length,international_plan,voice_mail_plan,customer_service_calls,total_day_minutes,total_day_calls,monthly_bill\n"
        "REV_2,KS,100,No,Yes,1,200.0,100,80.00\n"
    )
    res_bill = client.post("/api/analyze", data={"csv_text": csv_bill})
    assert res_bill.status_code == 200
    assert res_bill.json()["results"][0]["monthly_revenue"] == 80.0

    # 3. Missing revenue columns -> transparent 0.0 + missing status
    csv_missing = (
        "customer_id,state,account_length,international_plan,voice_mail_plan,customer_service_calls,total_day_minutes,total_day_calls\n"
        "REV_3,CA,90,No,No,2,180.0,95\n"
    )
    res_missing = client.post("/api/analyze", data={"csv_text": csv_missing})
    assert res_missing.status_code == 200
    body_missing = res_missing.json()
    assert body_missing["results"][0]["monthly_revenue"] == 0.0
    assert body_missing["results"][0]["revenue_at_risk"] == 0.0
    assert body_missing["results"][0]["revenue_status"] == "missing"
    assert body_missing["summary"]["revenue_data_available"] is False

    # 4. Explicit zero revenue -> 0.0 + zero status
    csv_zero = (
        "customer_id,state,account_length,international_plan,voice_mail_plan,customer_service_calls,total_day_minutes,total_day_calls,total_charges\n"
        "REV_4,TX,50,No,No,1,150.0,80,0.0\n"
    )
    res_zero = client.post("/api/analyze", data={"csv_text": csv_zero})
    assert res_zero.status_code == 200
    body_zero = res_zero.json()
    assert body_zero["results"][0]["monthly_revenue"] == 0.0
    assert body_zero["results"][0]["revenue_at_risk"] == 0.0
    assert body_zero["results"][0]["revenue_status"] == "zero"
    assert body_zero["summary"]["revenue_data_available"] is True
