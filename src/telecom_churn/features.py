from __future__ import annotations

import numpy as np
import pandas as pd

# Columns that must NEVER enter ML training or inference due to target leakage,
# post-outcome information, or artificial rule-based proxies.
LEAKAGE_AND_ID_COLUMNS = [
    "customer_id",
    "split",
    "rule_based_churn_risk_score",
    "rule_based_churn_risk_level",
    "feedback_text",
    "feedback_category",
    "sentiment",
    "estimated_remaining_months",
    "estimated_clv",
    "offer_type",
    "retention_cost",
    "expected_loss_if_churn",
    "net_gain_if_retained",
    "treatment_group",
    "campaign_channel",
    "contacted",
    "responded",
    "original_churn",
    "churn_after_campaign",
    "uplift_label",
    "campaign_offer_type",
]


def build_modeling_table(tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Build a leakage-free customer-level modeling table."""
    if "full_customers" in tables:
        return _build_external_modeling_table(tables)

    customers = tables["customers"].copy()

    calls_raw = tables.get("calls", pd.DataFrame())
    if not calls_raw.empty:
        calls = calls_raw.groupby("customer_id").agg(
            total_call_minutes=("call_duration_min", "sum"),
            call_count_90d=("call_duration_min", "size"),
            avg_actual_call_duration=("call_duration_min", "mean"),
            dropped_calls_90d=("dropped_call", "sum"),
        )
        calls["actual_dropped_call_rate"] = calls["dropped_calls_90d"] / calls["call_count_90d"].clip(lower=1)
        model_df = customers.merge(calls, on="customer_id", how="left")
    else:
        model_df = customers.copy()
        model_df["total_call_minutes"] = model_df.get("avg_call_duration_min", 0) * 28
        model_df["call_count_90d"] = 28
        model_df["avg_actual_call_duration"] = model_df.get("avg_call_duration_min", 0)
        model_df["dropped_calls_90d"] = 0
        model_df["actual_dropped_call_rate"] = model_df.get("dropped_call_rate", 0)

    recharges_raw = tables.get("recharges", pd.DataFrame())
    if not recharges_raw.empty:
        recharges = recharges_raw.groupby("customer_id").agg(
            total_recharge_amount_30d=("recharge_amount", "sum"),
            recharge_count_actual_30d=("recharge_amount", "size"),
            avg_recharge_amount=("recharge_amount", "mean"),
        )
        model_df = model_df.merge(recharges, on="customer_id", how="left")
    else:
        model_df["total_recharge_amount_30d"] = model_df.get("monthly_bill", 0)
        model_df["recharge_count_actual_30d"] = model_df.get("recharge_frequency_30d", 1)
        model_df["avg_recharge_amount"] = model_df["total_recharge_amount_30d"] / model_df[
            "recharge_count_actual_30d"
        ].clip(lower=1)

    complaints_raw = tables.get("complaints", pd.DataFrame())
    if not complaints_raw.empty:
        complaints = complaints_raw.groupby("customer_id").agg(
            complaint_count_actual_90d=("complaint_id", "size"),
            open_complaints_actual=("status", lambda s: (s == "Open").sum()),
        )
        model_df = model_df.merge(complaints, on="customer_id", how="left")
    else:
        model_df["complaint_count_actual_90d"] = model_df.get("complaints_90d", 0)
        model_df["open_complaints_actual"] = model_df.get("unresolved_complaints", 0)

    usage_raw = tables.get("usage", pd.DataFrame())
    if not usage_raw.empty:
        usage = usage_raw.groupby("customer_id").agg(
            data_usage_actual_gb=("data_usage_gb", "sum"),
            sms_count_30d=("sms_count", "sum"),
            voice_minutes_30d=("voice_minutes", "sum"),
        )
        model_df = model_df.merge(usage, on="customer_id", how="left")
    else:
        model_df["data_usage_actual_gb"] = model_df.get("data_usage_gb", 0)
        model_df["sms_count_30d"] = 0
        model_df["voice_minutes_30d"] = model_df.get("total_call_minutes", 0)

    numeric_cols = model_df.select_dtypes(include=["number", "bool"]).columns
    model_df[numeric_cols] = model_df[numeric_cols].fillna(0)

    model_df["arpu_proxy"] = model_df["monthly_bill"] + model_df["total_recharge_amount_30d"] * 0.2
    model_df["complaint_intensity"] = model_df["open_complaints_actual"] / model_df["tenure_months"].clip(lower=1)
    model_df["usage_value_ratio"] = model_df["data_usage_actual_gb"] / model_df["monthly_bill"].clip(lower=1)
    model_df["recharge_gap_risk"] = (model_df["days_since_last_recharge"] > 25).astype(int)
    model_df["low_engagement_flag"] = (
        (model_df["data_usage_actual_gb"] < 5.0) & (model_df["voice_minutes_30d"] < 100.0)
    ).astype(int)
    model_df["network_complaint_risk"] = (
        (model_df["network_quality_score"] < 5.5) | (model_df["actual_dropped_call_rate"] > 0.15)
    ).astype(int)
    model_df["bill_pressure"] = np.log1p(model_df["monthly_bill"]) / np.log1p(model_df["tenure_months"] + 1)
    return model_df


def _build_external_modeling_table(tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Build a strictly leakage-free modeling table from the external telecom dataset.

    Note:
    - customer_feedback.csv is excluded (contains post-outcome feedback_category/sentiment/complaint_intensity).
    - business_costs.csv & campaign_uplift.csv are excluded from ML features (post-outcome/campaign data).
    - rule_based_churn_risk_score & rule_based_churn_risk_level are dropped without deriving proxies from them.
    """
    model_df = tables["full_customers"].copy()

    # Fill missing aggregate columns safely if an uploaded CSV only has raw call columns
    if "total_minutes" not in model_df.columns:
        minute_cols = [c for c in ["total_day_minutes", "total_eve_minutes", "total_night_minutes", "total_intl_minutes"] if c in model_df.columns]
        model_df["total_minutes"] = model_df[minute_cols].sum(axis=1) if minute_cols else 0.0
    if "total_calls" not in model_df.columns:
        call_cols = [c for c in ["total_day_calls", "total_eve_calls", "total_night_calls", "total_intl_calls"] if c in model_df.columns]
        model_df["total_calls"] = model_df[call_cols].sum(axis=1) if call_cols else 0

    # Resolve revenue/charges strictly from actual provided columns (never fabricate)
    charge_cols = [
        c for c in ["total_day_charge", "total_eve_charge", "total_night_charge", "total_intl_charge"]
        if c in model_df.columns
    ]
    if "total_charges" in model_df.columns:
        raw_rev = pd.to_numeric(model_df["total_charges"], errors="coerce")
        model_df["_revenue_provided"] = raw_rev.notna()
        model_df["total_charges"] = raw_rev.fillna(0.0)
    elif charge_cols:
        raw_rev = model_df[charge_cols].apply(pd.to_numeric, errors="coerce").sum(axis=1, min_count=1)
        model_df["_revenue_provided"] = raw_rev.notna()
        model_df["total_charges"] = raw_rev.fillna(0.0)
    elif "monthly_revenue" in model_df.columns:
        raw_rev = pd.to_numeric(model_df["monthly_revenue"], errors="coerce")
        model_df["_revenue_provided"] = raw_rev.notna()
        model_df["total_charges"] = raw_rev.fillna(0.0)
    elif "monthly_bill" in model_df.columns:
        raw_rev = pd.to_numeric(model_df["monthly_bill"], errors="coerce")
        model_df["_revenue_provided"] = raw_rev.notna()
        model_df["total_charges"] = raw_rev.fillna(0.0)
    else:
        model_df["_revenue_provided"] = False
        model_df["total_charges"] = 0.0

    for col, default in [
        ("area_code", 415),
        ("number_vmail_messages", 0),
        ("total_day_charge", 0.0),
        ("total_eve_minutes", 0.0),
        ("total_eve_calls", 0),
        ("total_eve_charge", 0.0),
        ("total_night_minutes", 0.0),
        ("total_night_calls", 0),
        ("total_night_charge", 0.0),
        ("total_intl_minutes", 0.0),
        ("total_intl_calls", 0),
        ("total_intl_charge", 0.0),
    ]:
        if col not in model_df.columns:
            model_df[col] = default

    if "churn" in model_df.columns:
        model_df["churn"] = pd.to_numeric(model_df["churn"], errors="coerce").fillna(0).astype(int)

    # Clean, non-leaked derived features available at prediction time
    model_df["has_international_plan"] = (
        model_df["international_plan"].astype(str).str.strip().str.lower().isin(["yes", "1", "true"]).astype(int)
    )
    model_df["has_voice_mail_plan"] = (
        model_df["voice_mail_plan"].astype(str).str.strip().str.lower().isin(["yes", "1", "true"]).astype(int)
    )
    model_df["avg_charge_per_minute"] = (
        model_df["total_charges"] / model_df["total_minutes"].clip(lower=1)
    )
    model_df["avg_call_duration_min"] = (
        model_df["total_minutes"] / model_df["total_calls"].clip(lower=1)
    )
    model_df["support_call_rate"] = (
        model_df["customer_service_calls"] / model_df["total_calls"].clip(lower=1)
    )
    model_df["high_service_calls"] = (model_df["customer_service_calls"] >= 4).astype(int)
    model_df["complaint_intensity"] = (
        model_df["customer_service_calls"] / model_df["account_length"].clip(lower=1)
    )
    model_df["usage_value_ratio"] = (
        model_df["total_minutes"] / model_df["total_charges"].clip(lower=1)
    )
    model_df["bill_pressure"] = np.log1p(model_df["total_charges"].clip(lower=0)) / np.log1p(
        model_df["account_length"].clip(lower=0) + 1
    )
    model_df["day_minutes_share"] = (
        model_df["total_day_minutes"] / model_df["total_minutes"].clip(lower=1)
    )
    model_df["intl_charge_share"] = (
        model_df["total_intl_charge"] / model_df["total_charges"].clip(lower=1)
    )

    if "usage_intensity" not in model_df.columns:
        model_df["usage_intensity"] = np.select(
            [model_df["total_minutes"] < 450, model_df["total_minutes"] > 650],
            ["low_usage", "high_usage"],
            default="medium_usage",
        )
    if "customer_value_segment" not in model_df.columns:
        model_df["customer_value_segment"] = np.select(
            [model_df["total_charges"] >= 65, model_df["total_charges"] >= 45],
            ["high_value", "medium_value"],
            default="low_value",
        )

    # Drop all confirmed leakage columns
    model_df = model_df.drop(
        columns=["rule_based_churn_risk_score", "rule_based_churn_risk_level"],
        errors="ignore",
    )

    numeric_columns = model_df.select_dtypes(include=["number", "bool"]).columns
    categorical_columns = model_df.columns.difference(numeric_columns)
    model_df[numeric_columns] = model_df[numeric_columns].fillna(0)
    model_df[categorical_columns] = model_df[categorical_columns].fillna("unknown")
    return model_df