from __future__ import annotations

import numpy as np
import pandas as pd

from telecom_churn.features import LEAKAGE_AND_ID_COLUMNS


def score_and_segment(
    model,
    model_df: pd.DataFrame,
    threshold: float = 0.5,
) -> pd.DataFrame:
    """Create churn risk scores, risk categories, non-overlapping segments, and actions."""
    if hasattr(model, "feature_names_in_"):
        X = model_df.reindex(columns=model.feature_names_in_, fill_value=0)
    else:
        X = model_df.drop(columns=["churn", *LEAKAGE_AND_ID_COLUMNS, "_revenue_provided"], errors="ignore")

    scored = model_df.copy()
    scored["churn_probability"] = model.predict_proba(X)[:, 1]
    scored["churn_risk_score"] = (scored["churn_probability"] * 100).round(1)
    scored["predicted_churn"] = (scored["churn_probability"] >= threshold).astype(int)
    scored["risk_category"] = np.select(
        [
            scored["churn_probability"] >= 0.60,
            scored["churn_probability"] >= 0.30,
        ],
        ["High", "Medium"],
        default="Low",
    )

    # Resolve revenue and engagement columns across external & synthetic schemas
    if "total_charges" in scored.columns:
        scored["monthly_revenue"] = pd.to_numeric(scored["total_charges"], errors="coerce").fillna(0.0).clip(lower=0.0)
    elif "monthly_revenue" in scored.columns:
        scored["monthly_revenue"] = pd.to_numeric(scored["monthly_revenue"], errors="coerce").fillna(0.0).clip(lower=0.0)
    else:
        scored["monthly_revenue"] = pd.to_numeric(scored.get("monthly_bill", 0.0), errors="coerce").fillna(0.0).clip(lower=0.0)

    if "_revenue_provided" in scored.columns:
        rev_provided = scored["_revenue_provided"].astype(bool)
    else:
        rev_provided = pd.Series(
            any(c in scored.columns for c in ["total_charges", "monthly_revenue", "monthly_bill"]),
            index=scored.index,
        )

    scored["revenue_status"] = np.where(
        ~rev_provided,
        "missing",
        np.where(scored["monthly_revenue"] == 0.0, "zero", "provided"),
    )
    scored["monthly_bill"] = scored["monthly_revenue"]
    scored["revenue_at_risk"] = (scored["monthly_revenue"] * scored["churn_probability"]).round(2)

    # Mutually exclusive segmentation:
    # 1. At Risk: predicted high churn probability (>= threshold)
    # 2. Dormant: not At Risk, but low usage / inactive
    # 3. Loyal: active and low churn probability
    at_risk_condition = scored["churn_probability"] >= threshold
    if "days_since_last_recharge" in scored.columns:
        dormant_condition = (~at_risk_condition) & (
            (scored["days_since_last_recharge"] > 30)
            | (
                (scored.get("data_usage_actual_gb", pd.Series(10, index=scored.index)) < 2.5)
                & (scored.get("voice_minutes_30d", pd.Series(100, index=scored.index)) < 40)
            )
        )
    else:
        usage_series = scored.get("usage_intensity", pd.Series("medium_usage", index=scored.index))
        total_min = pd.to_numeric(scored.get("total_minutes", 500), errors="coerce").fillna(500)
        dormant_condition = (~at_risk_condition) & (
            usage_series.eq("low_usage") | (total_min < 400)
        )

    scored["customer_segment"] = np.select(
        [at_risk_condition, dormant_condition],
        ["At Risk", "Dormant"],
        default="Loyal",
    )

    service_col = (
        scored["customer_service_calls"]
        if "customer_service_calls" in scored.columns
        else scored.get("open_complaints_actual", pd.Series(0, index=scored.index))
    )
    service_calls = pd.to_numeric(service_col, errors="coerce").fillna(0)
    intl_col = (
        scored["has_international_plan"]
        if "has_international_plan" in scored.columns
        else pd.Series(0, index=scored.index)
    )
    intl_plan = pd.to_numeric(intl_col, errors="coerce").fillna(0)
    bill_q75 = float(scored["monthly_revenue"].quantile(0.75)) if len(scored) > 1 else 65.0

    scored["recommended_action"] = np.select(
        [
            scored["customer_segment"].eq("At Risk") & (service_calls >= 4),
            scored["customer_segment"].eq("At Risk") & (intl_plan == 1),
            scored["customer_segment"].eq("At Risk") & (scored["monthly_revenue"] >= bill_q75),
            scored["customer_segment"].eq("At Risk"),
            scored["customer_segment"].eq("Dormant"),
        ],
        [
            "Priority service recovery callback and complaint resolution",
            "Review international plan pricing and offer tailored roaming bundle",
            "Proactive bill-protection review and loyalty discount offer",
            "Targeted retention outreach with personalized plan check-in",
            "Win-back re-engagement campaign with usage incentive",
        ],
        default="Loyalty recognition and value-added cross-sell",
    )
    return scored.sort_values("churn_risk_score", ascending=False)
