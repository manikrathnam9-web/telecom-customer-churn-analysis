from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

LOGGER = logging.getLogger(__name__)

EXTERNAL_CORE_COLUMNS = [
    "customer_id",
    "state",
    "account_length",
    "international_plan",
    "voice_mail_plan",
    "customer_service_calls",
    "total_day_minutes",
    "total_day_calls",
]

SYNTHETIC_CORE_COLUMNS = [
    "customer_id",
    "tenure_months",
    "monthly_bill",
    "network_quality_score",
    "complaints_90d",
]


def validate_customer_table(
    df: pd.DataFrame,
    name: str,
    required_columns: list[str] | None = None,
    require_unique_id: bool = True,
) -> pd.DataFrame:
    """Validate non-empty customer table, required columns, and unique customer_id."""
    if df is None or df.empty:
        raise ValueError(f"Dataset '{name}' is empty.")
    if "customer_id" not in df.columns:
        raise ValueError(f"Dataset '{name}' is missing required column 'customer_id'.")
    if df["customer_id"].isna().any():
        raise ValueError(f"Dataset '{name}' contains null 'customer_id' values.")
    if require_unique_id and df["customer_id"].duplicated().any():
        dup_count = int(df["customer_id"].duplicated().sum())
        raise ValueError(
            f"Dataset '{name}' contains {dup_count} duplicate 'customer_id' rows."
        )
    if required_columns:
        missing = [col for col in required_columns if col not in df.columns]
        if missing:
            raise ValueError(
                f"Dataset '{name}' is missing required columns: {', '.join(missing)}"
            )
    return df


def validate_train_test_split(train_df: pd.DataFrame, test_df: pd.DataFrame) -> None:
    """Ensure train and test sets have no overlapping customer IDs."""
    overlap = set(train_df["customer_id"]).intersection(set(test_df["customer_id"]))
    if overlap:
        raise ValueError(
            f"Train/test split leakage detected: {len(overlap)} overlapping customer_id(s)."
        )


def detect_schema(df: pd.DataFrame) -> str:
    """Detect whether a dataframe uses the external telco schema or synthetic schema."""
    external_markers = {
        "account_length",
        "total_day_minutes",
        "total_minutes",
        "total_charges",
        "customer_service_calls",
    }
    if external_markers.intersection(df.columns):
        return "external"
    return "synthetic"


def validate_uploaded_dataframe(df: pd.DataFrame) -> tuple[pd.DataFrame, str]:
    """Validate an uploaded CSV dataframe for inference."""
    validate_customer_table(df, name="uploaded_csv", require_unique_id=True)
    schema = detect_schema(df)
    required = EXTERNAL_CORE_COLUMNS if schema == "external" else SYNTHETIC_CORE_COLUMNS
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(
            f"Uploaded CSV ({schema} schema) is missing required columns: {', '.join(missing)}"
        )
    return df, schema


def load_external_telecom_dataset(input_dir: Path) -> dict[str, pd.DataFrame]:
    """Load and validate the external customer churn, uplift, feedback, and cost dataset."""
    expected_files = {
        "business_costs": "business_costs.csv",
        "campaign_uplift": "campaign_uplift.csv",
        "customer_feedback": "customer_feedback.csv",
        "full_customers": "full_customers.csv",
        "test": "test.csv",
        "train": "train.csv",
    }
    missing = [
        filename
        for filename in expected_files.values()
        if not (input_dir / filename).exists()
    ]
    if missing:
        raise FileNotFoundError(
            f"Missing external dataset files in {input_dir}: {', '.join(missing)}"
        )

    tables = {
        table_name: pd.read_csv(input_dir / filename)
        for table_name, filename in expected_files.items()
    }
    for table_name, frame in tables.items():
        req = EXTERNAL_CORE_COLUMNS if table_name in {"full_customers", "train", "test"} else None
        validate_customer_table(frame, name=table_name, required_columns=req, require_unique_id=True)

    validate_train_test_split(tables["train"], tables["test"])
    LOGGER.info("Loaded and validated external telecom dataset from %s", input_dir)
    return tables


def generate_synthetic_telecom_data(
    output_dir: Path,
    n_customers: int = 4000,
    random_state: int = 42,
) -> dict[str, pd.DataFrame]:
    """Create realistic telecom churn data with transactional tables."""
    rng = np.random.default_rng(random_state)
    output_dir.mkdir(parents=True, exist_ok=True)

    customer_ids = np.arange(100000, 100000 + n_customers)
    tenure = rng.integers(1, 73, n_customers)
    age = rng.integers(18, 75, n_customers)
    plan_type = rng.choice(["Prepaid", "Postpaid"], n_customers, p=[0.66, 0.34])
    contract_type = rng.choice(
        ["Monthly", "Quarterly", "Annual"], n_customers, p=[0.58, 0.25, 0.17]
    )
    region = rng.choice(
        ["Metro", "Urban", "Semi Urban", "Rural"], n_customers, p=[0.24, 0.36, 0.22, 0.18]
    )
    network_type = rng.choice(["4G", "5G"], n_customers, p=[0.72, 0.28])
    monthly_bill = np.round(
        rng.normal(620, 180, n_customers)
        + (plan_type == "Postpaid") * 180
        + (network_type == "5G") * 120,
        2,
    )
    monthly_bill = np.clip(monthly_bill, 149, 1799)
    customer_service_rating = np.clip(
        rng.normal(3.7, 0.9, n_customers)
        - (region == "Rural") * 0.25,
        1,
        5,
    )
    network_quality_score = np.clip(
        rng.normal(7.2, 1.4, n_customers)
        + (network_type == "5G") * 0.55
        - (region == "Rural") * 1.0,
        1,
        10,
    )
    data_usage_gb = np.clip(
        rng.gamma(5.0, 2.4, n_customers)
        + (network_type == "5G") * 7
        - (tenure < 4) * 1.5,
        0.1,
        80,
    )
    avg_call_duration_min = np.clip(rng.normal(4.8, 2.1, n_customers), 0.3, 18)
    dropped_call_rate = np.clip(
        rng.beta(2, 25, n_customers)
        + (network_quality_score < 5) * 0.08
        + (region == "Rural") * 0.03,
        0,
        0.55,
    )
    recharge_frequency_30d = np.where(
        plan_type == "Prepaid",
        rng.poisson(4.2, n_customers),
        rng.poisson(1.1, n_customers),
    )
    recharge_frequency_30d = np.clip(recharge_frequency_30d, 0, 16)
    days_since_last_recharge = np.where(
        plan_type == "Prepaid",
        rng.integers(0, 45, n_customers),
        rng.integers(0, 31, n_customers),
    )
    complaints_90d = rng.poisson(
        np.clip(0.35 + (network_quality_score < 5) * 1.25 + dropped_call_rate * 3.5, 0.05, 5)
    )
    unresolved_complaints = np.array(
        [rng.binomial(max(c, 0), 0.35 + 0.15 * (rating < 3)) for c, rating in zip(complaints_90d, customer_service_rating)]
    )
    payment_delay_days = np.where(
        plan_type == "Postpaid",
        rng.poisson(3.2, n_customers) + (monthly_bill > 900) * rng.poisson(4, n_customers),
        0,
    )
    competitor_offer_flag = rng.binomial(
        1,
        np.clip(0.12 + (monthly_bill > 850) * 0.08 + (network_quality_score < 5.5) * 0.09, 0, 0.45),
    )

    logit = (
        -3.2
        + 1.3 * (tenure < 6)
        + 1.2 * (unresolved_complaints > 0)
        + 1.1 * (days_since_last_recharge > 25)
        + 0.9 * (network_quality_score < 5.5)
        + 0.8 * competitor_offer_flag
        + 0.6 * (recharge_frequency_30d <= 1)
        + 0.5 * (payment_delay_days > 7)
        + 0.35 * (monthly_bill > 950)
        - 0.7 * (contract_type == "Annual")
        - 0.65 * (customer_service_rating >= 4.2)
        - 0.45 * (data_usage_gb > 15)
    )
    churn_probability = 1 / (1 + np.exp(-logit))
    churn = rng.binomial(1, churn_probability)

    customers = pd.DataFrame(
        {
            "customer_id": customer_ids,
            "age": age,
            "region": region,
            "plan_type": plan_type,
            "contract_type": contract_type,
            "network_type": network_type,
            "tenure_months": tenure,
            "monthly_bill": monthly_bill,
            "customer_service_rating": np.round(customer_service_rating, 2),
            "network_quality_score": np.round(network_quality_score, 2),
            "data_usage_gb": np.round(data_usage_gb, 2),
            "avg_call_duration_min": np.round(avg_call_duration_min, 2),
            "dropped_call_rate": np.round(dropped_call_rate, 4),
            "recharge_frequency_30d": recharge_frequency_30d,
            "days_since_last_recharge": days_since_last_recharge,
            "complaints_90d": complaints_90d,
            "unresolved_complaints": unresolved_complaints,
            "payment_delay_days": payment_delay_days,
            "competitor_offer_flag": competitor_offer_flag,
            "churn": churn,
        }
    )

    calls = _generate_calls(customer_ids, avg_call_duration_min, dropped_call_rate, rng)
    recharges = _generate_recharges(customer_ids, recharge_frequency_30d, plan_type, rng)
    complaints = _generate_complaints(customer_ids, complaints_90d, unresolved_complaints, rng)
    usage = _generate_usage(customer_ids, data_usage_gb, avg_call_duration_min, rng)

    tables = {
        "customers": customers,
        "calls": calls,
        "recharges": recharges,
        "complaints": complaints,
        "usage": usage,
    }
    for name, frame in tables.items():
        frame.to_csv(output_dir / f"{name}.csv", index=False)
    LOGGER.info("Generated synthetic telecom data in %s", output_dir)
    return tables


def _generate_calls(customer_ids, avg_duration, dropped_rate, rng):
    rows = []
    for customer_id, duration, drop_rate in zip(customer_ids, avg_duration, dropped_rate):
        count = int(np.clip(rng.poisson(28), 1, 90))
        durations = np.clip(rng.normal(duration, max(duration * 0.45, 0.5), count), 0.1, 60)
        dropped = rng.binomial(1, drop_rate, count)
        for day, call_duration, was_dropped in zip(rng.integers(1, 91, count), durations, dropped):
            rows.append((customer_id, int(day), round(float(call_duration), 2), int(was_dropped)))
    return pd.DataFrame(rows, columns=["customer_id", "day_number", "call_duration_min", "dropped_call"])


def _generate_recharges(customer_ids, frequency, plan_type, rng):
    rows = []
    for customer_id, freq, plan in zip(customer_ids, frequency, plan_type):
        count = int(max(freq, 0))
        if plan == "Postpaid":
            count = max(1, int(rng.poisson(1)))
        for day in rng.integers(1, 31, count):
            amount = rng.choice([99, 149, 199, 249, 299, 399, 599, 799], p=[0.06, 0.1, 0.2, 0.18, 0.18, 0.14, 0.09, 0.05])
            rows.append((customer_id, int(day), float(amount), plan))
    return pd.DataFrame(rows, columns=["customer_id", "day_number", "recharge_amount", "plan_type"])


def _generate_complaints(customer_ids, complaints_90d, unresolved, rng):
    categories = ["Network", "Billing", "Recharge", "Data Speed", "Customer Support"]
    rows = []
    complaint_id = 1
    for customer_id, count, open_count in zip(customer_ids, complaints_90d, unresolved):
        statuses = ["Open"] * int(open_count) + ["Resolved"] * max(int(count - open_count), 0)
        rng.shuffle(statuses)
        for status in statuses:
            rows.append(
                (
                    complaint_id,
                    customer_id,
                    rng.choice(categories, p=[0.35, 0.2, 0.15, 0.2, 0.1]),
                    status,
                    int(rng.integers(1, 91)),
                )
            )
            complaint_id += 1
    return pd.DataFrame(rows, columns=["complaint_id", "customer_id", "category", "status", "day_number"])


def _generate_usage(customer_ids, data_usage_gb, avg_call_duration, rng):
    rows = []
    for customer_id, monthly_data, call_duration in zip(customer_ids, data_usage_gb, avg_call_duration):
        for week in range(1, 5):
            data_week = np.clip(rng.normal(monthly_data / 4, max(monthly_data * 0.08, 0.2)), 0, None)
            sms_count = int(np.clip(rng.poisson(12), 0, 150))
            voice_min = np.clip(rng.normal(call_duration * 18, max(call_duration * 2, 3)), 0, None)
            rows.append((customer_id, week, round(float(data_week), 2), sms_count, round(float(voice_min), 2)))
    return pd.DataFrame(rows, columns=["customer_id", "week_number", "data_usage_gb", "sms_count", "voice_minutes"])
