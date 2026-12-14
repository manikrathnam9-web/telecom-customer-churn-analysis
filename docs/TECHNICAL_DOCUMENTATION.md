# Technical Documentation: Telecom Customer Churn Analysis

## 1. Data Dictionary

### External Dataset (`data/raw/external/full_customers.csv`, 3,333 rows)
| Column | Type | Description | Leakage Status |
|---|---|---|---|
| `customer_id` | int | Unique customer identifier | ID (excluded from ML) |
| `state` | str | US state code | Safe |
| `account_length` | int | Customer tenure in months | Safe |
| `area_code` | int | Area code | Safe |
| `international_plan` | str | Yes/No international calling plan | Safe |
| `voice_mail_plan` | str | Yes/No voicemail plan | Safe |
| `number_vmail_messages` | int | Voicemail message count | Safe |
| `total_day_minutes` / `calls` / `charge` | float/int | Daytime usage & charges | Safe |
| `total_eve_minutes` / `calls` / `charge` | float/int | Evening usage & charges | Safe |
| `total_night_minutes` / `calls` / `charge` | float/int | Nighttime usage & charges | Safe |
| `total_intl_minutes` / `calls` / `charge` | float/int | International usage & charges | Safe |
| `customer_service_calls` | int | Support calls placed | Safe |
| `churn` | int | Target variable (1 = Churned, 0 = Retained) | Target |
| `split` | str | `train` (2,666) / `test` (667) | Split indicator |
| `rule_based_churn_risk_score` / `level` | float/str | Pre-computed risk heuristic | **Excluded (Leakage risk)** |

### Excluded Post-Outcome Tables (Not Used for ML Training)
- `customer_feedback.csv`: `feedback_category` (`churn_intent` = 100% churn, `service_quality` = 0% churn) and `sentiment` (`positive` = 0% churn) were generated post-outcome and caused artificial 99.25% accuracy.
- `business_costs.csv` & `campaign_uplift.csv`: Post-prediction campaign targeting, CLV, and retention cost fields.

---

## 2. Feature Engineering Dictionary (35 Model Features)

| Feature | Source / Calculation | Leakage Assessment |
|---|---|---|
| `has_international_plan` | Binary encoding of `international_plan == Yes` | Safe |
| `has_voice_mail_plan` | Binary encoding of `voice_mail_plan == Yes` | Safe |
| `total_minutes` | Sum of day, eve, night, intl minutes | Safe |
| `total_calls` | Sum of day, eve, night, intl calls | Safe |
| `total_charges` | Sum of day, eve, night, intl charges | Safe |
| `avg_charge_per_minute` | `total_charges / clip(total_minutes, 1)` | Safe |
| `avg_call_duration_min` | `total_minutes / clip(total_calls, 1)` | Safe |
| `support_call_rate` | `customer_service_calls / clip(total_calls, 1)` | Safe |
| `high_service_calls` | `1` if `customer_service_calls >= 4` else `0` | Safe |
| `complaint_intensity` | `customer_service_calls / clip(account_length, 1)` | Safe |
| `usage_value_ratio` | `total_minutes / clip(total_charges, 1)` | Safe |
| `bill_pressure` | `log1p(total_charges) / log1p(account_length + 1)` | Safe |
| `day_minutes_share` | `total_day_minutes / clip(total_minutes, 1)` | Safe |
| `intl_charge_share` | `total_intl_charge / clip(total_charges, 1)` | Safe |
| `usage_intensity` | Categorized `low_usage`, `medium_usage`, `high_usage` | Safe |
| `customer_value_segment` | Categorized `low_value`, `medium_value`, `high_value` | Safe |

---

## 3. Model Evaluation Report

### Methodology
- **Split Strategy**: Stratified train (2,132) / validation (534) / held-out test (667). Model selection and threshold optimization (`0.4589`) were performed strictly on the validation set.
- **Preprocessing**: Independent `ColumnTransformer` (`SimpleImputer` + `StandardScaler` for numeric; `SimpleImputer` + `OneHotEncoder(handle_unknown="ignore")` for categorical) fitted inside each pipeline.
- **Imbalance Handling**: Class rate is 14.55% train / 14.24% test. `class_weight="balanced"` / `balanced_subsample` and `scale_pos_weight` were applied.

### Held-Out Test Results (Leakage-Free)
| Model | Val ROC-AUC | Test Accuracy | Test Precision | Test Recall | Test F1 | Test ROC-AUC | Test PR-AUC | Brier Score |
|---|---|---|---|---|---|---|---|---|
| **Random Forest** | **0.8731** | **97.75%** | **97.62%** | **86.32%** | **91.62%** | **93.30%** | **90.84%** | **0.0371** |
| XGBoost | 0.8712 | 97.75% | 97.62% | 86.32% | 91.62% | 93.34% | 90.88% | 0.0280 |
| Gradient Boosting | 0.8679 | 97.90% | 100.00% | 85.26% | 92.05% | 92.86% | 90.67% | 0.0189 |
| Logistic Regression | 0.8156 | 87.71% | 55.12% | 73.68% | 63.06% | 87.46% | 60.64% | 0.1287 |

> **Historical Comparison**: The pre-audit model reported 99.25% accuracy and 99.82% ROC-AUC due to target leakage from `customer_feedback.csv` (`feedback_category`, `sentiment`). Removing leakage yields honest generalization metrics.

### Business Implications of Errors
- **Confusion Matrix (Random Forest @ 0.4589)**: `TN=570, FP=2, FN=13, TP=82`.
- **False Positives (2)**: Unnecessary retention outreach cost (low financial impact).
- **False Negatives (13)**: Missed churners resulting in lost recurring monthly revenue; threshold tuning (`0.4589`) balances precision and recall.

---

## 4. SQL Analytics Schema & Queries
SQLite database (`data/interim/telecom_churn.sqlite`) stores `full_customers`, `business_costs`, `campaign_uplift`, `customer_feedback`, `train`, and `test`.
- `sql/01_call_duration_analysis.sql`: Customer-level call minutes, call counts, and average minutes per call.
- `sql/02_recharge_frequency_analysis.sql`: Revenue, CLV, retention cost, and value segments.
- `sql/03_complaint_analysis.sql`: Service call frequency, support call rate, and feedback sentiment join.
- `sql/04_customer_usage_aggregation.sql`: State/plan/segment-level usage and churn rate aggregation.

---

## 5. API Endpoints
- `GET /health` & `GET /api/health` — Service & model readiness probe.
- `GET /api/dashboard` — Portfolio KPIs, model comparison, segmentation leaderboard, figures.
- `GET /api/model` — Full `model_metadata.json` and candidate model metrics.
- `GET /api/explainability` — Top SHAP (`mean_abs_shap`) and permutation importance factors.
- `GET /api/sql-analytics` — Row counts, schemas, and previews of the 4 SQL reports.
- `POST /api/analyze` — Isolated CSV file or CSV text scoring, segmentation, and per-customer SHAP drivers.
- `POST /api/predict_customer` — Single-customer scoring form endpoint with SHAP drivers.

---

## 6. Testing Report
- Suite: `pytest -v` (`tests/test_pipeline_smoke.py`, `tests/test_webapp.py`)
- **Total**: 12 | **Passed**: 12 | **Failed**: 0 | **Skipped**: 0
- Verified: schema validation, duplicate ID rejection, train/test split disjointness, leakage-free modeling table, synthetic training + SHAP non-zero importance + segmentation, SQL-vs-Pandas parity, `/health`, `/static` workspace isolation, `/api/dashboard` regression, `/api/analyze` request isolation, invalid CSV rejection, and `/api/predict_customer`.
