# Telecom Customer Churn Analysis

End-to-end churn prediction project for the telecom industry using SQL analytics, machine learning, SHAP explainability, ELI5-style feature importance, customer segmentation, and executive reporting.

## 🛠 Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- SQL (SQLite)
- Matplotlib
- Joblib
- Jupyter Notebook
- SHAP (optional)
- ELI5 (optional)
- XGBoost (optional)
- VS Code
- Git & GitHub

The current project run uses the provided dataset copied into `data/raw/external/`:

- `full_customers.csv`
- `train.csv`
- `test.csv`
- `customer_feedback.csv`
- `campaign_uplift.csv`
- `business_costs.csv`

## Deliverables

- `notebooks/Customer_Churn_Analysis.ipynb`
- `sql/*.sql`
- `src/telecom_churn/` reusable Python package
- `models/best_churn_model.joblib`
- `data/processed/segmented_customers.csv`
- `reports/figures/*.png`
- `reports/shap/*.csv`
- `reports/executive_summary.md`
- `reports/presentation_content.md`
- `reports/telecom_churn_report.pptx`

## Project Architecture

```text
                Raw Telecom Dataset
                        │
                        ▼
               Data Cleaning & Validation
                        │
                        ▼
              Feature Engineering (Python)
                        │
                        ▼
                 SQL Data Aggregation
                        │
                        ▼
              Exploratory Data Analysis
                        │
                        ▼
          Machine Learning Model Training
                        │
                        ▼
            Model Evaluation & Comparison
                        │
                        ▼
         Explainability (SHAP / ELI5 Fallback)
                        │
                        ▼
            Customer Segmentation
                        │
                        ▼
        Business Recommendations & Reports
                        │
                        ▼
      Executive Summary + PowerPoint + Model
```
## 📁 Project Structure

```text
telecom-churn-analysis/
│
├── data/
│   ├── raw/
│   │   └── external/
│   └── processed/
│
├── models/
│
├── notebooks/
│   └── Customer_Churn_Analysis.ipynb
│
├── reports/
│
├── sql/
│
├── src/
│   └── telecom_churn/
│
├── README.md
├── requirements.txt
├── .gitignore
├── webapp.py
├── main.py
├── index.html
├── script.js
└── styles.css
```

## Web Dashboard

The FastAPI dashboard at `http://127.0.0.1:8000` includes:

- Live churn prediction from CSV upload or pasted data
- Customer segmentation (Loyal / At Risk / Dormant)
- Model performance metrics loaded from pipeline outputs
- SHAP and ELI5-style feature importance
- SQL analytics summary
- Project visualizations from `reports/figures/`
- Links to trained model and executive reports

## Quick Start

### 1. Install dependencies

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Train the model (first run)

```powershell
$env:PYTHONPATH = "$PWD\src"
python -m telecom_churn.pipeline
```

The pipeline automatically uses `data/raw/external/full_customers.csv` when present. If the external dataset is absent, it falls back to synthetic telecom data for demonstration.

### 3. Launch the web dashboard

```powershell
$env:PYTHONPATH = "$PWD\src"
python webapp.py
```

Open [http://127.0.0.1:8000](http://127.0.0.1:8000) in your browser.

### One-command launch (pipeline + dashboard)

```powershell
$env:PYTHONPATH = "$PWD\src"
python main.py
```

Use `python main.py --train` to force retraining, or `python main.py --no-browser` to skip opening a browser tab.

On Linux/macOS, set `PYTHONPATH=src` instead of the PowerShell syntax above.

## Business Problem

Telecom churn is driven by service quality, price pressure, recharge inactivity, complaints, weak onboarding, and competitor offers. This project predicts churn risk and assigns customers to retention segments:

- **Loyal:** healthy customers suitable for loyalty and upsell.
- **At Risk:** high churn probability customers needing save actions.
- **Dormant:** low-activity customers needing win-back campaigns.

## Modeling

The project compares Logistic Regression, Random Forest, Gradient Boosting, and XGBoost if installed. Evaluation uses the dataset's provided `train` and `test` split when available, plus cross-validation on the training fold. Campaign response and uplift outcome fields are excluded from churn model training to reduce target leakage, but retained for segmentation and retention strategy.

## 📊 Model Performance

| Metric | Score |
|---------|-------|
| Best Model | Gradient Boosting |
| Accuracy | 99.25% |
| Precision | 100.00% |
| Recall | 94.74% |
| F1 Score | 97.30% |
| ROC-AUC | 99.82% |

### Key Findings

- Achieved **99.25% Accuracy** on the test dataset.
- Achieved **99.82% ROC-AUC**, indicating excellent discrimination between churn and non-churn customers.
- Gradient Boosting outperformed the other machine learning models.
- Customer segmentation identified **Loyal**, **At Risk**, and **Dormant** customers for targeted retention campaigns.
## Explainability

SHAP reports are generated when compatible dependencies are installed. ELI5-style permutation importance is generated using `sklearn.inspection.permutation_importance`, with optional `eli5` import support.

## ATS-Friendly Resume Line

Built an end-to-end telecom churn prediction system using Python, SQL, scikit-learn, SHAP, customer segmentation, and executive BI reporting; achieved high ROC-AUC and exported actionable retention recommendations.


## 📷 Project Results

### Model Comparison

![Model Comparison](reports/figures/06_model_comparison.png)

---

### Confusion Matrix

![Confusion Matrix](reports/figures/07_confusion_matrix.png)

---

### ROC Curve

![ROC Curve](reports/figures/08_roc_curve.png)

---

### SHAP Feature Importance

![SHAP Feature Importance](reports/figures/09_shap_feature_importance.png)

---

### ELI5 Permutation Importance

![ELI5 Feature Importance](reports/figures/10_eli5_permutation_importance.png)
