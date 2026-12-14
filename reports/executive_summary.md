# Executive Summary: Telecom Customer Churn Analysis

## Model Outcome

The best model is **Random Forest** with test ROC-AUC of **0.933**, accuracy of **0.978**, recall of **0.863**, and F1 score of **0.916**.

## Customer Portfolio

Segment counts:

- Loyal: 1906
- At Risk: 450
- Dormant: 977

## Key Churn Drivers

Top drivers from SHAP: num__total_charges, num__customer_service_calls, num__high_service_calls, num__support_call_rate, num__has_international_plan, num__total_day_minutes, num__total_minutes, cat__international_plan_Yes

## Business Insights

1. Customers with unresolved complaints and low network quality show materially higher churn risk.
2. Usage, charges, and customer value segment separate high-risk customers strongly in this dataset.
3. Short-tenure customers need onboarding journeys in the first 90 to 180 days.
4. High service-call volume is a practical complaint proxy and should feed service recovery workflows.
5. Dormant and high-risk customers need separate win-back and save treatments.

## Retention Recommendations

- Create a service recovery queue for customers with open complaints and high churn score.
- Use campaign uplift and offer-cost data to avoid spending retention budget on customers unlikely to respond.
- Use bill shock alerts and right-plan recommendations for high bill pressure customers.
- Launch early-life onboarding for customers with tenure under six months.
- Route dormant customers to win-back campaigns with targeted offers.
