# PowerPoint Presentation Content With Speaker Notes

    ## Slide 1: Telecom Customer Churn Prediction
    Speaker notes: This project predicts customer churn and translates predictions into retention actions.

    ## Slide 2: Business Problem
    Speaker notes: Churn reduces recurring revenue, increases acquisition pressure, and weakens customer lifetime value.

    ## Slide 3: Data Foundation
    Speaker notes: We use customer profile, usage, call, recharge, complaint, and payment behavior features.

    ## Slide 4: SQL Analytics
    Speaker notes: SQL scripts analyze call duration, recharge frequency, complaint status, and aggregated usage.

    ## Slide 5: EDA Findings
    Speaker notes: Churn is concentrated among customers with lower tenure, weak network quality, complaints, and recharge inactivity.

    ## Slide 6: Machine Learning Models
    Speaker notes: Logistic Regression, Random Forest, Gradient Boosting, and XGBoost when available were compared with cross-validation.

    ## Slide 7: Best Model Performance
    Speaker notes: Best model is Random Forest with ROC-AUC 0.933, recall 0.863, and F1 0.916.

    ## Slide 8: Explainability
    Speaker notes: SHAP and ELI5-style permutation importance identify the highest-impact churn drivers.

    ## Slide 9: Customer Segments
    Speaker notes: Customers are classified as Loyal, At Risk, or Dormant to align actions with business reality.

    ## Slide 10: Retention Strategy
    Speaker notes: Match save offers to root causes: service recovery, recharge nudges, bill protection, onboarding, and win-back.

    ## Slide 11: Deployment Readiness
    Speaker notes: The trained model is saved with Joblib and outputs a scored customer file for CRM or BI activation.

    ## Slide 12: Next Steps
    Speaker notes: Connect to live billing and network data, monitor drift, and A/B test retention offers.
