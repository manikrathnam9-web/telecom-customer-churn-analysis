SELECT
    f.customer_id,
    f.state,
    f.customer_service_calls,
    f.high_service_calls,
    ROUND(f.support_call_rate, 4) AS support_call_rate,
    cf.feedback_category,
    cf.sentiment,
    cf.complaint_intensity,
    f.rule_based_churn_risk_level,
    f.churn
FROM full_customers f
LEFT JOIN customer_feedback cf
    ON f.customer_id = cf.customer_id
ORDER BY f.customer_service_calls DESC, cf.complaint_intensity DESC;
