SELECT
    state,
    area_code,
    international_plan,
    voice_mail_plan,
    usage_intensity,
    customer_value_segment,
    COUNT(*) AS customers,
    ROUND(AVG(total_minutes), 2) AS avg_total_minutes,
    ROUND(AVG(total_calls), 2) AS avg_total_calls,
    ROUND(AVG(total_charges), 2) AS avg_total_charges,
    ROUND(AVG(customer_service_calls), 2) AS avg_service_calls,
    ROUND(AVG(churn), 4) AS churn_rate
FROM full_customers
GROUP BY
    state,
    area_code,
    international_plan,
    voice_mail_plan,
    usage_intensity,
    customer_value_segment
ORDER BY churn_rate DESC, customers DESC;
