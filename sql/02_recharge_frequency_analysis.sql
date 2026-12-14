SELECT
    f.customer_id,
    f.state,
    f.customer_value_segment,
    f.usage_intensity,
    ROUND(f.total_charges, 2) AS total_charges,
    ROUND(f.avg_charge_per_minute, 4) AS avg_charge_per_minute,
    ROUND(b.estimated_clv, 2) AS estimated_clv,
    b.offer_type,
    ROUND(b.retention_cost, 2) AS retention_cost,
    f.churn
FROM full_customers f
LEFT JOIN business_costs b
    ON f.customer_id = b.customer_id
ORDER BY f.total_charges DESC, b.estimated_clv DESC;
