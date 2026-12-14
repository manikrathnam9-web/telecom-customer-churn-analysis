SELECT
    customer_id,
    state,
    area_code,
    ROUND(total_day_minutes, 2) AS day_minutes,
    total_day_calls AS day_calls,
    ROUND(total_eve_minutes, 2) AS evening_minutes,
    total_eve_calls AS evening_calls,
    ROUND(total_night_minutes, 2) AS night_minutes,
    total_night_calls AS night_calls,
    ROUND(total_intl_minutes, 2) AS international_minutes,
    total_intl_calls AS international_calls,
    ROUND(total_minutes, 2) AS total_call_minutes,
    total_calls,
    ROUND(total_minutes / NULLIF(total_calls, 0), 3) AS avg_minutes_per_call,
    churn
FROM full_customers
ORDER BY total_call_minutes DESC;
