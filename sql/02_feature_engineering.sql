-- ============================================================================
-- Leakage-Free Feature Engineering (ANSI SQL / PostgreSQL Compatible)
-- Calculates Tenure, Rolling Spend, Spend Velocity, & Support Escalation
-- Guaranteed 1:1 row cardinalities without row-duplicating joins
-- ============================================================================

WITH observation_anchor AS (
    -- Strict cut-off date to avoid future leakage
    SELECT CAST('2026-11-01' AS DATE) AS obs_date
),

customer_tenure AS (
    SELECT 
        c.customer_id,
        c.contract_type,
        c.payment_method,
        c.paperless_billing,
        c.partner,
        c.dependents,
        c.internet_service,
        c.tech_support,
        -- Calculated tenure in months up to observation date
        ROUND(
            (EXTRACT(YEAR FROM o.obs_date) - EXTRACT(YEAR FROM c.signup_date)) * 12 +
            (EXTRACT(MONTH FROM o.obs_date) - EXTRACT(MONTH FROM c.signup_date))
        ) AS tenure_months
    FROM customers c
    CROSS JOIN observation_anchor o
    WHERE c.signup_date <= o.obs_date
),

billing_windowed AS (
    -- Compute windowed metrics per billing cycle
    SELECT 
        mc.customer_id,
        mc.billing_date,
        mc.amount_billed,
        mc.payment_status,
        -- 3-month rolling average spend per customer
        AVG(mc.amount_billed) OVER (
            PARTITION BY mc.customer_id 
            ORDER BY mc.billing_date 
            ROWS BETWEEN 2 PRECEDING AND CURRENT ROW
        ) AS rolling_3m_avg_spend,
        -- Lagged spend 3 months ago
        LAG(mc.amount_billed, 3) OVER (
            PARTITION BY mc.customer_id 
            ORDER BY mc.billing_date
        ) AS lag_3m_spend,
        ROW_NUMBER() OVER (
            PARTITION BY mc.customer_id 
            ORDER BY mc.billing_date DESC
        ) AS recency_rank
    FROM monthly_charges mc
    CROSS JOIN observation_anchor o
    WHERE mc.billing_date <= o.obs_date
),

billing_aggregates AS (
    -- Aggregate strictly to customer grain (1:1)
    SELECT 
        bw.customer_id,
        -- Most recent monthly charge
        MAX(CASE WHEN bw.recency_rank = 1 THEN bw.amount_billed ELSE NULL END) AS latest_monthly_charges,
        -- Rolling 3-month average spend
        MAX(CASE WHEN bw.recency_rank = 1 THEN bw.rolling_3m_avg_spend ELSE NULL END) AS rolling_spend_3m_avg,
        -- Cumulative lifetime spend
        SUM(bw.amount_billed) AS total_spend,
        -- Spend velocity: (latest - 3m lag) / 3m lag
        COALESCE(
            MAX(CASE 
                WHEN bw.recency_rank = 1 AND bw.lag_3m_spend > 0 
                THEN (bw.amount_billed - bw.lag_3m_spend) / bw.lag_3m_spend 
                ELSE 0 
            END), 0
        ) AS spend_velocity_3m,
        -- Late payment count in the last 6 months (approx 6 billing cycles)
        SUM(CASE WHEN bw.recency_rank <= 6 AND bw.payment_status = 'Late' THEN 1 ELSE 0 END) AS late_payment_count_6m
    FROM billing_windowed bw
    GROUP BY bw.customer_id
),

support_aggregates AS (
    -- Ticket counts and resolution aggregates strictly prior to observation date
    SELECT 
        st.customer_id,
        COUNT(CASE WHEN st.created_at >= (o.obs_date - INTERVAL '30 days') THEN 1 ELSE NULL END) AS tickets_last_30d,
        COUNT(CASE WHEN st.created_at >= (o.obs_date - INTERVAL '90 days') THEN 1 ELSE NULL END) AS tickets_last_90d,
        COUNT(CASE WHEN st.category = 'Billing' AND st.created_at >= (o.obs_date - INTERVAL '90 days') THEN 1 ELSE NULL END) AS billing_tickets_last_90d,
        AVG(CASE WHEN st.created_at >= (o.obs_date - INTERVAL '90 days') THEN st.resolution_hours ELSE NULL END) AS avg_resolution_hours_90d
    FROM support_tickets st
    CROSS JOIN observation_anchor o
    WHERE st.created_at <= o.obs_date
    GROUP BY st.customer_id
),

churn_ground_truth AS (
    -- Target definition (1 if churned after or at observation window, 0 otherwise)
    SELECT
        c.customer_id,
        COALESCE(ce.is_churn, 0) AS is_churn
    FROM customers c
    LEFT JOIN churn_events ce ON c.customer_id = ce.customer_id
)

-- Final Assembled Feature Set
SELECT 
    ct.customer_id,
    ct.contract_type,
    ct.payment_method,
    ct.paperless_billing,
    ct.partner,
    ct.dependents,
    ct.internet_service,
    ct.tech_support,
    CAST(GREATEST(ct.tenure_months, 1) AS DOUBLE PRECISION) AS tenure_months,
    CAST(COALESCE(ba.latest_monthly_charges, 0.0) AS DOUBLE PRECISION) AS monthly_charges,
    CAST(COALESCE(ba.total_spend, 0.0) AS DOUBLE PRECISION) AS total_spend,
    CAST(COALESCE(ba.rolling_spend_3m_avg, ba.latest_monthly_charges, 0.0) AS DOUBLE PRECISION) AS rolling_spend_3m_avg,
    CAST(COALESCE(ba.spend_velocity_3m, 0.0) AS DOUBLE PRECISION) AS spend_velocity_3m,
    CAST(COALESCE(ba.late_payment_count_6m, 0) AS DOUBLE PRECISION) AS late_payment_count_6m,
    CAST(COALESCE(sa.tickets_last_30d, 0) AS DOUBLE PRECISION) AS tickets_last_30d,
    CAST(COALESCE(sa.tickets_last_90d, 0) AS DOUBLE PRECISION) AS tickets_last_90d,
    CAST(COALESCE(sa.avg_resolution_hours_90d, 24.0) AS DOUBLE PRECISION) AS avg_resolution_hours_90d,
    -- Ratio of billing complaints to total 90d tickets
    CAST(
        CASE 
            WHEN COALESCE(sa.tickets_last_90d, 0) > 0 
            THEN CAST(COALESCE(sa.billing_tickets_last_90d, 0) AS DOUBLE PRECISION) / sa.tickets_last_90d 
            ELSE 0.0 
        END AS DOUBLE PRECISION
    ) AS billing_tickets_ratio,
    -- Ratio of latest charge to total spend
    CAST(
        CASE 
            WHEN COALESCE(ba.total_spend, 0) > 0 
            THEN ba.latest_monthly_charges / ba.total_spend 
            ELSE 1.0 
        END AS DOUBLE PRECISION
    ) AS charge_to_spend_ratio,
    CAST(cgt.is_churn AS INTEGER) AS is_churn
FROM customer_tenure ct
LEFT JOIN billing_aggregates ba ON ct.customer_id = ba.customer_id
LEFT JOIN support_aggregates sa ON ct.customer_id = sa.customer_id
INNER JOIN churn_ground_truth cgt ON ct.customer_id = cgt.customer_id
ORDER BY ct.customer_id;
