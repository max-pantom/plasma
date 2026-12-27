-- monthly revenue by region
WITH monthly AS (
  SELECT region, date_trunc('month', created_at) AS month, SUM(amount_cents) / 100.0 AS revenue
  FROM orders
  WHERE status = 'paid' AND created_at >= NOW() - INTERVAL '12 months'
  GROUP BY 1, 2
)
SELECT region, month, revenue,
       revenue - LAG(revenue) OVER (PARTITION BY region ORDER BY month) AS delta
FROM monthly
ORDER BY region, month DESC;
