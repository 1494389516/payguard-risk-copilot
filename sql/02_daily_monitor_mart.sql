CREATE OR REPLACE TABLE ads_risk_daily_slice AS
SELECT cast(txn_ts AS DATE) AS txn_date, ProductCD, card4, card6, DeviceType, amt_bucket,
       count(*) AS txn_cnt, sum(TransactionAmt) AS gmv, sum(isFraud) AS fraud_cnt,
       avg(isFraud) AS fraud_rate, sum(isFraud * TransactionAmt) AS fraud_loss_amt
FROM dwd_payment_txn GROUP BY ALL;

CREATE OR REPLACE TABLE ads_risk_daily_monitor AS
WITH daily AS (
    SELECT txn_date, sum(txn_cnt) AS txn_cnt, sum(gmv) AS gmv,
           sum(fraud_cnt) AS fraud_cnt, sum(fraud_cnt) / sum(txn_cnt) AS fraud_rate,
           sum(fraud_loss_amt) AS fraud_loss_amt
    FROM ads_risk_daily_slice GROUP BY txn_date
), baseline AS (
    SELECT *, count(*) OVER w AS baseline_days,
           avg(fraud_rate) OVER w AS rolling_7d_fraud_rate_mean,
           stddev_samp(fraud_rate) OVER w AS rolling_7d_fraud_rate_std,
           avg(fraud_loss_amt) OVER w AS rolling_7d_fraud_loss_amt_mean,
           stddev_samp(fraud_loss_amt) OVER w AS rolling_7d_fraud_loss_amt_std
    FROM daily
    WINDOW w AS (ORDER BY txn_date RANGE BETWEEN INTERVAL 7 DAY PRECEDING AND INTERVAL 1 DAY PRECEDING)
), scored AS (
    SELECT *, (fraud_rate - rolling_7d_fraud_rate_mean)
              / nullif(rolling_7d_fraud_rate_std, 0) AS fraud_rate_zscore
    FROM baseline
)
SELECT *, baseline_days = 7 AND (
    (coalesce(fraud_rate_zscore, 0) >= 2.5 AND fraud_cnt >= 10)
    OR (fraud_rate > 0 AND fraud_rate >= 1.8 * rolling_7d_fraud_rate_mean)
) AS is_anomaly_spike
FROM scored ORDER BY txn_date;
