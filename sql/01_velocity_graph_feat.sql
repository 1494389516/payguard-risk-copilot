-- Collapse ties before LAG: no peer at the current second is observable.
CREATE OR REPLACE TABLE dws_txn_features AS
WITH ticks AS (
    SELECT uid, txn_ts, epoch(txn_ts - lag(txn_ts) OVER (
        PARTITION BY uid ORDER BY txn_ts)) AS secs_since_prev_uid_txn
    FROM (SELECT DISTINCT uid, txn_ts FROM dwd_payment_txn WHERE uid IS NOT NULL)
), history AS (
    SELECT TransactionID, uid, txn_ts,
        count(*) OVER w10 AS uid_cnt_10m, sum(TransactionAmt) OVER w10 AS uid_amt_10m,
        count(*) OVER w1 AS uid_cnt_1h, sum(TransactionAmt) OVER w1 AS uid_amt_1h,
        count(*) OVER w24 AS uid_cnt_24h, sum(TransactionAmt) OVER w24 AS uid_amt_24h,
        count(*) OVER w7 AS uid_cnt_7d, sum(TransactionAmt) OVER w7 AS uid_amt_7d,
        avg(TransactionAmt) OVER w7 AS avg_7d, stddev_samp(TransactionAmt) OVER w7 AS sd_7d,
        count(*) FILTER (WHERE isFraud = 1) OVER (
            PARTITION BY uid ORDER BY txn_ts
            RANGE BETWEEN INTERVAL 30 DAY PRECEDING AND INTERVAL 7 DAY PRECEDING
        ) AS uid_confirmed_fraud_cnt_30d
    FROM dwd_payment_txn WHERE uid IS NOT NULL
    WINDOW
        w10 AS (PARTITION BY uid ORDER BY txn_ts RANGE BETWEEN INTERVAL 10 MINUTE PRECEDING AND INTERVAL 1 SECOND PRECEDING),
        w1 AS (PARTITION BY uid ORDER BY txn_ts RANGE BETWEEN INTERVAL 1 HOUR PRECEDING AND INTERVAL 1 SECOND PRECEDING),
        w24 AS (PARTITION BY uid ORDER BY txn_ts RANGE BETWEEN INTERVAL 24 HOUR PRECEDING AND INTERVAL 1 SECOND PRECEDING),
        w7 AS (PARTITION BY uid ORDER BY txn_ts RANGE BETWEEN INTERVAL 7 DAY PRECEDING AND INTERVAL 1 SECOND PRECEDING)
), devices AS (
    SELECT TransactionID,
        count(DISTINCT card1) OVER (
            PARTITION BY device_key ORDER BY txn_ts
            RANGE BETWEEN INTERVAL 24 HOUR PRECEDING AND INTERVAL 1 SECOND PRECEDING
        ) AS dev_distinct_cards_24h,
        count(DISTINCT device_key) OVER (
            PARTITION BY card1 ORDER BY txn_ts
            RANGE BETWEEN INTERVAL 7 DAY PRECEDING AND INTERVAL 1 SECOND PRECEDING
        ) AS card_distinct_devs_7d
    FROM dwd_payment_txn WHERE device_key IS NOT NULL AND card1 IS NOT NULL
), emails AS (
    SELECT TransactionID, count(DISTINCT uid) OVER (
        PARTITION BY email_addr ORDER BY txn_ts
        RANGE BETWEEN INTERVAL 24 HOUR PRECEDING AND INTERVAL 1 SECOND PRECEDING
    ) AS email_addr_distinct_uids_24h
    FROM dwd_payment_txn WHERE email_addr IS NOT NULL AND uid IS NOT NULL
)
SELECT t.*, coalesce(uid_cnt_10m, 0) AS uid_cnt_10m, uid_amt_10m,
       coalesce(uid_cnt_1h, 0) AS uid_cnt_1h, uid_amt_1h,
       coalesce(uid_cnt_24h, 0) AS uid_cnt_24h, uid_amt_24h,
       coalesce(uid_cnt_7d, 0) AS uid_cnt_7d, uid_amt_7d,
       coalesce(uid_confirmed_fraud_cnt_30d, 0) AS uid_confirmed_fraud_cnt_30d,
       secs_since_prev_uid_txn, TransactionAmt / nullif(avg_7d, 0) AS uid_amt_ratio_7d,
       (TransactionAmt - avg_7d) / nullif(sd_7d, 0) AS uid_amt_zscore_7d,
       coalesce(dev_distinct_cards_24h, 0) AS dev_distinct_cards_24h,
       coalesce(card_distinct_devs_7d, 0) AS card_distinct_devs_7d,
       coalesce(email_addr_distinct_uids_24h, 0) AS email_addr_distinct_uids_24h
FROM dwd_payment_txn t
LEFT JOIN history USING (TransactionID, uid, txn_ts)
LEFT JOIN ticks USING (uid, txn_ts)
LEFT JOIN devices USING (TransactionID)
LEFT JOIN emails USING (TransactionID);
