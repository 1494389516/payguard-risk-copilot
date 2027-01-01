CREATE OR REPLACE TEMP MACRO clean_key(v) AS
    CASE WHEN lower(trim(v)) NOT IN ('', 'na', 'n/a', 'nan', 'null') THEN trim(v) END;

CREATE OR REPLACE TABLE dwd_payment_txn AS
WITH normalized AS (
    SELECT t.* REPLACE (clean_key(P_emaildomain) AS P_emaildomain),
           clean_key(i.DeviceType) AS DeviceType, clean_key(i.DeviceInfo) AS DeviceInfo
    FROM raw_transaction t LEFT JOIN raw_identity i USING (TransactionID)
)
SELECT *,
       TIMESTAMP '2025-01-01 00:00:00' + INTERVAL (TransactionDT) SECOND AS txn_ts,
       -- A UID needs a card anchor; an email/address edge needs both parts.
       card1::VARCHAR || '_' || coalesce(addr1::VARCHAR, 'na') || '_' ||
           coalesce(P_emaildomain, 'na') AS uid,
       addr1::VARCHAR || '_' || P_emaildomain AS email_addr,
       CASE WHEN DeviceType IS NOT NULL OR DeviceInfo IS NOT NULL THEN
           coalesce(DeviceType, 'na') || '_' || coalesce(DeviceInfo, 'na') || '_' ||
           coalesce(addr1::VARCHAR, 'na') END AS device_key,
       CASE WHEN TransactionAmt < 25 THEN '0-25'
            WHEN TransactionAmt < 100 THEN '25-100'
            WHEN TransactionAmt < 300 THEN '100-300'
            ELSE '300+' END AS amt_bucket
FROM normalized;
