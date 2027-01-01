CREATE OR REPLACE TABLE dwd_payment_txn AS
SELECT t.*, i.DeviceType, i.DeviceInfo,
       TIMESTAMP '2025-01-01 00:00:00' + INTERVAL (t.TransactionDT) SECOND AS txn_ts,
       coalesce(cast(card1 AS VARCHAR), 'na') || '_' ||
       coalesce(cast(addr1 AS VARCHAR), 'na') || '_' || coalesce(P_emaildomain, 'na') AS uid,
       coalesce(DeviceType, 'na') || '_' || coalesce(DeviceInfo, 'na') || '_' ||
       coalesce(cast(addr1 AS VARCHAR), 'na') AS device_key,
       CASE WHEN TransactionAmt < 25 THEN '0-25'
            WHEN TransactionAmt < 100 THEN '25-100'
            WHEN TransactionAmt < 300 THEN '100-300'
            ELSE '300+' END AS amt_bucket
FROM raw_transaction t LEFT JOIN raw_identity i USING (TransactionID);
