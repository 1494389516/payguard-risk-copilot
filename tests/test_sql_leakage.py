import duckdb
import pandas as pd
import pytest

from src.ingest import execute_sql
from src.train_oot import HISTORY, split_oot


@pytest.fixture
def db():
    with duckdb.connect() as conn:
        conn.execute("""
            CREATE TABLE dwd_payment_txn AS
            SELECT id AS TransactionID, TIMESTAMP '2025-02-01' + dt * INTERVAL 1 SECOND AS txn_ts,
                   amount AS TransactionAmt, label AS isFraud, 'alice' AS uid, 'phone' AS device_key,
                   1 AS card1, 'mail' AS P_emaildomain, 42 AS addr1, '42_mail' AS email_addr
            FROM (VALUES
              (1, -30*86400-1, 9, 1), (2, -30*86400, 9, 1),
              (3, -7*86400, 10, 1), (4, -7*86400+1, 20, 1),
              (5, -3600, 30, 0), (6, -600, 40, 1),
              (7, 0, 100, 1), (8, 0, 1000, 0)
            ) t(id, dt, amount, label)
        """)
        execute_sql(conn, "01_velocity_graph_feat.sql")
        yield conn


def test_inclusive_delay_and_window_ties(db):
    rows = db.sql("""
        SELECT uid_confirmed_fraud_cnt_30d, uid_cnt_10m, uid_cnt_1h, uid_cnt_24h,
               uid_cnt_7d, uid_amt_7d, secs_since_prev_uid_txn, uid_amt_ratio_7d,
               dev_distinct_cards_24h, card_distinct_devs_7d, email_addr_distinct_uids_24h
        FROM dws_txn_features WHERE TransactionID IN (7,8) ORDER BY TransactionID
    """).fetchall()
    assert rows == [(2, 1, 2, 2, 4, 100, 600, ratio, 1, 1, 1) for ratio in (4, 40)]
    assert db.sql("SELECT uid_confirmed_fraud_cnt_30d FROM dws_txn_features WHERE TransactionID=4").fetchone() == (2,)


def test_future_fraud_spike_cannot_change_history(db):
    query = f"SELECT {','.join(HISTORY)} FROM dws_txn_features WHERE TransactionID <= 8 ORDER BY TransactionID"
    before = db.sql(query).fetchall()
    db.execute("""
        INSERT INTO dwd_payment_txn
        SELECT 9+i, TIMESTAMP '2025-02-01' + (i+1)*INTERVAL 1 SECOND,
               9000, 1, 'alice', 'phone', 100+i, 'mail', 42, '42_mail' FROM range(100) r(i)
    """)
    execute_sql(db, "01_velocity_graph_feat.sql")
    assert db.sql(query).fetchall() == before
    assert db.sql("SELECT max(dev_distinct_cards_24h) FROM dws_txn_features").fetchone()[0] > 90


def test_split_keeps_ties_and_checks_ids():
    frame = pd.DataFrame({"TransactionID": range(100),
                          "txn_ts": pd.to_datetime([i // 3 for i in range(100)], unit="h")})
    train, val, oot = split_oot(frame.sample(frac=1, random_state=42))
    assert train.txn_ts.max() < val.txn_ts.min() <= val.txn_ts.max() < oot.txn_ts.min()
    assert len(set(train.TransactionID) | set(val.TransactionID) | set(oot.TransactionID)) == 100
    with pytest.raises(ValueError):
        split_oot(pd.concat([frame, frame.iloc[:1]]))


def test_monitor_excludes_current_day_and_warmup():
    with duckdb.connect() as db:
        db.execute("""
            CREATE TABLE dwd_payment_txn AS
            SELECT DATE '2025-01-01' + d::INT AS txn_ts, 'W' AS ProductCD, 'visa' AS card4,
                   'credit' AS card6, 'mobile' AS DeviceType, '0-25' AS amt_bucket,
                   10 AS TransactionAmt, (i < if(d=7, 80, d))::INT AS isFraud
            FROM range(8) days(d), range(100) txns(i)
        """)
        execute_sql(db, "02_daily_monitor_mart.sql")
        assert db.sql("SELECT count(*) FROM ads_risk_daily_monitor WHERE is_anomaly_spike").fetchone() == (1,)
        assert db.sql("""SELECT rolling_7d_fraud_rate_mean, rolling_7d_fraud_loss_amt_mean
                         FROM ads_risk_daily_monitor WHERE is_anomaly_spike""").fetchone() == pytest.approx((.03, 30))
