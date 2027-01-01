from pathlib import Path

import duckdb

from src import ROOT
from src.synth_data import generate

TXN = """TransactionID::BIGINT AS TransactionID, TransactionDT::BIGINT AS TransactionDT,
         isFraud::INTEGER AS isFraud, TransactionAmt::DECIMAL(18,3) AS TransactionAmt,
         ProductCD::VARCHAR AS ProductCD, try_cast(card1 AS BIGINT) AS card1,
         try_cast(card2 AS INTEGER) AS card2, try_cast(card3 AS INTEGER) AS card3,
         card4::VARCHAR AS card4, try_cast(card5 AS INTEGER) AS card5, card6::VARCHAR AS card6,
         try_cast(addr1 AS INTEGER) AS addr1, try_cast(addr2 AS INTEGER) AS addr2,
         P_emaildomain::VARCHAR AS P_emaildomain, R_emaildomain::VARCHAR AS R_emaildomain,
         try_cast(C1 AS DOUBLE) AS C1, try_cast(C2 AS DOUBLE) AS C2, try_cast(D1 AS DOUBLE) AS D1"""
IDENTITY = "TransactionID::BIGINT AS TransactionID, DeviceType::VARCHAR AS DeviceType, DeviceInfo::VARCHAR AS DeviceInfo"


def execute_sql(db: duckdb.DuckDBPyConnection, filename: str) -> None:
    db.execute((ROOT / "sql" / filename).read_text())


def ingest(db: duckdb.DuckDBPyConnection, mode: str, raw: Path = ROOT / "data/raw") -> dict:
    if mode not in {"synthetic", "ieee-cis"}:
        raise ValueError(mode)
    frames = generate() if mode == "synthetic" else (None, None)
    for name, columns, frame in zip(("transaction", "identity"), (TXN, IDENTITY), frames):
        if frame is not None:
            db.register("batch", frame)
            db.execute(f"CREATE OR REPLACE TABLE raw_{name} AS SELECT {columns} FROM batch")
            db.unregister("batch")
        else:
            path = raw / f"train_{name}.csv"
            if not path.is_file():
                raise FileNotFoundError(path)
            db.execute(f"""CREATE OR REPLACE TABLE raw_{name} AS
                           SELECT {columns} FROM read_csv_auto(?, header=true, all_varchar=true,
                           nullstr=['', 'NA', 'na', 'NaN', 'NULL', 'null'])""", [str(path)])
        if db.execute(f"SELECT count(*) != count(DISTINCT TransactionID) FROM raw_{name}").fetchone()[0]:
            raise ValueError(f"Duplicate or null TransactionID in {name}")
    execute_sql(db, "00_schema_ingest.sql")
    audit = db.execute("""
        SELECT count(*) AS transactions, sum(isFraud) AS frauds, avg(isFraud) AS fraud_rate,
               count(*) FILTER (WHERE DeviceInfo IS NULL) AS missing_device_info,
               count(*) FILTER (WHERE device_key IS NULL) AS missing_device_key,
               count(*) FILTER (WHERE uid IS NULL) AS missing_uid,
               count(*) FILTER (WHERE email_addr IS NULL) AS missing_email_addr,
               count(*) FILTER (WHERE isFraud NOT IN (0,1) OR isFraud IS NULL OR
                   TransactionDT IS NULL OR TransactionDT < 0 OR
                   TransactionAmt IS NULL OR TransactionAmt <= 0) AS invalid,
               count(DISTINCT txn_ts::DATE) AS days
        FROM dwd_payment_txn
    """)
    result = dict(zip([col[0] for col in audit.description], audit.fetchone()))
    if not result["transactions"] or result["invalid"]:
        raise ValueError(f"Invalid payment data: {result}")
    return {"mode": mode, **result}


def build_marts(db: duckdb.DuckDBPyConnection) -> None:
    execute_sql(db, "01_velocity_graph_feat.sql")
    execute_sql(db, "02_daily_monitor_mart.sql")
