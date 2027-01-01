from pathlib import Path

import duckdb

from src import ROOT
from src.synth_data import generate

TXN = """TransactionID, TransactionDT, isFraud, TransactionAmt::DECIMAL(18,3) AS TransactionAmt,
         ProductCD, card1, card2, card3, card4, card5, card6, addr1, addr2,
         P_emaildomain, R_emaildomain, C1, C2, D1"""
IDENTITY = "TransactionID, DeviceType, DeviceInfo"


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
                           SELECT {columns} FROM read_csv_auto(?, sample_size=-1)""", [str(path)])
        if db.execute(f"SELECT count(*) != count(DISTINCT TransactionID) FROM raw_{name}").fetchone()[0]:
            raise ValueError(f"Duplicate or null TransactionID in {name}")
    execute_sql(db, "00_schema_ingest.sql")
    audit = db.execute("""
        SELECT count(*) AS transactions, sum(isFraud) AS frauds, avg(isFraud) AS fraud_rate,
               count(*) FILTER (WHERE DeviceInfo IS NULL) AS missing_device_info,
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
