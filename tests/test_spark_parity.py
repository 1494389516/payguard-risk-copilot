"""Compare real local Spark Parquet output with the production DuckDB SQL."""

import os
import shutil
import subprocess
from pathlib import Path

import duckdb
import numpy as np
import pytest

from src.ingest import IDENTITY, TXN, execute_sql
from src.synth_data import generate

pytest.importorskip("pyspark", minversion="3.5")
from src.spark_features import main


def _raw_inputs(db):
    transactions, identities = generate(seed=42)
    # Keep complete address groups so the slice includes shared devices and retries.
    sample = transactions[transactions.addr1.between(100, 109)]
    db.register("tx", sample)
    db.register("ids", identities[identities.TransactionID.isin(sample.TransactionID)])
    db.execute(f"CREATE TABLE raw_transaction AS SELECT {TXN} FROM tx")
    db.execute(f"CREATE TABLE raw_identity AS SELECT {IDENTITY} FROM ids")
    db.execute("""
        INSERT INTO raw_transaction
            (TransactionID, TransactionDT, TransactionAmt, isFraud, card1, addr1, P_emaildomain)
        SELECT id, 31*86400 + dt, amount, label, card, 99, ' example.com '
        FROM (VALUES
            (1, -30*86400-1, 1, 1, 11), (2, -30*86400, 2, 1, 11),
            (3, -7*86400-1, 3, 0, 11),  (4, -7*86400, 4, 1, 11),
            (5, -7*86400+1, 5, 1, 11),  (6, -86401, 6, 0, 11),
            (7, -86400, 7, 0, 11),      (8, -3601, 8, 0, 11),
            (9, -3600, 9, 0, 11),       (10, -601, 10, 0, 11),
            (11, -600, 11, 0, 11),      (12, -1, 12.125, 1, 11),
            (13, 0, 13, 1, 11),         (14, 0, 1400, 0, 11),
            (15, 1, 15, 0, 11),         (16, -86400, 16, 0, 22),
            (17, -1, 17, 0, NULL),      (18, 0, 18, 0, NULL),
            (19, -1, 19, 0, 33),        (20, 0, 20, 0, 33),
            (21, 0, 21, 0, 44)
        ) t(id, dt, amount, label, card);
        INSERT INTO raw_identity
        SELECT TransactionID, ' NA ', CASE TransactionID
            WHEN 4 THEN 'old' WHEN 19 THEN ' n/a ' ELSE ' shared ' END
        FROM raw_transaction WHERE TransactionID <= 21 AND TransactionID != 20
    """)
    db.execute("COPY raw_transaction TO 'transactions.parquet' (FORMAT PARQUET)")
    db.execute("COPY raw_identity TO 'identities.parquet' (FORMAT PARQUET)")


def test_local_spark_parquet_matches_duckdb(tmp_path, monkeypatch):
    home = os.getenv("JAVA_HOME")
    java = shutil.which(str(Path(home) / "bin/java") if home else "java")
    if not java or subprocess.run([java, "-version"], capture_output=True).returncode:
        pytest.skip("Local Spark requires Java")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("SPARK_LOCAL_IP", "127.0.0.1")
    with duckdb.connect() as db:
        _raw_inputs(db)
        execute_sql(db, "00_schema_ingest.sql")
        execute_sql(db, "01_velocity_graph_feat.sql")
        main(["transactions.parquet", "identities.parquet", "features", "--broadcast-identity"])
        db.execute("CREATE VIEW spark_rows AS FROM read_parquet('features/*.parquet')")

        # Pin the oracle as well: both ties see t-1, but neither sees the other.
        assert db.sql("""
            SELECT uid_cnt_10m, uid_cnt_1h, uid_cnt_24h, uid_cnt_7d, secs_since_prev_uid_txn,
                   uid_confirmed_fraud_cnt_30d, dev_distinct_cards_24h, card_distinct_devs_7d
            FROM dws_txn_features WHERE TransactionID IN (13,14)
        """).fetchall() == [(2, 4, 6, 9, 1, 2, 2, 2)] * 2

        expected = db.sql("FROM dws_txn_features ORDER BY TransactionID")
        actual = db.sql("FROM spark_rows ORDER BY TransactionID")
        assert actual.columns == expected.columns
        reference, result = expected.fetchall(), actual.fetchall()
        assert len(result) == len(reference)
        for name, want, got in zip(expected.columns, zip(*reference), zip(*result)):
            if name in {"uid_amt_ratio_7d", "uid_amt_zscore_7d"}:
                assert [v is None for v in got] == [v is None for v in want], name
                np.testing.assert_allclose(np.asarray(got, dtype=float), np.asarray(want, dtype=float),
                                           rtol=1e-10, atol=1e-12, equal_nan=True, err_msg=name)
            else:
                assert got == want, name
