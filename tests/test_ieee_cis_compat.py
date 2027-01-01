import csv
import json

import duckdb
import pytest

from run_pipeline import run
from src.agent.tools import RiskTools
from src.graph_rings import detect_rings


@pytest.fixture
def ieee_files(tmp_path):
    raw = tmp_path / "data/raw"
    raw.mkdir(parents=True)
    with (raw / "train_transaction.csv").open("w", newline="") as txn, \
            (raw / "train_identity.csv").open("w", newline="") as identity:
        tx, ids = csv.writer(txn), csv.writer(identity)
        tx.writerow("""TransactionID TransactionDT isFraud TransactionAmt ProductCD card1 card2
                    card3 card4 card5 card6 addr1 addr2 P_emaildomain R_emaildomain C1 C2 D1 V1""".split())
        ids.writerow(["TransactionID", "DeviceType", "DeviceInfo", "id_01"])
        for i in range(7200):
            day, j = divmod(i, 80)
            attack = day == 82 and j < 12
            # Every ordinary card is unique. Only the attack shares a real key.
            tx.writerow([i, day * 86400 + j * 10, int(attack or j == 50),
                         "75.125" if attack else 10 + i % 91, "C" if attack else "W",
                         None if j >= 70 else i + 1000, "101.0", None, "visa", 112, "credit",
                         "401.0" if attack else (None if j >= 10 else i + 500),
                         87, " na " if j == 20 else None, None, 1, "2.0", None, "unused"])
            if j < 20:
                kind, info = ("mobile", "shared") if attack else ("desktop", f"PC-{i}")
                if j == 19:
                    kind, info = " NA ", "  "
                ids.writerow([i, kind, info, -3])
    return tmp_path


def test_sparse_csv_end_to_end(ieee_files):
    reports = ieee_files / "reports/ieee_cis"
    run("ieee-cis", "offline", ieee_files, output_dir=reports)
    assert not (ieee_files / "data/payguard.duckdb").exists()
    assert not (reports.parent / "model_metrics.json").exists()
    with duckdb.connect(str(reports / "payguard.duckdb"), read_only=True) as db:
        assert db.sql("SELECT count(*) FROM raw_identity").fetchone() == (1800,)
        assert db.sql("""SELECT count(*), count(*) FILTER (WHERE device_key IS NULL),
                                count(uid), count(email_addr) FROM dws_txn_features""").fetchone() == (
                                    7200, 5490, 6300, 0)
        assert db.sql("""SELECT count(*) FROM dws_txn_features WHERE
            (device_key IS NULL AND (dev_distinct_cards_24h != 0 OR card_distinct_devs_7d != 0))
            OR (email_addr IS NULL AND email_addr_distinct_uids_24h != 0)
            OR (uid IS NULL AND (uid_cnt_7d != 0 OR secs_since_prev_uid_txn IS NOT NULL
                                 OR uid_confirmed_fraud_cnt_30d != 0))""").fetchone() == (0,)
        assert db.sql("SELECT max(dev_distinct_cards_24h) FROM dws_txn_features").fetchone() == (11,)
        graph = RiskTools(db, .8).detect_fraud_rings("2025-03-24", 3, 1)
        assert graph["rings"][0]["txn_cnt"] == 12
        assert detect_rings(db, max_key_txns=10)["rings"] == []
        capped = detect_rings(db, max_fanout=11)
        assert capped["skipped_hubs"]["device_key"] == 1 and capped["rings"] == []
    rings = json.loads((reports / "fraud_rings.json").read_text())["rings"]
    assert len(rings) == 1
    ring = rings[0]
    assert ring["distinct_cards"] == ring["distinct_uids"] == ring["fraud_cnt"] == 12
    assert ring["distinct_devices"] == 1 and ring["fraud_loss_amt"] == 901.5
    assert ring["sample_keys"]["device_key"] == ["mobile_shared_401"]
    assert "Fraud Ring / Gang Clustering Analysis" in (reports / "sample_incident_report.md").read_text()


def test_transitive_links_are_typed_and_exclude_nulls():
    with duckdb.connect() as db:
        db.execute("""
            CREATE TABLE oot_scored AS SELECT *, TIMESTAMP '2025-01-02' - TransactionID * INTERVAL 1 HOUR
              AS txn_ts, 'C' AS ProductCD, 'visa' AS card4,
              'mobile' AS DeviceType, 45.125 AS TransactionAmt FROM (VALUES
                (1, 'A',  'u1', 1, 'x',  1, .8),
                (2, 'A',  'u2', 2, 'y',  1, .7),
                (3, NULL, 'u2', 2, 'y',  0, .1),
                (4, 'B',  'u3', 3, 'y',  0, .2),
                (5, 'B',  'u4', 4, NULL, 1, .6),
                (6, 'u1', 'A',  9, NULL, 0, .2),
                (7, NULL, NULL, NULL, NULL, 0, .1)
              ) t(TransactionID,device_key,uid,card1,email_addr,isFraud,score)
        """)
        ring, = detect_rings(db)["rings"]
        assert (ring["ring_id"], ring["txn_cnt"], ring["distinct_cards"]) == ("R-1", 5, 4)
        assert ring["fraud_rate"] == .6 and ring["fraud_loss_amt"] == 135.375
        assert ring["avg_model_score"] == pytest.approx(.48)


def test_temporal_edges_allow_chains_but_not_long_gaps():
    with duckdb.connect() as db:
        db.execute("""CREATE TABLE oot_scored AS
            SELECT i AS TransactionID, 'shared' AS device_key, NULL AS uid, i AS card1,
                   NULL AS email_addr, (i=1)::INT AS isFraud, 1 AS TransactionAmt, .3 AS score,
                   'C' AS ProductCD, 'visa' AS card4, 'mobile' AS DeviceType,
                   TIMESTAMP '2025-01-01' + i * INTERVAL 6 HOUR + (i>3)::INT * INTERVAL 1 SECOND AS txn_ts
            FROM range(1,6) t(i)""")
        assert detect_rings(db)["rings"] == []
        assert detect_rings(db, link_hours=None)["rings"][0]["txn_cnt"] == 5
        result = detect_rings(db, min_txns=3)
        assert result["rings"][0]["span_seconds"] == 12 * 3600
        assert result["evaluation"]["coverage"] == .6
        assert result["evaluation"]["linked_fraud_rate"] == 1 / 3
        with pytest.raises(ValueError):
            detect_rings(db, link_hours=-1)
