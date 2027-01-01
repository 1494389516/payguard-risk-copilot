import json
from datetime import datetime, timedelta

import duckdb
import pytest

from run_pipeline import run
from src.agent.copilot import verify_report_numbers
from src.ingest import ingest
from src.strategy_sim import simulate
from src.synth_data import generate


def test_csv_projection_and_missing_identity(tmp_path):
    txn, identities = generate()
    txn.head(5).assign(extra=1).to_csv(tmp_path / "train_transaction.csv", index=False)
    identities.head(3).to_csv(tmp_path / "train_identity.csv", index=False)
    with duckdb.connect() as db:
        audit = ingest(db, "ieee-cis", tmp_path)
        assert audit["transactions"] == 5 and audit["missing_device_info"] == 2
        assert db.sql("SELECT count(*) FROM dwd_payment_txn WHERE device_key IS NULL").fetchone() == (2,)


def test_offline_pipeline(tmp_path, monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    run("synthetic", "offline", tmp_path)
    reports = tmp_path / "reports"
    metrics = json.loads((reports / "model_metrics.json").read_text())
    assert metrics["M1_full_sql"]["oot"]["pr_auc"] > metrics["M0_static"]["oot"]["pr_auc"]
    assert len(metrics["top15_gain"]) == 15
    for fit, holdout in (("fit", "val"), ("early_stop", "oot")):
        last = datetime.fromisoformat(metrics["splits"][fit]["end"])
        assert last + timedelta(days=7) <= datetime.fromisoformat(metrics["splits"][holdout]["start"])
    for plot in ("psi_monitor.png", "tradeoff_curve.png", "psi_vs_daily_spike.png"):
        assert (reports / plot).read_bytes().startswith(b"\x89PNG")

    summary = json.loads((reports / "strategy_summary.json").read_text())
    pick = summary["recommended"]
    daily = summary["sensitivity"]
    assert sum(day["net_delta"] for day in daily["days"]) == pytest.approx(
        pick["net_saved_value"] - summary["hard_block"]["net_saved_value"])
    assert sum(day["transactions"] for day in daily["days"]) == metrics["splits"]["oot"]["rows"]
    graph_audit = json.loads((reports / "fraud_rings.json").read_text())
    assert graph_audit["evaluation"]["coverage"] < graph_audit["unrestricted_time_baseline"]["coverage"]
    for key in ("hard_block", "recommended"):
        selected = summary["validation"][key]
        assert selected["approval_rate"] >= .985
        for threshold in ("t_stepup", "t_block"):
            assert summary[key][threshold] == selected[threshold]
    tasks = list(map(json.loads, (reports / "investigation_tasks.jsonl").read_text().splitlines()))
    with duckdb.connect(str(tmp_path / "data/payguard.duckdb"), read_only=True) as db:
        expected = db.sql("""SELECT TransactionID FROM oot_decisions WHERE decision='STEP_UP_CHALLENGE'
                             ORDER BY TransactionAmt DESC, TransactionID LIMIT 20""").fetchall()
        assert [(t["TransactionID"],) for t in tasks if "TransactionID" in t] == expected
        assert len(expected) == 20
        days = {str(d) for d, in db.sql("SELECT txn_date FROM ads_risk_daily_monitor WHERE is_anomaly_spike").fetchall()}
        assert {"2025-03-24", "2025-03-25"} <= days
        assert days == {t["txn_date"] for t in tasks if t["type"] == "DAILY_ANOMALY_SPIKE"}
        net = db.sql("""
            SELECT sum(CASE decision
                WHEN 'AUTO_DECLINE' THEN if(isFraud=1, TransactionAmt, -.03*TransactionAmt)
                WHEN 'STEP_UP_CHALLENGE' THEN if(isFraud=1, .75*TransactionAmt, -.12*.03*TransactionAmt) - .50
                ELSE 0 END) FROM oot_decisions
        """).fetchone()[0]
        assert float(net) == pytest.approx(pick["net_saved_value"])
        assert db.sql("""SELECT count(*) FROM val_scored WHERE label_mature AND
                         txn_ts + INTERVAL 7 DAY > (SELECT min(txn_ts) FROM oot_scored)""").fetchone() == (0,)

    trace = json.loads((reports / "agent_trace.json").read_text())
    evidence = trace["evidence_registry"]
    assert trace["recommended"]["result"]["approval_rate_delta"] >= -.005
    assert trace["recommended"]["result"]["meets_approval_floor"]
    for item in evidence:
        if item["tool"] == "backtest_policy_rule":
            outcome = item["result"]
            for key in ("txn_cnt", "hit_cnt", "tp_cnt", "fp_cnt", "expected_incremental_net_savings"):
                assert outcome["incident"][key] + outcome["outside"][key] == pytest.approx(outcome[key])
    joint = evidence[3]["result"][0]
    assert (joint["ProductCD"], joint["card4"], joint["DeviceType"]) == ("C", "visa", "mobile")
    for dimension in ("ProductCD", "card4", "card6", "DeviceType", "amt_bucket"):
        rows = [r for r in evidence[1]["result"] if r["dim"] == dimension]
        assert sum(r["contribution_pct"] for r in rows) == pytest.approx(100)
    report = (reports / "sample_incident_report.md").read_text()
    assert verify_report_numbers(report, evidence)
    assert not verify_report_numbers(report + "\n$99", evidence)
    altered = report.replace(f"{joint['loss']:,.2f}", f"{joint['loss'] + .01:,.2f}")
    assert not verify_report_numbers(altered, evidence)
    graph = next(r["result"] for r in evidence if r["tool"] == "detect_fraud_rings")
    assert any("CloudPhone_Emulator_v2" in key for ring in graph["rings"]
               for key in ring["sample_keys"]["device_key"])
    ring = graph["rings"][0]
    assert not verify_report_numbers(report.replace(f"{ring['avg_model_score']:.6f}", "0.000000"), evidence)
    ring["fraud_cnt"] += 1
    assert not verify_report_numbers(report, evidence)


def test_frozen_policy_ignores_oot_and_immature_labels(tmp_path):
    with duckdb.connect() as db:
        db.execute("""CREATE TABLE val_scored AS
            SELECT i AS TransactionID, i / 1000 AS score, i::DOUBLE AS TransactionAmt,
                   (i > 850)::INTEGER AS isFraud, i % 3 != 0 AS label_mature
            FROM range(1,1000) t(i);
            CREATE TABLE ads_risk_daily_monitor AS SELECT CURRENT_DATE AS txn_date,
                0 AS fraud_cnt, 0 AS fraud_rate, 0 AS fraud_loss_amt, 0 AS fraud_rate_zscore,
                false AS is_anomaly_spike""")

        def replay(invert):
            db.execute(f"""CREATE OR REPLACE TEMP VIEW oot_scored AS
                SELECT TransactionID, score, TransactionAmt, abs(isFraud - {invert}) AS isFraud,
                       CURRENT_TIMESTAMP AS txn_ts, 0 AS uid_confirmed_fraud_cnt_30d,
                       0 AS uid_cnt_1h, 0 AS dev_distinct_cards_24h, 0 AS uid_amt_ratio_7d,
                       0 AS uid_cnt_7d, 0 AS card_distinct_devs_7d, 0 AS email_addr_distinct_uids_24h
                FROM val_scored""")
            return simulate(db, tmp_path)

        first = replay(0)
        db.execute("UPDATE val_scored SET isFraud = 1 - isFraud WHERE NOT label_mature")
        second = replay(1)
        assert first["validation"] == second["validation"]
        for key in ("hard_block", "recommended"):
            for cutoff in ("t_stepup", "t_block"):
                assert first[key][cutoff] == second[key][cutoff]
            assert first[key]["net_saved_value"] != second[key]["net_saved_value"]
