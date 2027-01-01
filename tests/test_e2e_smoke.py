import json
from datetime import datetime, timedelta

import duckdb
import pytest

from run_pipeline import run
from src.agent.copilot import verify_report_numbers
from src.ingest import ingest
from src.synth_data import generate


def test_csv_projection_and_missing_identity(tmp_path):
    txn, identities = generate()
    txn.head(5).assign(extra=1).to_csv(tmp_path / "train_transaction.csv", index=False)
    identities.head(3).to_csv(tmp_path / "train_identity.csv", index=False)
    with duckdb.connect() as db:
        audit = ingest(db, "ieee-cis", tmp_path)
        assert audit["transactions"] == 5 and audit["missing_device_info"] == 2
        assert db.sql("SELECT count(*) FROM dwd_payment_txn WHERE device_key LIKE 'na_na_%'").fetchone() == (2,)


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
    for plot in ("psi_monitor.png", "tradeoff_curve.png"):
        assert (reports / plot).read_bytes().startswith(b"\x89PNG")

    summary = json.loads((reports / "strategy_summary.json").read_text())
    pick = summary["recommended"]
    assert pick["approval_rate"] >= .985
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

    trace = json.loads((reports / "agent_trace.json").read_text())
    evidence = trace["evidence_registry"]
    assert trace["recommended"]["result"]["approval_rate_delta"] >= -.005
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
