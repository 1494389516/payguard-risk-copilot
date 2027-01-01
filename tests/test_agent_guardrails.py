from decimal import Decimal
from types import SimpleNamespace

import duckdb
import pytest

from src.agent.copilot import EvidenceRegistry, live_choice
from src.agent.tools import RiskTools
from src.strategy_sim import Economics


@pytest.fixture
def tools():
    with duckdb.connect() as db:
        db.execute("""
            CREATE TABLE oot_scored AS SELECT * FROM (VALUES
              ('C', .9, 1, 50), ('C', .8, 0, 10), ('C', .6, 1, 30),
              ('C', .5, 0, 20), ('W', .1, 0, 15), ('W', .2, 0, 20)
            ) t(ProductCD, score, isFraud, TransactionAmt)
        """)
        yield RiskTools(db, .8)


@pytest.mark.parametrize("statement", [
    "SELECT 1; SELECT 2", "SELECT * FROM oot_scored -- comment", "PRAGMA version",
    "WITH q AS (SELECT 1) DELETE FROM oot_scored", "UPDATE oot_scored SET score=1",
    "DROP TABLE oot_scored", "SELECT * FROM read_csv('foo')", "SELECT * FROM raw_identity",
    "SELECT * FROM duckdb_tables()", "SELECT * FROM 'foo.csv'", "CALL foo()",
    "SELECT 1 /* blocked */", "COPY oot_scored TO 'foo'", "ATTACH 'other.db'",
])
def test_sql_denied(tools, statement):
    with pytest.raises(ValueError):
        tools.run_readonly_sql(statement)


@pytest.mark.parametrize("clause", [
    "score>.1; DELETE FROM oot_scored", "score>0 --", "isFraud=1", "score > 0 OR 1=1",
    "ProductCD IN (SELECT ProductCD FROM oot_scored)", "unknown=2", "random() > 0",
    "score > 0 UNION SELECT * FROM oot_scored", "score > 0 /* comment */", "score > .9 OR 1",
])
def test_rule_denied(tools, clause):
    with pytest.raises(ValueError):
        tools.backtest_policy_rule(clause)


def test_cte_limit_and_incremental_backtest(tools):
    query = "WITH c AS (SELECT * FROM oot_scored) SELECT count(*) AS n FROM c"
    assert tools.run_readonly_sql(query) == [{"n": 6}]
    result = tools.backtest_policy_rule("ProductCD = 'C'")
    expected = dict(hit_cnt=4, tp_cnt=2, fp_cnt=2, precision=.5,
                    fraud_loss_saved=80, good_gmv_blocked=30, incremental_tp=1,
                    incremental_fp=1, incremental_loss_saved=30, approval_rate_delta=-.25,
                    combined_approval=.5)
    assert {k: result[k] for k in expected} == expected
    stepped = RiskTools(tools.db, .8, .2, .12)
    assert stepped.backtest_policy_rule("ProductCD = 'C'")["combined_approval"] == pytest.approx(.47)
    assert tools.backtest_policy_rule("score > 0.99")["precision"] is None
    tools.db.execute("INSERT INTO oot_scored SELECT 'W',0,0,10 FROM range(500)")
    assert len(tools.run_readonly_sql("SELECT * FROM oot_scored LIMIT 300")) == 200
    assert len(tools.run_readonly_sql("SELECT * FROM oot_scored")) == 200


def test_incremental_cashflow_with_fractional_amounts():
    with duckdb.connect() as db:
        db.execute("""CREATE TABLE oot_scored AS SELECT * FROM (VALUES
            ('C', .8, 0, 999.99), ('C', .9, 1, 999.99),
            ('C', .4, 0, 12.345), ('C', .7, 1, 20.005),
            ('C', .2, 0, 30.123), ('C', .3, 1, 35.001),
            ('W', .4, 0, 10), ('W', .1, 0, 10)
        ) t(ProductCD, score, isFraud, TransactionAmt)""")
        params = Economics(catch=.6, friction=.15, cost=.35, margin=.04)
        result = RiskTools(db, .8, .4, economics=params).backtest_policy_rule("ProductCD='C'")
        assert result["by_disposition"]["STEP_UP_CHALLENGE"]["txn_cnt"] == 2
        assert result["incremental_blocked_good_txns"] == 2
        assert result["expected_incremental_good_dropoffs"] == 1.85
        assert result["expected_incremental_fraud_amt_saved"] == 43.003
        assert result["stepup_fee_delta"] == -.7
        assert result["expected_incremental_good_margin_lost"] == 1.62465
        assert Decimal(str(result["expected_incremental_net_savings"])) == Decimal("42.07835")
        assert Decimal(str(result["combined_good_approval_rate"])) == Decimal("0.37")
        assert result["meets_approval_floor"] is False


def test_incident_excludes_disjoint_alerts_and_handles_fraud_only_days():
    with duckdb.connect() as db:
        db.execute("""
            CREATE TABLE ads_risk_daily_monitor AS
                SELECT DATE '2025-02-01' + i::INT AS txn_date, i!=2 AS is_anomaly_spike
                FROM range(4) t(i);
            CREATE TABLE oot_scored AS
                SELECT txn_date AS txn_ts, 'C' AS ProductCD, 0.1 AS score, 50 AS TransactionAmt,
                       (txn_date < DATE '2025-02-03')::INT AS isFraud FROM ads_risk_daily_monitor
        """)
        result = RiskTools(db, .8).backtest_policy_rule("ProductCD='C'", incident_date="2025-02-02")
        assert result["incident_window"] == ["2025-02-01", "2025-02-02"]
        assert result["incident"]["precision"] == 1
        assert result["outside"]["fp_cnt"] == 2
        assert result["outside"]["expected_incremental_net_savings"] == -3


@pytest.mark.parametrize("args", [("not-a-day", 3, 1), ("2025-03-24", 32, 1), ("2025-03-24", 1, 31)])
def test_ring_tool_bounds(tools, args):
    with pytest.raises(ValueError):
        tools.detect_fraud_rings(*args)


def test_evidence_snapshots_do_not_alias():
    payload = [{"value": 3}]
    original = EvidenceRegistry()
    saved = original.record("sample", {}, payload)
    payload[0]["value"] = 7
    saved.records()[0]["result"].clear()
    assert not original.records()
    assert saved.records()[0]["result"] == [{"value": 3}]


def test_live_cannot_introduce_new_queries():
    def create(**kwargs):
        fn = SimpleNamespace(name="run_readonly_sql", arguments='{"query":"SELECT 2"}')
        message = SimpleNamespace(tool_calls=[SimpleNamespace(function=fn)])
        return SimpleNamespace(choices=[SimpleNamespace(message=message)])

    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    with pytest.raises(ValueError, match="Unapproved"):
        live_choice(client, "run_readonly_sql", [{"query": "SELECT 1"}], {}, [])
