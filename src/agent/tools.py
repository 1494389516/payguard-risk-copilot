import re
from datetime import date, datetime, timedelta
from decimal import Decimal
from typing import Annotated, Literal

import duckdb
import sqlglot
from pydantic import Field, validate_call
from sqlglot import exp

from src.graph_rings import detect_rings
from src.strategy_sim import Economics
from src.train_oot import HISTORY, STATIC

DENIED = re.compile(
    r";|--|/\*|\*/|\b(insert|update|delete|drop|alter|create|copy|attach|detach|pragma|"
    r"export|import|call|load|install|set|reset|truncate|merge|replace|execute|recursive|into)\b",
    re.I,
)
TABLES = {"ads_risk_daily_monitor", "ads_risk_daily_slice", "dws_txn_features", "oot_scored"}
RULE_COLUMNS = {s.lower() for s in HISTORY + STATIC + ["amt_bucket", "score"]}
BOOLEAN_NODES = (exp.Predicate, exp.And, exp.Or, exp.Not, exp.Paren)
PREDICATE = set("and or not paren column identifier literal eq neq lt lte gt gte in between is null".split())
READ = PREDICATE | set("""select from table cte with tablealias star where group order ordered
    limit alias distinct count sum avg min max round add sub mul div having boolean""".split())


def guarded_sql(text: str, *, rule: bool) -> str:
    if len(text) > 4000 or DENIED.search(text):
        raise ValueError("Forbidden SQL syntax")
    try:
        trees = sqlglot.parse(text, read="duckdb")
    except sqlglot.errors.SqlglotError as exc:
        raise ValueError("Invalid SQL") from exc
    if len(trees) != 1 or not trees[0]:
        raise ValueError("One expression required")
    tree = trees[0]
    if rule:
        if not isinstance(tree, BOOLEAN_NODES):
            raise ValueError("Expected a boolean predicate")
    elif not isinstance(tree, exp.Select) or not re.match(r"^\s*(select|with)\b", text, re.I):
        raise ValueError("Only SELECT or WITH is supported")
    tables = TABLES | {cte.alias.lower() for cte in tree.find_all(exp.CTE)}
    for node in tree.walk():
        if node.key not in (PREDICATE if rule else READ):
            raise ValueError(f"Unsupported SQL operation: {node.key}")
        if isinstance(node, exp.Identifier) and not re.fullmatch(r"[A-Za-z_]\w*", node.name):
            raise ValueError("Invalid identifier")
        if isinstance(node, exp.Table) and (
            node.db or node.catalog or not isinstance(node.this, exp.Identifier)
            or node.name.lower() not in tables
        ):
            raise ValueError("Unknown relation")
        if rule and isinstance(node, exp.Column) and (
            node.table or node.name.lower() not in RULE_COLUMNS
        ):
            raise ValueError("Forbidden policy column")
        if rule and isinstance(node, exp.Predicate):
            if not isinstance(node.this, exp.Column) or not all(
                isinstance(child, (exp.Literal, exp.Null)) for child in list(node.iter_expressions())[1:]
            ):
                raise ValueError("Compare an allowed column to literal values only")
        if rule and isinstance(node, (exp.And, exp.Or, exp.Not, exp.Paren)):
            if not all(isinstance(child, BOOLEAN_NODES) for child in node.iter_expressions()):
                raise ValueError("Every logical branch needs a predicate")
    return tree.sql(dialect="duckdb")


def json_value(value):
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    if isinstance(value, Decimal):
        return float(value)
    if isinstance(value, list):
        return [json_value(x) for x in value]
    if isinstance(value, dict):
        return {k: json_value(v) for k, v in value.items()}
    return value


class RiskTools:
    def __init__(self, db: duckdb.DuckDBPyConnection, t_block: float,
                 t_stepup: float | None = None, friction: float = .12, *,
                 economics: Economics | None = None):
        self.t_stepup = t_block if t_stepup is None else t_stepup
        if not 0 <= self.t_stepup <= t_block <= 1:
            raise ValueError("Invalid policy parameters")
        self.economics = economics or Economics(friction=friction)
        self.friction = self.economics.friction
        self.db, self.t_block = db, t_block

    def _rows(self, query: str, params=None) -> list[dict]:
        cursor = self.db.execute(query, params)
        columns = [col[0] for col in cursor.description]
        return [json_value(dict(zip(columns, row))) for row in cursor.fetchall()]

    @validate_call
    def run_readonly_sql(self, query: str) -> list[dict]:
        sql = guarded_sql(query, rule=False)
        return self._rows(f"SELECT * FROM ({sql}) AS result LIMIT 200")

    @validate_call
    def dimension_attribution(
        self, target_date: str, baseline_days: Annotated[int, Field(ge=1, le=90)] = 7
    ) -> list[dict]:
        return self._rows("""
            WITH slices AS (
                SELECT txn_date = $day AS incident, dim, coalesce(val, '(missing)') AS category,
                       txn_cnt, fraud_cnt, fraud_loss_amt
                FROM ads_risk_daily_slice,
                LATERAL (VALUES ('ProductCD', ProductCD), ('card4', card4), ('card6', card6),
                                ('DeviceType', DeviceType), ('amt_bucket', amt_bucket)) v(dim, val)
                WHERE txn_date BETWEEN $day - $days::INTEGER AND $day
            ), totals AS (
                SELECT dim, category,
                       sum(if(incident, fraud_loss_amt, 0)) AS loss,
                       sum(if(incident, 0, fraud_loss_amt)) / $days AS baseline_loss,
                       sum(if(incident, fraud_cnt, 0)) / nullif(sum(if(incident, txn_cnt, 0)), 0) AS rate,
                       sum(if(incident, 0, fraud_cnt)) / nullif(sum(if(incident, 0, txn_cnt)), 0) AS baseline_rate
                FROM slices GROUP BY dim, category
            )
            SELECT *, loss - baseline_loss AS loss_delta, rate / nullif(baseline_rate, 0) AS rate_lift,
                   100 * (loss - baseline_loss) /
                     nullif(sum(loss - baseline_loss) OVER (
                         PARTITION BY dim ORDER BY category
                         ROWS BETWEEN UNBOUNDED PRECEDING AND UNBOUNDED FOLLOWING
                     ), 0) AS contribution_pct
            FROM totals ORDER BY loss_delta DESC, dim, category
        """, {"day": date.fromisoformat(target_date), "days": baseline_days})

    @validate_call
    def fetch_top_risk_entities(
        self, target_date: str, limit: Annotated[int, Field(ge=1, le=30)] = 10
    ) -> list[dict]:
        return self._rows("""
            WITH entities AS (
                SELECT kind, entity, count(*) AS txn_cnt, sum(isFraud) AS fraud_cnt,
                       sum(TransactionAmt * isFraud) AS loss,
                       max(uid_cnt_1h) AS peak_uid_1h, max(dev_distinct_cards_24h) AS peak_cards_24h,
                       max(card_distinct_devs_7d) AS peak_devs_7d,
                       count(DISTINCT card1) AS cards, count(DISTINCT device_key) AS devices,
                       list(struct_pack(id := TransactionID, ts := txn_ts, amount := TransactionAmt,
                            card := card1, device := DeviceInfo)
                            ORDER BY txn_ts, TransactionID)[:5] AS trail
                FROM dws_txn_features,
                     LATERAL (VALUES ('uid', uid), ('device_key', device_key)) v(kind,entity)
                WHERE txn_ts::DATE = ? AND entity IS NOT NULL
                GROUP BY kind, entity
            )
            SELECT * FROM entities
            QUALIFY row_number() OVER (PARTITION BY kind ORDER BY fraud_cnt DESC, loss DESC, entity) <= ?
            ORDER BY kind, fraud_cnt DESC, loss DESC, entity
        """, [date.fromisoformat(target_date), limit])

    @validate_call
    def detect_fraud_rings(
        self, target_date: str, window_days: Annotated[int, Field(ge=1, le=31)] = 3,
        limit: Annotated[int, Field(ge=1, le=30)] = 5
    ) -> dict:
        result = detect_rings(self.db, date.fromisoformat(target_date), window_days)
        result["rings"] = result["rings"][:limit]
        return result

    @validate_call
    def backtest_policy_rule(
        self, where_clause: str, eval_split: Literal["oot"] = "oot",
        current_t_block: Annotated[float, Field(ge=0, le=1)] | None = None,
        incident_date: str | None = None,
    ) -> dict:
        predicate = guarded_sql(where_clause, rule=True)
        block = self.t_block if current_t_block is None else current_t_block
        result = self._replay(predicate, block)
        if incident_date is None:
            return result
        # Isolate the contiguous run of alerts containing the investigated date.
        start = end = date.fromisoformat(incident_date)
        alerts = {row[0] for row in self.db.execute(
            "SELECT txn_date FROM ads_risk_daily_monitor WHERE is_anomaly_spike"
        ).fetchall()}
        if start not in alerts:
            raise ValueError("Expected a detected spike date")
        day = timedelta(days=1)
        while start - day in alerts:
            start -= day
        while end + day in alerts:
            end += day
        result["incident_window"] = [start.isoformat(), end.isoformat()]
        for name, condition in (("incident", "BETWEEN"), ("outside", "NOT BETWEEN")):
            period = self._replay(predicate, block, f"WHERE txn_ts::DATE {condition} ? AND ?", [start, end])
            result[name] = {key: period[key] for key in (
                "hit_cnt", "tp_cnt", "fp_cnt", "precision", "expected_incremental_net_savings",
                "expected_incremental_good_dropoffs", "txn_cnt",
            )}
        return result

    def _replay(self, predicate, block, date_filter="", dates=()):
        rows = self.db.execute(f"""
            WITH labeled AS (
                SELECT isFraud, TransactionAmt::DECIMAL(18,3) AS amount, ({predicate}) AS hit,
                       CASE WHEN score >= ? THEN 'AUTO_DECLINE'
                            WHEN score >= ? THEN 'STEP_UP_CHALLENGE'
                            ELSE 'AUTO_APPROVE' END AS tier
                FROM oot_scored {date_filter}
            )
            SELECT tier, count(*), count(*) FILTER (WHERE isFraud=0),
                   count(*) FILTER (WHERE hit AND isFraud=0),
                   count(*) FILTER (WHERE hit AND isFraud=1),
                   sum(if(hit AND isFraud=0, amount, 0)),
                   sum(if(hit AND isFraud=1, amount, 0))
            FROM labeled GROUP BY tier
        """, [block, self.t_stepup, *dates]).fetchall()
        tiers = ("AUTO_APPROVE", "STEP_UP_CHALLENGE", "AUTO_DECLINE")
        totals = dict.fromkeys(tiers, 0)
        matched = {tier: dict(txn_cnt=0, good_cnt=0, fraud_cnt=0, good_gmv=0, fraud_amt=0)
                   for tier in tiers}
        for tier, _, good, fp, tp, gmv, loss in rows:
            totals[tier] = good
            matched[tier] = dict(txn_cnt=fp + tp, good_cnt=fp, fraud_cnt=tp,
                                 good_gmv=gmv, fraud_amt=loss)
        good = sum(totals.values())
        if not good and not date_filter:
            raise ValueError("An approval rate requires good transactions")
        approve, step, decline = (matched[tier] for tier in tiers)
        p = self.economics
        friction, catch, cost, margin, floor = (Decimal(str(v)) for v in
            (p.friction, p.catch, p.cost, p.margin, p.min_approval))
        # Only the fraction that would have cleared the challenge is newly lost or saved.
        drops = approve["good_cnt"] + step["good_cnt"] * (1 - friction)
        saved = approve["fraud_amt"] + step["fraud_amt"] * (1 - catch)
        lost = (approve["good_gmv"] + step["good_gmv"] * (1 - friction)) * margin
        fees = -step["txn_cnt"] * cost
        before = totals["AUTO_APPROVE"] + totals["STEP_UP_CHALLENGE"] * (1 - friction)
        combined = (before - drops) / good if good else None
        inc_tp = approve["fraud_cnt"] + step["fraud_cnt"]
        inc_fp = approve["good_cnt"] + step["good_cnt"]
        inc_amt = approve["fraud_amt"] + step["fraud_amt"]
        tp, fp = inc_tp + decline["fraud_cnt"], inc_fp + decline["good_cnt"]
        return json_value(dict(
            txn_cnt=sum(row[1] for row in rows),
            hit_cnt=tp + fp, tp_cnt=tp, fp_cnt=fp, precision=tp / (tp + fp) if tp + fp else None,
            fraud_loss_saved=inc_amt + decline["fraud_amt"],
            good_gmv_blocked=sum(t["good_gmv"] for t in matched.values()),
            by_disposition=matched, incremental_tp=inc_tp, incremental_fp=inc_fp,
            incremental_loss_saved=inc_amt, incremental_blocked_good_txns=inc_fp,
            expected_incremental_good_dropoffs=drops, expected_incremental_fraud_amt_saved=saved,
            expected_incremental_good_margin_lost=lost, stepup_fee_delta=fees,
            expected_incremental_net_savings=saved - lost - fees,
            good_txns=good, baseline_expected_approved=before,
            approval_rate_delta=-drops / good if good else None, combined_approval=combined,
            combined_good_approval_rate=combined, meets_approval_floor=combined is not None and combined >= floor,
            economics=p.model_dump(),
        ))
