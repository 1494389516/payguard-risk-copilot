import re
from datetime import date, datetime
from decimal import Decimal
from typing import Annotated, Literal

import duckdb
import sqlglot
from pydantic import Field, validate_call
from sqlglot import exp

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
                 t_stepup: float | None = None, friction: float = .12):
        self.t_stepup = t_block if t_stepup is None else t_stepup
        if not 0 <= self.t_stepup <= t_block <= 1 or not 0 <= friction <= 1:
            raise ValueError("Invalid policy parameters")
        self.friction = friction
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
                     nullif(sum(loss - baseline_loss) OVER (PARTITION BY dim), 0) AS contribution_pct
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
                WHERE txn_ts::DATE = ?
                GROUP BY kind, entity
            )
            SELECT * FROM entities
            QUALIFY row_number() OVER (PARTITION BY kind ORDER BY fraud_cnt DESC, loss DESC, entity) <= ?
            ORDER BY kind, fraud_cnt DESC, loss DESC, entity
        """, [date.fromisoformat(target_date), limit])

    @validate_call
    def backtest_policy_rule(
        self, where_clause: str, eval_split: Literal["oot"] = "oot",
        current_t_block: Annotated[float, Field(ge=0, le=1)] | None = None
    ) -> dict:
        predicate = guarded_sql(where_clause, rule=True)
        block = self.t_block if current_t_block is None else current_t_block
        return self._rows(f"""
            WITH labeled AS (
                SELECT *, ({predicate}) AS hit, score < ? AS not_blocked FROM oot_scored
            )
            SELECT count(*) FILTER (WHERE hit) AS hit_cnt,
                   count(*) FILTER (WHERE hit AND isFraud=1) AS tp_cnt,
                   count(*) FILTER (WHERE hit AND isFraud=0) AS fp_cnt,
                   tp_cnt / nullif(hit_cnt, 0) AS precision,
                   sum(if(hit AND isFraud=1, TransactionAmt, 0)) AS fraud_loss_saved,
                   sum(if(hit AND isFraud=0, TransactionAmt, 0)) AS good_gmv_blocked,
                   count(*) FILTER (WHERE hit AND not_blocked AND isFraud=1) AS incremental_tp,
                   count(*) FILTER (WHERE hit AND not_blocked AND isFraud=0) AS incremental_fp,
                   sum(if(hit AND not_blocked AND isFraud=1, TransactionAmt, 0)) AS incremental_loss_saved,
                   -incremental_fp / nullif(count(*) FILTER (WHERE isFraud=0), 0) AS approval_rate_delta,
                   1 - avg(CASE WHEN hit OR NOT not_blocked THEN 1
                                WHEN score >= ? THEN ? ELSE 0 END)
                       FILTER (WHERE isFraud=0) AS combined_approval
            FROM labeled
        """, [block, self.t_stepup, self.friction])[0]
