import json
from pathlib import Path

import duckdb
import numpy as np
from jsonschema import Draft202012Validator, FormatChecker
from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter
from pydantic import BaseModel, Field

from src import ROOT


class Economics(BaseModel, frozen=True):
    catch: float = Field(.75, ge=0, le=1)
    friction: float = Field(.12, ge=0, le=1)
    cost: float = Field(.50, ge=0)
    margin: float = Field(.03, ge=0, le=1)
    min_approval: float = Field(.985, ge=0, le=1)


def sweep(db: duckdb.DuckDBPyConnection, params: Economics) -> tuple[list, list]:
    data = db.sql("""SELECT score, isFraud, TransactionAmt FROM oot_scored
                     ORDER BY score, TransactionID""").df()
    # Prefix sums make each tier evaluation independent of portfolio size.
    fraud = data.isFraud.to_numpy()
    amount = data.TransactionAmt.to_numpy()
    stats = np.column_stack((fraud, 1 - fraud, amount * fraud, amount * (1 - fraud)))
    prefix = np.vstack((np.zeros(4), np.cumsum(stats, axis=0)))
    total = prefix[-1]
    grid = np.unique(np.r_[0, np.geomspace(.001, 1, 110),
                           data.score.quantile(np.linspace(.8, .999, 70))])
    indices = np.searchsorted(data.score, grid)
    hard, stepped = [], []
    for b, upper in enumerate(indices):
        block = total - prefix[upper]
        for s, lower in enumerate(indices[:b + 1]):
            gray = prefix[upper] - prefix[lower]
            saved = block[2] + params.catch * gray[2]
            lost = (block[3] + params.friction * gray[3]) * params.margin
            cost = (upper - lower) * params.cost
            point = dict(
                t_stepup=float(grid[s]), t_block=float(grid[b]),
                approval_rate=float(1 - (block[1] + params.friction * gray[1]) / total[1]),
                fraud_dollar_capture=float(saved / total[2]),
                fraud_count_recall=float((block[0] + params.catch * gray[0]) / total[0]),
                fraud_loss_prevented=float(saved), good_margin_lost=float(lost),
                stepup_cost=float(cost), net_saved_value=float(saved - lost - cost),
                auto_decline=int(len(data) - upper), step_up_challenge=int(upper - lower),
                auto_approve=int(lower),
            )
            if b == s:
                hard.append(point)
            elif lower < upper:
                stepped.append(point)
    return hard, stepped


def frontier(points: list) -> list:
    best, result = -1, []
    for p in sorted(points, key=lambda r: (-r["approval_rate"], -r["fraud_dollar_capture"])):
        if p["fraud_dollar_capture"] > best:
            result.append(p)
            best = p["fraud_dollar_capture"]
    return result


def plot_tradeoff(groups, floor, reports):
    fig = Figure(figsize=(9, 5), layout="constrained")
    ax = fig.subplots()
    for label, color, points, pick in groups:
        edge = frontier(points)
        ax.plot([p["approval_rate"] for p in edge], [p["fraud_dollar_capture"] for p in edge],
                lw=2, color=color, label=label)
        ax.scatter(pick["approval_rate"], pick["fraud_dollar_capture"], s=120,
                   color=color, edgecolors="white", zorder=4)
    ax.axvline(floor, color="#526579", ls="--", label="Approval floor")
    ax.set(xlim=(floor - .03, 1.001), xlabel="Good payment approval",
           ylabel="Fraud dollars captured", title="OOT policy frontier  |  Dots: maximum feasible net savings")
    visible = [p["fraud_dollar_capture"] for _, _, group, _ in groups
               for p in frontier(group) if p["approval_rate"] >= floor - .03]
    ax.set_ylim(max(0, min(visible) - .03), min(1.01, max(visible) + .03))
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_formatter(PercentFormatter(1, decimals=1))
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(alpha=.15)
    ax.legend(frameon=False, loc="lower left")
    fig.savefig(reports / "tradeoff_curve.png", dpi=180)


def export_tasks(db, reports, pick):
    db.execute("""CREATE OR REPLACE TABLE oot_decisions AS
        SELECT *, CASE WHEN score >= ? THEN 'AUTO_DECLINE'
                       WHEN score >= ? THEN 'STEP_UP_CHALLENGE'
                       ELSE 'AUTO_APPROVE' END AS decision
        FROM oot_scored""", [pick["t_block"], pick["t_stepup"]])
    tasks = []
    for tid, day, amount, score, signals in db.sql("""
        SELECT TransactionID, txn_ts::DATE, TransactionAmt, score,
          list_filter([
             IF(uid_confirmed_fraud_cnt_30d > 0, 'uid_confirmed_fraud_cnt_30d>0', NULL),
             IF(uid_cnt_1h >= 1, 'uid_cnt_1h>=1', NULL),
             IF(dev_distinct_cards_24h >= 2, 'dev_distinct_cards_24h>=2', NULL),
             IF(uid_amt_ratio_7d >= 3, 'uid_amt_ratio_7d>=3', NULL),
             IF(uid_cnt_7d <= 1 AND TransactionAmt >= 300, 'uid_cnt_7d<=1 & amount>=300', NULL),
             IF(card_distinct_devs_7d >= 2, 'card_distinct_devs_7d>=2', NULL),
             IF(email_addr_distinct_uids_24h >= 1, 'email_addr_distinct_uids_24h>=1', NULL),
             IF(dev_distinct_cards_24h = 1, 'dev_distinct_cards_24h=1', NULL)
          ], x -> x IS NOT NULL)[:3]
        FROM oot_decisions WHERE decision='STEP_UP_CHALLENGE'
        ORDER BY TransactionAmt DESC, TransactionID LIMIT 20
    """).fetchall():
        tasks.append(dict(version=1, task_id=f"review:{tid}", type="STEP_UP_CHALLENGE",
                          TransactionID=tid, txn_date=str(day), amount=float(amount),
                          score=score, signals=signals))
    for day, n, rate, loss, z in db.sql("""
        SELECT txn_date, fraud_cnt, fraud_rate, fraud_loss_amt, fraud_rate_zscore
        FROM ads_risk_daily_monitor WHERE is_anomaly_spike ORDER BY txn_date
    """).fetchall():
        tasks.append(dict(version=1, task_id=f"spike:{day}", type="DAILY_ANOMALY_SPIKE",
                          txn_date=str(day), fraud_cnt=n, fraud_rate=rate,
                          fraud_loss_amt=float(loss), fraud_rate_zscore=z))
    schema = json.loads((ROOT / "schemas/investigation_task_v1.json").read_text())
    validator = Draft202012Validator(schema, format_checker=FormatChecker())
    for task in tasks:
        validator.validate(task)
    (reports / "investigation_tasks.jsonl").write_text(
        "".join(json.dumps(t, allow_nan=False) + "\n" for t in tasks))
    return len(tasks)


def simulate(db, reports: Path, params: Economics = Economics()) -> dict:
    hard, stepped = sweep(db, params)

    def pick(points):
        return max((p for p in points if p["approval_rate"] >= params.min_approval),
                   key=lambda p: (p["net_saved_value"], p["approval_rate"]))

    baseline, recommended = pick(hard), pick(stepped)
    plot_tradeoff([("Hard block", "#d45732", hard, baseline),
                   ("Step-up + block", "#007a77", stepped, recommended)],
                  params.min_approval, reports)
    summary = dict(parameters=params.model_dump(), hard_block=baseline, recommended=recommended,
                   task_count=export_tasks(db, reports, recommended))
    (reports / "strategy_summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False))
    return summary
