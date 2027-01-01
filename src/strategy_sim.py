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


class Portfolio:
    """Sorted score cutoffs, with integer prefix sums in thousandths of a dollar."""

    def __init__(self, data, params):
        self.params = params
        self.scores = data.score.to_numpy()
        fraud = data.isFraud.to_numpy(dtype=np.int64)
        amount = np.rint(data.TransactionAmt.to_numpy() * 1000).astype(np.int64)
        stats = np.column_stack((fraud, 1 - fraud, amount * fraud, amount * (1 - fraud)))
        self.prefix = np.vstack((np.zeros(4, dtype=np.int64), np.cumsum(stats, axis=0)))

    def evaluate(self, step, block):
        p = self.params
        lower, upper = self.scores.searchsorted([step, block])
        total = self.prefix[-1]
        denied = total - self.prefix[upper]
        gray = self.prefix[upper] - self.prefix[lower]
        saved = (denied[2] + p.catch * gray[2]) / 1000
        lost = (denied[3] + p.friction * gray[3]) * p.margin / 1000
        cost = (upper - lower) * p.cost
        approval = float(1 - (denied[1] + p.friction * gray[1]) / total[1])
        return dict(
            t_stepup=float(step), t_block=float(block), approval_rate=approval,
            meets_approval_floor=approval >= p.min_approval,
            fraud_dollar_capture=float(saved * 1000 / total[2]),
            fraud_count_recall=float((denied[0] + p.catch * gray[0]) / total[0]),
            fraud_loss_prevented=float(saved), good_margin_lost=float(lost),
            stepup_cost=float(cost), net_saved_value=float(saved - lost - cost),
            auto_decline=int(len(self.scores) - upper), step_up_challenge=int(upper - lower),
            auto_approve=int(lower),
        )


def sweep(db: duckdb.DuckDBPyConnection, params: Economics) -> tuple[list, list]:
    data = db.sql("""SELECT score, isFraud, TransactionAmt FROM val_scored WHERE label_mature
                     ORDER BY score, TransactionID""").df()
    val = Portfolio(data, params)
    grid = np.unique(np.r_[0, np.geomspace(.001, 1, 110),
                           data.score.quantile(np.linspace(.8, .999, 70))])
    hard, stepped = [], []
    for b, block in enumerate(grid):
        hard.append(val.evaluate(block, block))
        for step in grid[:b]:
            point = val.evaluate(step, block)
            if point["step_up_challenge"]:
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
    fig = Figure(figsize=(11, 5), layout="constrained")
    axes = fig.subplots(1, 2)
    fig.suptitle("Payment approval vs fraud capture", fontsize=16, color="#193856", weight="bold")
    left = min(floor - .025, min(g[-1]["approval_rate"] for g in groups) - .003)
    for label, color, points, pick, blind in groups:
        edge = frontier(points)
        axes[0].plot([p["approval_rate"] for p in edge], [p["fraud_dollar_capture"] for p in edge],
                     lw=2, color=color, label=label)
        for ax, pt in zip(axes, (pick, blind)):
            ax.scatter(pt["approval_rate"], pt["fraud_dollar_capture"], s=115, color=color,
                       label=f"{label}: {pt['fraud_dollar_capture']:.2%}" if ax == axes[1] else None,
                       edgecolors="white", zorder=4)
    for ax, title in zip(axes, ("Validation  /  select on mature labels", "Blind OOT  /  frozen thresholds")):
        ax.axvline(floor, color="#526579", ls="--", label=f"Floor: {floor:.1%}")
        ax.set(xlim=(left, 1.002), xlabel="Good payment approval", title=title)
        for axis in (ax.xaxis, ax.yaxis):
            axis.set_major_formatter(PercentFormatter(1, decimals=1))
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(alpha=.15)
        ax.locator_params(axis="x", nbins=5)
        ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(0, -.16), fontsize=9)
    axes[0].set_ylabel("Fraud dollars captured")
    axes[1].margins(y=.35)
    fig.savefig(reports / "tradeoff_curve.png", dpi=200)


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

    base_val = pick(hard)
    # A constant score may leave no feasible non-empty challenge tier.
    step_val = pick(stepped) if any(p["meets_approval_floor"] for p in stepped) else base_val
    blind = Portfolio(db.sql("""SELECT score, isFraud, TransactionAmt FROM oot_scored
                                ORDER BY score, TransactionID""").df(), params)
    baseline, recommended = [blind.evaluate(p["t_stepup"], p["t_block"]) for p in (base_val, step_val)]
    plot_tradeoff([("Hard block", "#d45732", hard, base_val, baseline),
                   ("Step-up + block", "#007a77", stepped, step_val, recommended)],
                  params.min_approval, reports)
    summary = dict(parameters=params.model_dump(), selection_split="val_scored:label_mature",
                   validation={"hard_block": base_val, "recommended": step_val},
                   evaluation_split="oot_scored", hard_block=baseline, recommended=recommended,
                   task_count=export_tasks(db, reports, recommended))
    (reports / "strategy_summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False))
    return summary
