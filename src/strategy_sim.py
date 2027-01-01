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
    fig = Figure(figsize=(11.5, 5.8))
    fig.subplots_adjust(left=.08, right=.98, top=.71, bottom=.29, wspace=.28)
    axes = fig.subplots(1, 2)
    base, policy = [g[-1] for g in groups]
    delta = policy["net_saved_value"] - base["net_saved_value"]
    capture = 100 * (policy["fraud_dollar_capture"] - base["fraud_dollar_capture"])
    approval = 100 * (policy["approval_rate"] - base["approval_rate"])
    ink = "#102e49"
    fig.text(.02, .94, "Payment approval vs. fraud capture", fontsize=17, color=ink, weight="bold")
    fig.text(.02, .845, f"3-tier vs. 2-tier on OOT    |    Net savings {'+' if delta >= 0 else '-'}${abs(delta):,.2f}"
             f"    |    Capture {capture:+.2f} pp    |    Approval {approval:+.2f} pp",
             fontsize=11, weight="bold", color=ink, bbox=dict(fc="#e4f3fa", ec="none", pad=7))
    frontier_points = []
    for (label, color, points, pick, blind), marker in zip(groups, ("s", "o")):
        edge = frontier(points)
        frontier_points.extend(edge)
        frontier_points.append(pick)
        axes[0].plot([p["approval_rate"] for p in edge], [p["fraud_dollar_capture"] for p in edge],
                     lw=2, color=color)
        for ax, pt in zip(axes, (pick, blind)):
            ax.scatter(pt["approval_rate"], pt["fraud_dollar_capture"], marker=marker,
                       s=112 if marker == "s" else 74, color=color, edgecolors="white", zorder=4,
                       label=f"{label}   {pt['approval_rate']:.3%} approval / {pt['fraud_dollar_capture']:.3%} capture")
    for ax, title, index in zip(axes, ("Validation frontiers", "Blind OOT  /  thresholds frozen on validation"),
                                (-2, -1)):
        rates = [floor, *(g[index]["approval_rate"] for g in groups)]
        pad = max(.001, (max(rates) - min(rates)) * .55)
        ax.axvline(floor, color="#495668", ls="--", lw=1.5, label=f"Good approval floor: {floor:.1%}")
        ax.set(xlim=(min(rates) - pad, max(rates) + pad), xlabel="Good approval rate")
        ax.set_title(title, loc="left", pad=12, fontsize=12, color=ink, weight="bold")
        for axis in (ax.xaxis, ax.yaxis):
            axis.set_major_formatter(PercentFormatter(1, decimals=2))
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=6, labelsize=9)
        ax.grid(color="#dde5ed", lw=.7)
        ax.locator_params(axis="both", nbins=5)
        ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(0, -.22), fontsize=9.5)
    left, right = axes[0].get_xlim()
    visible = [p["fraud_dollar_capture"] for p in frontier_points if left <= p["approval_rate"] <= right]
    margin = max(.005, (max(visible) - min(visible)) * .2)
    axes[0].set_ylim(min(visible) - margin, max(visible) + margin)
    axes[0].set_ylabel("Fraud dollars captured")
    axes[1].margins(y=.35)
    fig.savefig(reports / "tradeoff_curve.png", dpi=300, bbox_inches="tight", pad_inches=.18)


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


def daily_sensitivity(db, hard, params):
    """Compare the same payments under both frozen policies, resampling whole days."""
    rows = db.execute("""
        WITH flows AS (
            SELECT txn_ts::DATE AS day, decision, score, isFraud,
                   IF(isFraud=1, TransactionAmt, -? * TransactionAmt) AS block_value,
                   IF(isFraud=1, ? * TransactionAmt, -? * TransactionAmt) - ? AS verify_value
            FROM oot_decisions
        )
        SELECT day, count(*), sum(
            CASE decision WHEN 'AUTO_DECLINE' THEN block_value
                          WHEN 'STEP_UP_CHALLENGE' THEN verify_value ELSE 0 END
            - IF(score >= ?, block_value, 0)) AS uplift,
            1 - avg(CASE decision WHEN 'AUTO_DECLINE' THEN 1
                                  WHEN 'STEP_UP_CHALLENGE' THEN ? ELSE 0 END)
                FILTER (WHERE isFraud=0) AS approval
        FROM flows GROUP BY day ORDER BY day
    """, [params.margin, params.catch, params.margin * params.friction, params.cost,
          hard["t_block"], params.friction]).fetchall()
    delta = np.array([float(row[2]) for row in rows])
    rng = np.random.default_rng(42)
    samples = rng.choice(delta, size=(4000, len(delta))).sum(axis=1)
    return {
        "days": [{"date": str(day), "transactions": n, "net_delta": float(value),
                  "approval_rate": approval} for day, n, value, approval in rows],
        "days_below_floor": sum(r[3] is not None and r[3] < params.min_approval for r in rows),
        "net_delta": float(delta.sum()),
        "day_bootstrap_p025_p975": np.quantile(samples, [.025, .975]).tolist(),
    }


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
    plot_tradeoff([("2-tier", "#bd4900", hard, base_val, baseline),
                   ("3-tier", "#0072b2", stepped, step_val, recommended)],
                  params.min_approval, reports)
    summary = dict(parameters=params.model_dump(), selection_split="val_scored:label_mature",
                   validation={"hard_block": base_val, "recommended": step_val},
                   evaluation_split="oot_scored", hard_block=baseline, recommended=recommended,
                   task_count=export_tasks(db, reports, recommended))
    summary["sensitivity"] = daily_sensitivity(db, baseline, params)
    (reports / "strategy_summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False))
    return summary
