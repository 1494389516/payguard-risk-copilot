import json
from pathlib import Path

import duckdb
import lightgbm as lgb
import numpy as np
import pandas as pd
from matplotlib.dates import DateFormatter
from matplotlib.figure import Figure
from matplotlib.patches import Patch
from matplotlib.ticker import PercentFormatter
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve

STATIC = """TransactionAmt ProductCD card1 card2 card3 card4 card5 card6 addr1 addr2
            P_emaildomain DeviceType DeviceInfo C1 C2 D1""".split()
CATEGORIES = STATIC[1:13]
HISTORY = """uid_cnt_10m uid_amt_10m uid_cnt_1h uid_amt_1h uid_cnt_24h uid_amt_24h
             uid_cnt_7d uid_amt_7d secs_since_prev_uid_txn uid_amt_ratio_7d uid_amt_zscore_7d
             dev_distinct_cards_24h card_distinct_devs_7d email_addr_distinct_uids_24h
             uid_confirmed_fraud_cnt_30d""".split()
DELAY = pd.Timedelta(days=7)


def split_oot(frame: pd.DataFrame) -> tuple[pd.DataFrame, ...]:
    frame = frame.sort_values(["txn_ts", "TransactionID"])
    if frame.txn_ts.isna().any() or not frame.TransactionID.is_unique:
        raise ValueError("Invalid timestamp or overlapping transaction IDs")
    # Keep an entire timestamp on the later side of each cut.
    a, b = [frame.txn_ts.searchsorted(frame.txn_ts.iloc[int(len(frame) * q)])
            for q in (.70, .85)]
    train, val, oot = frame.iloc[:a], frame.iloc[a:b], frame.iloc[b:]
    assert train.txn_ts.max() < val.txn_ts.min() <= val.txn_ts.max() < oot.txn_ts.min()
    return train, val, oot


def evaluate(y: pd.Series, scores: np.ndarray) -> dict:
    fpr, tpr, _ = roc_curve(y, scores, drop_intermediate=False)
    i, j = [np.flatnonzero(fpr <= rate)[-1] for rate in (.005, .01)]
    tp, fp = tpr[j] * y.sum(), fpr[j] * (len(y) - y.sum())
    return {
        "roc_auc": float(roc_auc_score(y, scores)),
        "pr_auc": float(average_precision_score(y, scores)),
        "ks": float(max(tpr - fpr)),
        "recall_at_fpr_0.005": float(tpr[i]),
        "recall_at_fpr_0.01": float(tpr[j]),
        "precision_at_fpr_0.01": float(tp / (tp + fp)) if tp + fp else 0.,
    }


def plot_spikes(daily, reports):
    fig = Figure(figsize=(11, 5.4))
    fig.subplots_adjust(left=.08, right=.92, bottom=.12, top=.72)
    ax = fig.subplots()
    right = ax.twinx()
    blue, red, ink = "#659fc4", "#c64b00", "#102e49"
    dates = daily.txn_date
    spikes = daily[daily.is_anomaly_spike]
    peak = (spikes if not spikes.empty else daily).nlargest(1, "fraud_rate").iloc[0]
    fig.text(.02, .94, "Global score stability can hide local fraud spikes",
             color=ink, fontsize=17, weight="bold")
    fig.text(.02, .86, f"{peak.txn_date:%Y-%m-%d}     /     Fraud rate {peak.fraud_rate:.2%}"
             f"     /     Trailing 3-day PSI {peak.psi:.5f}     /     Review threshold 0.10",
             fontsize=12, color=ink)
    ax.axvspan(peak.txn_date - pd.Timedelta(hours=12), peak.txn_date + pd.Timedelta(hours=12),
               color="#fff0d6")
    ax.bar(dates, daily.fraud_rate, color=np.where(daily.is_anomaly_spike, red, blue), width=.68)
    line, = right.plot(dates, daily.psi, "--o", color=ink, ms=6, lw=2,
                       markeredgecolor="white", label="Trailing 3-day PSI")
    right.scatter(peak.txn_date, peak.psi, s=88, c=ink, edgecolors="white", lw=1.6, zorder=5)
    for level in (.10, .25):
        right.axhline(level, ls=":", color=ink, alpha=.65)
    # Keep both zero baselines aligned with room for markers at near-zero PSI.
    psi_top = max(.30, daily.psi.max() * 1.24)
    rate_top = max(.01, daily.fraud_rate.max() * 1.15)
    right.set_ylim(-.04 * psi_top, psi_top)
    right.set_ylabel("Score PSI vs. training", color=ink)
    ax.set_ylim(-.04 * rate_top, rate_top)
    ax.set_ylabel("Daily fraud rate")
    ax.set_xlim(dates.min() - pd.Timedelta(hours=14), dates.max() + pd.Timedelta(hours=14))
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=1))
    stride = max(1, int(np.ceil(len(dates) / 14)))
    offset = dates.tolist().index(peak.txn_date) % stride
    ax.set_xticks(dates.iloc[offset::stride])
    ax.xaxis.set_major_formatter(DateFormatter("%m/%d"))
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#dde5ed", lw=.7)
    fig.legend([Patch(color=blue), Patch(color=red), line, right.lines[1]],
               ["Daily fraud rate", "Alert day", "Trailing 3-day PSI", "PSI: 0.10 / 0.25"],
               loc="lower left", bbox_to_anchor=(.01, .735), ncol=4, frameon=False)
    for axis in (ax, right):
        axis.spines[:].set_visible(False)
        axis.tick_params(length=0, pad=7, colors=ink)
    fig.savefig(reports / "psi_vs_daily_spike.png", dpi=300, bbox_inches="tight", pad_inches=.18)


def psi_monitor(reference, scores, timestamps, daily, reports: Path) -> dict:
    cuts = np.unique(np.quantile(reference, np.arange(1, 10) / 10))
    # Tree scores often tie at the minimum; do not manufacture an empty first bin.
    cuts = cuts[cuts > reference.min()]

    def distribution(values):
        counts = np.histogram(values, bins=np.r_[-np.inf, cuts, np.inf])[0]
        return (counts + .5) / (counts.sum() + .5 * len(counts))

    expected = distribution(reference)
    def psi(values):
        actual = distribution(values)
        return float(np.sum((actual - expected) * np.log(actual / expected)))

    series = pd.Series(scores, index=timestamps)
    buckets = {str(start.date()): psi(values) for start, values in series.resample("3D") if len(values)}
    daily["psi"] = [psi(series[(series.index >= day - pd.Timedelta(days=2)) &
                               (series.index < day + pd.Timedelta(days=1))]) for day in daily.txn_date]
    plot_spikes(daily, reports)
    fig = Figure(figsize=(10, 4.5), layout="constrained")
    ax = fig.subplots()
    starts = pd.to_datetime(list(buckets))
    values = list(buckets.values())
    bars = ax.bar(starts, values, color="#0072b2", width=1.95)
    bars[int(np.argmax(values))].set_color("#163956")
    ax.set_xticks(starts[::int(np.ceil(len(buckets) / 10))])
    if len(buckets) <= 12:
        ax.bar_label(bars, fmt="%.5f", padding=5, color="#102e49", fontsize=9,
                     bbox=dict(facecolor="white", edgecolor="none", pad=1))
    ax.xaxis.set_major_formatter(DateFormatter("%m/%d"))
    ax.set_ylim(0, max(.115, max(values) * 1.25))
    ax.axhline(.10, ls="--", color="#bd4900", label="Review threshold: 0.10")
    ax.set(xlabel="Out-of-time window start (non-overlapping, 3 days)", ylabel="Population stability index")
    ax.set_title("Score drift vs. training", loc="left", weight="bold", pad=16,
                 color="#102e49", fontsize=16)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=7)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#dde5ed", lw=.7)
    ax.legend(frameon=False, loc="lower right", bbox_to_anchor=(1, 1))
    fig.savefig(reports / "psi_monitor.png", dpi=300, bbox_inches="tight", pad_inches=.18)
    return {"cuts": cuts.tolist(), "reference": expected.tolist(), "buckets": buckets,
            "rolling_3d": dict(zip(daily.txn_date.dt.strftime("%Y-%m-%d"), daily.psi))}


def train_models(db: duckdb.DuckDBPyConnection, reports: Path, audit: dict) -> dict:
    data = db.execute(f"""SELECT TransactionID, txn_ts, isFraud, {','.join(STATIC + HISTORY)}
                          FROM dws_txn_features""").df()
    train, val, oot = split_oot(data)
    fit = train[train.txn_ts + DELAY <= val.txn_ts.min()]
    stop = val[val.txn_ts + DELAY <= oot.txn_ts.min()]
    splits = {"train": train, "val": val, "oot": oot, "fit": fit, "early_stop": stop}
    if any(part.isFraud.nunique() != 2 for part in splits.values()):
        raise ValueError("Each mature split needs both classes; check data span and label delay")
    metrics = {"audit": audit, "splits": {
        key: {"rows": len(part), "start": str(part.txn_ts.min()), "end": str(part.txn_ts.max())}
        for key, part in splits.items()
    }}
    for col in CATEGORIES:
        data[col] = pd.Categorical(data[col], categories=fit[col].dropna().unique())

    for name, features in (("M0_static", STATIC), ("M1_full_sql", STATIC + HISTORY)):
        def matrix(part):
            return data.loc[part.index, features]

        model = lgb.LGBMClassifier(
            n_estimators=350, learning_rate=.045, num_leaves=23, min_child_samples=50,
            reg_lambda=2, random_state=42, deterministic=True, force_col_wise=True,
            n_jobs=4, verbosity=-1,
        )
        model.fit(matrix(fit), fit.isFraud, eval_X=matrix(stop), eval_y=stop.isFraud,
                  eval_metric="average_precision",
                  callbacks=[lgb.early_stopping(30, first_metric_only=True, verbose=False)])
        val_scores = model.predict_proba(matrix(val))[:, 1]
        scores = model.predict_proba(matrix(oot))[:, 1]
        metrics[name] = {"best_iteration": model.best_iteration_,
                         "val": evaluate(val.isFraud, val_scores),
                         "oot": evaluate(oot.isFraud, scores)}
    gain = model.booster_.feature_importance(importance_type="gain")
    metrics["top15_gain"] = dict(sorted(zip(features, gain.tolist()),
                                       key=lambda x: -x[1])[:15])
    for split, part, predictions in (("val", val, val_scores), ("oot", oot, scores)):
        values = pd.DataFrame({"TransactionID": part.TransactionID, "score": predictions})
        if split == "val":
            values["label_mature"] = part.txn_ts + DELAY <= oot.txn_ts.min()
        db.register("predictions", values)
        db.execute(f"""CREATE OR REPLACE TABLE {split}_scored AS
                       SELECT * FROM dws_txn_features JOIN predictions USING (TransactionID)""")
        db.unregister("predictions")
    daily = db.sql("""SELECT txn_date, fraud_rate, is_anomaly_spike FROM ads_risk_daily_monitor
                      WHERE txn_date >= (SELECT min(txn_ts)::DATE FROM oot_scored)
                      ORDER BY txn_date""").df()
    metrics["psi"] = psi_monitor(model.predict_proba(matrix(train))[:, 1],
                                 scores, oot.txn_ts, daily, reports)
    (reports / "model_metrics.json").write_text(json.dumps(metrics, indent=2, allow_nan=False))
    return metrics
