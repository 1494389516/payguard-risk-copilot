import json
from pathlib import Path

import duckdb
import lightgbm as lgb
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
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


def psi_monitor(reference, scores, timestamps, reports: Path) -> dict:
    cuts = np.unique(np.quantile(reference, np.arange(1, 10) / 10))
    # Tree scores often tie at the minimum; do not manufacture an empty first bin.
    cuts = cuts[cuts > reference.min()]

    def distribution(values):
        counts = np.histogram(values, bins=np.r_[-np.inf, cuts, np.inf])[0]
        return (counts + .5) / (counts.sum() + .5 * len(counts))

    expected = distribution(reference)
    buckets = {}
    for start, values in pd.Series(scores, index=timestamps).resample("3D"):
        if not len(values):
            continue
        actual = distribution(values)
        buckets[str(start.date())] = float(np.sum((actual - expected) * np.log(actual / expected)))
    fig = Figure(figsize=(8, 4), layout="constrained")
    ax = fig.subplots()
    ax.bar([d[5:] for d in buckets], list(buckets.values()), color="#147c77", width=.6)
    ax.axhline(.25, ls="--", color="#cc5533", label="Review threshold (0.25)")
    ax.set(title="Score drift | OOT vs training distribution",
           xlabel="Three-day bucket starting (MM-DD)", ylabel="Population Stability Index")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False)
    fig.savefig(reports / "psi_monitor.png", dpi=180)
    return {"cuts": cuts.tolist(), "reference": expected.tolist(), "buckets": buckets}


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
    metrics["psi"] = psi_monitor(model.predict_proba(matrix(train))[:, 1],
                                 scores, oot.txn_ts, reports)
    db.register("predictions", pd.DataFrame({"TransactionID": oot.TransactionID, "score": scores}))
    db.execute("""CREATE OR REPLACE TABLE oot_scored AS
                  SELECT f.*, p.score FROM dws_txn_features f JOIN predictions p USING (TransactionID)""")
    db.unregister("predictions")
    (reports / "model_metrics.json").write_text(json.dumps(metrics, indent=2, allow_nan=False))
    return metrics
