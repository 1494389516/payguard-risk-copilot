"""Retrospective entity linkage. Labels and model scores never create edges."""

from collections import Counter, defaultdict
from datetime import date, timedelta
from math import fsum, isfinite

import duckdb

LINK_HOURS = 6.0
KEYS = ("device_key", "uid", "card1", "email_addr")
NOTICE = "共享键仅用于关联调查，不能证明同一自然人、法律身份或共同欺诈。"


class UnionFind:
    def __init__(self, n: int):
        self.parent = list(range(n))
        self.size = [1] * n

    def root(self, i: int) -> int:
        while i != self.parent[i]:
            self.parent[i] = self.parent[self.parent[i]]
            i = self.parent[i]
        return i

    def union(self, a: int, b: int) -> None:
        a, b = self.root(a), self.root(b)
        if a == b:
            return
        if self.size[a] < self.size[b]:
            a, b = b, a
        self.parent[b] = a
        self.size[a] += self.size[b]


def detect_rings(db: duckdb.DuckDBPyConnection, target_date: date | None = None,
                 window_days: int = 3, min_txns: int = 5, max_key_txns: int = 50,
                 max_fanout: int = 12, link_hours: float | None = LINK_HOURS) -> dict:
    """Full OOT by default; incident windows include unscored transactions at OOT boundaries."""
    if not 1 <= window_days <= 31 or min_txns < 2 or max_key_txns < 2 or max_fanout < 2:
        raise ValueError("Invalid graph window or component limits")
    if link_hours is not None and (not isfinite(link_hours) or link_hours <= 0):
        raise ValueError("link_hours must be positive and finite, or None")
    if target_date is None:
        source = "FROM oot_scored t"
        args = []
        window = "OOT"
    else:
        start = target_date - timedelta(days=window_days // 2)
        end = start + timedelta(days=window_days)
        source = """FROM dws_txn_features t LEFT JOIN
                    (SELECT TransactionID, score FROM oot_scored) p USING (TransactionID)
                    WHERE t.txn_ts >= ? AND t.txn_ts < ?"""
        args = [start, end]
        window = f"{start} / {end - timedelta(days=1)}"
    rows = db.execute(f"""
        SELECT t.TransactionID, t.device_key, t.uid, t.card1, t.email_addr, t.isFraud,
               t.TransactionAmt::DECIMAL(18,3), score,
               concat_ws(' / ', coalesce(t.ProductCD, '?'), coalesce(t.card4, '?'),
                         coalesce(t.DeviceType, '?')), epoch(t.txn_ts)
        {source} ORDER BY t.txn_ts, t.TransactionID
    """, args).fetchall()
    forest = UnionFind(len(rows))
    skipped = {}
    # Count before linking: even the first transactions of an oversized hub must not merge.
    for col, key in enumerate(KEYS, 1):
        freq = Counter(row[col] for row in rows if row[col] is not None)
        hubs = {v for v, n in freq.items() if n > max_key_txns}
        # Even low-traffic device/address proxies can bridge many unrelated cards.
        # A card proxy can itself span many composite users.
        counterpart = KEYS.index("uid" if key == "card1" else "card1") + 1
        neighbors = defaultdict(set)
        for row in rows:
            value = row[col]
            if freq[value] > max_fanout and value not in hubs and row[counterpart] is not None:
                neighbors[value].add(row[counterpart])
                if len(neighbors[value]) > max_fanout:
                    hubs.add(value)
        skipped[key] = len(hubs)
        # Rows are chronological: a shared key links neighbours in time, not a whole address book.
        last = {}
        for i, row in enumerate(rows):
            value = row[col]
            if value is None or value in hubs:
                continue
            j = last.get(value)
            if j is not None and (link_hours is None or row[9] - rows[j][9] <= link_hours * 3600):
                forest.union(i, j)
            last[value] = i

    groups = defaultdict(list)
    for i, row in enumerate(rows):
        root = forest.root(i)
        if forest.size[root] >= min_txns:
            groups[root].append(row)
    rings = []
    for group in groups.values():
        keys = {key: Counter(r[col] for r in group if r[col] is not None)
                for col, key in enumerate(KEYS, 1)}
        if max(len(keys["uid"]), len(keys["card1"])) < 2:
            continue
        frauds = sum(r[5] for r in group)
        scores = [r[7] for r in group if r[7] is not None]
        rings.append({
            "ring_id": f"R-{min(r[0] for r in group)}", "txn_cnt": len(group),
            "span_seconds": int(group[-1][9] - group[0][9]),
            "distinct_uids": len(keys["uid"]), "distinct_devices": len(keys["device_key"]),
            "distinct_cards": len(keys["card1"]), "fraud_cnt": frauds,
            "fraud_rate": frauds / len(group),
            "fraud_loss_amt": float(sum(r[6] for r in group if r[5])),
            "scored_cnt": len(scores), "avg_model_score": fsum(scores) / len(scores) if scores else None,
            "dominant_slice": Counter(r[8] for r in group).most_common(1)[0][0],
            "sample_keys": {k: [v for v, _ in counts.most_common(3)] for k, counts in keys.items()},
        })
    rings.sort(key=lambda r: (-r["fraud_loss_amt"], r["ring_id"]))
    # Score all structural candidates before the agent takes its loss-ranked sample.
    covered = sum(r["txn_cnt"] for r in rings)
    positives = sum(r["fraud_cnt"] for r in rings)
    frauds = sum(r[5] for r in rows)
    evaluation = {
        "population": len(rows), "population_frauds": frauds, "components": len(rings),
        "zero_fraud_components": sum(r["fraud_cnt"] == 0 for r in rings),
        "linked_txns": covered, "linked_frauds": positives,
        "coverage": covered / len(rows) if rows else None,
        "linked_fraud_rate": positives / covered if covered else None,
        "fraud_recall": positives / frauds if frauds else None,
    }
    return {"window": window, "link_hours": link_hours, "evaluation": evaluation,
            "min_txns": min_txns, "max_key_txns": max_key_txns,
            "max_fanout": max_fanout, "skipped_hubs": skipped, "notice": NOTICE, "rings": rings}
