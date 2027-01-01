"""Optional Spark counterpart to 00_schema_ingest.sql and 01_velocity_graph_feat.sql.

Partition each timeline by its entity, never by transaction or input file. For
hot devices/cards, salt by time bucket: copy the preceding lookback into each
bucket, run the same windows on (entity, bucket), then emit only the bucket's
own rows. Random salting loses history; summing partial distinct counts can
double-count a card. The unsalted implementation below keeps exact sets.
"""

import argparse
from datetime import datetime, timezone

from pyspark.sql import Column, DataFrame, SparkSession, Window, WindowSpec
from pyspark.sql import functions as F

DAY = 86_400
ORIGIN = int(datetime(2025, 1, 1, tzinfo=timezone.utc).timestamp())
WINDOWS = (("10m", 600), ("1h", 3600), ("24h", DAY), ("7d", 7 * DAY))


def _clean_key(name: str) -> Column:
    value = F.trim(F.col(name))
    return F.when(~F.lower(value).isin("", "na", "n/a", "nan", "null"), value)


def _payment_rows(transactions: DataFrame, identities: DataFrame) -> DataFrame:
    rows = transactions.join(identities, "TransactionID", "left").withColumns({
        name: _clean_key(name) for name in ("P_emaildomain", "DeviceType", "DeviceInfo")
    })
    card, addr = F.col("card1").cast("string"), F.col("addr1").cast("string")
    email, kind, info = F.col("P_emaildomain"), F.col("DeviceType"), F.col("DeviceInfo")
    amount = F.col("TransactionAmt")
    na = F.lit("na")
    # DuckDB's TIMESTAMP is a wall clock, not a Parquet UTC-adjusted instant.
    return rows.withColumn("_epoch", F.col("TransactionDT") + ORIGIN).withColumns({
        "txn_ts": F.expr("timestampadd(SECOND, _epoch, TIMESTAMP_NTZ '1970-01-01 00:00:00')"),
        "uid": F.when(card.isNotNull(), F.concat_ws("_", card, F.coalesce(addr, na), F.coalesce(email, na))),
        "email_addr": F.concat(addr, F.lit("_"), email),
        "device_key": F.when(kind.isNotNull() | info.isNotNull(), F.concat_ws(
            "_", F.coalesce(kind, na), F.coalesce(info, na), F.coalesce(addr, na))),
        "amt_bucket": F.when(amount < 25, "0-25").when(amount < 100, "25-100")
                       .when(amount < 300, "100-300").otherwise("300+"),
    })


def _timeline(key: str, peer: str | None = None) -> WindowSpec:
    """Isolate missing keys/edges in singleton partitions instead of one null hub."""
    missing = F.col(key).isNull()
    if peer is not None:
        missing = missing | F.col(peer).isNull()
    return Window.partitionBy(key, F.when(missing, F.col("TransactionID"))).orderBy("_epoch")


def _distinct_history(key: str, peer: str, seconds: int) -> Column:
    # Spark does not support COUNT(DISTINCT ...) over a sliding window.
    frame = _timeline(key, peer).rangeBetween(-seconds, -1)
    return F.size(F.collect_set(peer).over(frame)).cast("long")


def build_features(transactions: DataFrame, identities: DataFrame, *,
                   broadcast_identity: bool = False) -> DataFrame:
    """Build dws_txn_features from the validated raw_transaction/raw_identity schemas.

    Both inputs require unique, non-null TransactionIDs and the transaction
    amounts are DECIMAL(18,3). Only force a broadcast for a small identity
    lookup that fits on every executor; otherwise let Spark plan the join.
    """
    lookup = identities.select("TransactionID", "DeviceType", "DeviceInfo")
    rows = _payment_rows(transactions, F.broadcast(lookup) if broadcast_identity else lookup)
    uid = _timeline("uid")
    amount = F.col("TransactionAmt")
    history = {}
    for suffix, seconds in WINDOWS:
        frame = uid.rangeBetween(-seconds, -1)
        history[f"uid_cnt_{suffix}"] = F.count("*").over(frame)
        history[f"uid_amt_{suffix}"] = F.sum(amount.cast("decimal(28,3)")).over(frame)

    # MAX over strictly earlier seconds is LAG on distinct ticks, even for ties.
    epoch = F.col("_epoch")
    previous = F.max(epoch).over(uid.rangeBetween(Window.unboundedPreceding, -1))
    mature = uid.rangeBetween(-30 * DAY, -7 * DAY)
    history["uid_confirmed_fraud_cnt_30d"] = F.count(F.when(F.col("isFraud") == 1, 1)).over(mature)
    history["secs_since_prev_uid_txn"] = (epoch - previous).cast("double")
    history["_sd"] = F.stddev_samp(amount).over(uid.rangeBetween(-7 * DAY, -1))

    # Divide the exact sum, avoiding Spark's fixed-scale rounding of AVG(decimal).
    count = F.col("uid_cnt_7d")
    mean = F.when(count > 0, F.col("uid_amt_7d").cast("double") / count)
    sd = F.col("_sd")
    return rows.withColumns(history).withColumns({
        "uid_amt_ratio_7d": F.when(mean != 0, amount / mean),
        "uid_amt_zscore_7d": F.when(sd != 0, (amount - mean) / sd),
        "dev_distinct_cards_24h": _distinct_history("device_key", "card1", DAY),
        "card_distinct_devs_7d": _distinct_history("card1", "device_key", 7 * DAY),
        "email_addr_distinct_uids_24h": _distinct_history("email_addr", "uid", DAY),
    }).drop("_sd", "_epoch")


def main(argv: list[str] | None = None) -> None:
    """Read two local Parquet inputs and write a new feature directory."""
    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument("transactions")
    parser.add_argument("identities")
    parser.add_argument("output")
    parser.add_argument("--broadcast-identity", action="store_true")
    args = parser.parse_args(argv)
    with (SparkSession.builder.master("local[*]").appName("PayGuard features")
          .config("spark.sql.session.timeZone", "UTC")
          .config("spark.sql.parquet.outputTimestampType", "TIMESTAMP_MICROS")
          .getOrCreate()) as spark:
        features = build_features(spark.read.parquet(args.transactions), spark.read.parquet(args.identities),
                                  broadcast_identity=args.broadcast_identity)
        features.write.parquet(args.output)


if __name__ == "__main__":
    main()
