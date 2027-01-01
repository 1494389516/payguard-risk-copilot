import argparse
import json
import time
from pathlib import Path

import duckdb

from src import ROOT
from src.agent.copilot import investigate
from src.agent.tools import RiskTools
from src.graph_rings import detect_rings
from src.ingest import build_marts, ingest
from src.strategy_sim import Economics, simulate
from src.train_oot import train_models


def run(data_mode: str, agent_mode: str, output: Path = ROOT, params: Economics = Economics(),
        *, output_dir: Path | None = None):
    start = time.perf_counter()
    reports = output / "reports" if output_dir is None else Path(output_dir)
    reports.mkdir(parents=True, exist_ok=True)
    (output / "data").mkdir(exist_ok=True)
    path = (output / "data" if reports.resolve() == (output / "reports").resolve()
            else reports) / "payguard.duckdb"
    with duckdb.connect(str(path)) as db:
        db.execute("SET threads=4")
        db.execute("SET memory_limit='4GB'")
        db.execute("SET preserve_insertion_order=false")
        audit = ingest(db, data_mode, output / "data/raw")
        print("Ingest:", audit)
        build_marts(db)
        metrics = train_models(db, reports, audit)
        for model in ("M0_static", "M1_full_sql"):
            print(model, metrics[model]["oot"])
        summary = simulate(db, reports, params)
        print("Recommended:", summary["recommended"])
    with duckdb.connect(str(path), read_only=True, config={"enable_external_access": "false"}) as db:
        rings = detect_rings(db)
        rings["unrestricted_time_baseline"] = detect_rings(db, link_hours=None)["evaluation"]
        (reports / "fraud_rings.json").write_text(json.dumps(rings, indent=2, allow_nan=False))
        print("Top OOT ring:", rings["rings"][:1])
        policy = summary["recommended"]
        tools = RiskTools(db, policy["t_block"], policy["t_stepup"], economics=params)
        trace = investigate(tools, reports, agent_mode)
    print("Verified incident report:", reports / "sample_incident_report.md")
    candidate = trace["recommended"]
    print("Candidate:", candidate["arguments"] if candidate else None)
    print(f"Pipeline: {time.perf_counter() - start:.2f}s")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="PayGuard risk pipeline")
    parser.add_argument("--data-mode", choices=["synthetic", "ieee-cis"], default="synthetic")
    parser.add_argument("--agent-mode", choices=["offline", "live"], default="offline")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "reports",
                        help="Artifact directory (custom paths also isolate the database)")
    parser.add_argument("--catch", type=float, default=.75)
    parser.add_argument("--friction", type=float, default=.12)
    parser.add_argument("--cost", type=float, default=.5)
    args = parser.parse_args()
    run(args.data_mode, args.agent_mode,
        params=Economics(catch=args.catch, friction=args.friction, cost=args.cost),
        output_dir=args.output_dir)
