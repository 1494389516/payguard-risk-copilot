"""Check the published synthetic snapshot without fitting a model."""

import json
import re
from urllib.parse import unquote, urlsplit

from src import ROOT
from src.agent.copilot import verify_report_numbers

REPORTS = ROOT / "reports"
README = ROOT / "README.md"


def artifact(name):
    return json.loads((REPORTS / f"{name}.json").read_text(encoding="utf-8"))


def test_model_and_frozen_policy_headlines():
    metrics = artifact("model_metrics")
    policy = artifact("strategy_summary")
    assert metrics["audit"]["mode"] == "synthetic"
    base, pick = policy["hard_block"], policy["recommended"]
    delta = pick["net_saved_value"] - base["net_saved_value"]
    baseline_ap = metrics["M0_static"]["oot"]["pr_auc"]
    full_ap = metrics["M1_full_sql"]["oot"]["pr_auc"]
    text = README.read_text(encoding="utf-8").replace("**", "")
    intro = text.split("## 快速运行")[0]
    assert f"| {baseline_ap:.4f} | {full_ap:.4f} |" in intro
    assert f"| ${base['net_saved_value']:,.2f} | ${pick['net_saved_value']:,.2f} |" in intro
    for value in (f"{metrics['splits']['oot']['rows']:,}", f"{pick['approval_rate']:.3%}",
                  f"{pick['fraud_dollar_capture']:.3%}", f"${delta:,.2f}"):
        assert value in intro
    for name in ("M0_static", "M1_full_sql"):
        scores = metrics[name]["oot"]
        values = " | ".join(f"{scores[k]:.4f}" for k in ("roc_auc", "pr_auc", "ks"))
        assert any(row.startswith(f"| {name[:2]}") and values in row for row in text.splitlines())
    for result in (base, pick):
        cells = [f"{result[k]:.3%}" for k in
                 ("approval_rate", "fraud_dollar_capture", "fraud_count_recall")]
        cells.append(f"${result['net_saved_value']:,.2f}")
        assert " | ".join(cells) in text


def test_ring_and_incident_headlines():
    graph, trace = artifact("fraud_rings"), artifact("agent_trace")
    assert trace["mode"] == "offline"
    evidence = trace["evidence_registry"]
    incident = (REPORTS / "sample_incident_report.md").read_text(encoding="utf-8")
    assert verify_report_numbers(incident, evidence)
    day = evidence[0]["result"][0]
    psi = artifact("model_metrics")["psi"]["rolling_3d"][day["txn_date"]]
    rule = trace["recommended"]["result"]
    top = next(item["result"]["rings"][0] for item in evidence if item["tool"] == "detect_fraud_rings")
    text = README.read_text(encoding="utf-8").replace("**", "")
    before = graph["unrestricted_time_baseline"]["coverage"]
    after = graph["evaluation"]["coverage"]
    assert f"| {before:.2%} | {after:.2%} |" in text.split("## 快速运行")[0]
    for key in ("unrestricted_time_baseline", "evaluation"):
        stats = graph[key]
        row = (f"{stats['linked_txns']:,}（{stats['coverage']:.2%}） | "
               f"{stats['linked_fraud_rate']:.2%} | {stats['fraud_recall']:.2%}")
        assert row in text
    for value in (f"{day['fraud_rate']:.2%}", f"{psi:.5f}", top["ring_id"],
                  f"${top['fraud_loss_amt']:,.2f}",
                  f"${rule['expected_incremental_net_savings']:,.2f}",
                  f"{rule['combined_good_approval_rate']:.3%}"):
        assert value in text
    for period in ("incident", "outside"):
        savings = rule[period]["expected_incremental_net_savings"]
        assert f"{'-' if savings < 0 else ''}${abs(savings):,.2f}" in text
    for amount in re.findall(r"\$[\d,]+(?:\.\d+)?", text):
        assert re.fullmatch(r"\$\d{1,3}(?:,\d{3})*\.\d{2}", amount)


def test_markdown_links_and_embedded_charts():
    text = README.read_text(encoding="utf-8")
    images = set()
    for image, href in re.findall(r"(!?)\[[^]]*\]\(([^)]+)\)", text):
        url = urlsplit(href)
        if url.scheme or url.netloc:
            continue
        if not url.path:
            assert f"## {unquote(url.fragment)}" in text
            continue
        target = (ROOT / unquote(url.path)).resolve()
        assert target.is_relative_to(ROOT) and target.is_file(), href
        if image:
            images.add(target)
    assert {REPORTS / "tradeoff_curve.png", REPORTS / "psi_vs_daily_spike.png"} <= images
