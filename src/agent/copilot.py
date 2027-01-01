import json
import os
from dataclasses import dataclass
from pathlib import Path

from src.agent.tools import RiskTools

try:
    from openai import OpenAI
except ImportError:
    OpenAI = None

TOP_DAY = """SELECT txn_date, txn_cnt, fraud_cnt, fraud_rate, fraud_loss_amt,
                    rolling_7d_fraud_rate_mean, rolling_7d_fraud_loss_amt_mean, fraud_rate_zscore
             FROM ads_risk_daily_monitor WHERE is_anomaly_spike
             ORDER BY fraud_loss_amt - rolling_7d_fraud_loss_amt_mean DESC, txn_date LIMIT 1"""
MIN_DELTA = -.005


@dataclass(frozen=True)
class EvidenceRegistry:
    # Immutable snapshots; callers receive independent decoded copies.
    snapshots: tuple[str, ...] = ()

    def record(self, name, args, result):
        snapshot = json.dumps({"tool": name, "arguments": args, "result": result},
                              allow_nan=False, sort_keys=True)
        return EvidenceRegistry((*self.snapshots, snapshot))

    def records(self):
        return [json.loads(s) for s in self.snapshots]


def choose_rule(records):
    eligible = [item for item in records if item["tool"] == "backtest_policy_rule"
                and item["result"]["approval_rate_delta"] >= MIN_DELTA
                and item["result"]["meets_approval_floor"]
                and item["result"]["expected_incremental_net_savings"] > 0]
    return max(eligible, key=lambda item: (item["result"]["expected_incremental_net_savings"],
                                         -item["result"]["incremental_fp"]), default=None)


def fmt(value, spec=".2f"):
    return format(value, spec) if value is not None else "N/A"


def ring_section(graph):
    stats = graph["evaluation"]
    lines = ["", "## Fraud Ring / Gang Clustering Analysis", "",
             f"窗口：{graph['window']}。{graph['notice']}",
             f"同键相邻交易最多间隔 {graph['link_hours']:g} 小时。"
             f"共 {stats['components']} 个结构候选，覆盖 {stats['linked_txns']} / {stats['population']} 笔，"
             f"其中 {stats['zero_fraud_components']} 个分量没有已标记欺诈。下表按事后损失排序。",
             "仅使用窗口内有 OOT 分数的交易计算均分。", "",
             "|分量|笔数|UID|设备|卡|欺诈笔数|欺诈率|损失 ($)|有分笔数|均分|主要切片|",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|"]
    for r in graph["rings"]:
        lines.append(f"|{r['ring_id']}|{r['txn_cnt']}|{r['distinct_uids']}|{r['distinct_devices']}|"
                     f"{r['distinct_cards']}|{r['fraud_cnt']}|{r['fraud_rate']:.4%}|"
                     f"{r['fraud_loss_amt']:,.2f}|{r['scored_cnt']}|{fmt(r['avg_model_score'], '.6f')}|"
                     f"{r['dominant_slice']}|")
    if not graph["rings"]:
        lines.append("\n窗口内没有满足条件的连通分量。")
    return lines


def rule_section(records):
    rules = [r for r in records if r["tool"] == "backtest_policy_rule"]
    first = rules[0]["result"]
    p = first["economics"]
    lines = ["", "## OOT 增量回测", "",
             f"好单 {first['good_txns']} 笔，原策略预期通过 {first['baseline_expected_approved']} 笔。"
             f"组合通过率下限 {p['min_approval']:.3%}。验证流失率 {p['friction']:.2%}，"
             f"欺诈捕获率 {p['catch']:.2%}，单次费用 ${p['cost']:,.2f}，好单毛利率 {p['margin']:.2%}。",
             "", "增量净节省 = 新增拦截金额 − 新增毛利损失 − 验证费用变化。负费用表示节约。"
             "组合通过率 =（原预期通过笔数 − 新增流失）/ 好单总数。增量按未舍入值计算，金额展示至美分。", "",
             "|规则|命中|TP|FP|精确率|新增拒绝好单|新增流失|组合通过率|满足下限|",
             "|---|---:|---:|---:|---:|---:|---:|---:|---|"]
    for i, item in enumerate(rules, 1):
        r = item["result"]
        lines.append(f"|{i}|{r['hit_cnt']}|{r['tp_cnt']}|{r['fp_cnt']}|{fmt(r['precision'], '.2%')}|"
                     f"{r['incremental_blocked_good_txns']}|{r['expected_incremental_good_dropoffs']}|"
                     f"{r['combined_good_approval_rate']:.6%}|{'是' if r['meets_approval_floor'] else '否'}|")
    lines += ["", "|规则|新增拦截 ($)|新增毛利损失 ($)|验证费用变化 ($)|增量净节省 ($)|",
              "|---|---:|---:|---:|---:|---:|"]
    for i, item in enumerate(rules, 1):
        r = item["result"]
        lines.append(f"|{i}|{r['expected_incremental_fraud_amt_saved']:,.2f}|"
                     f"{r['expected_incremental_good_margin_lost']:,.2f}|{r['stepup_fee_delta']:,.2f}|"
                     f"{r['expected_incremental_net_savings']:,.2f}|")
    start, end = first["incident_window"]
    lines += ["", "### 收益是否依赖异常事件？", "",
              f"事件期为 {start} 至 {end} 的连续告警日。其余日期只作敏感性分析，不是独立验证集。",
              "", "|规则|时段|交易|命中|TP|FP|精确率|增量净节省 ($)|",
              "|---|---|---:|---:|---:|---:|---:|---:|"]
    for i, item in enumerate(rules, 1):
        for period, label in (("incident", "事件期"), ("outside", "其余日期")):
            part = item["result"][period]
            lines.append(f"|{i}|{label}|{part['txn_cnt']}|{part['hit_cnt']}|{part['tp_cnt']}|"
                         f"{part['fp_cnt']}|{fmt(part['precision'], '.2%')}|"
                         f"{part['expected_incremental_net_savings']:,.2f}|")
    for i, item in enumerate(rules, 1):
        lines += ["", f"**规则 {i}**：`{item['arguments']['where_clause']}`", "",
                  "|原处置|命中|好单|欺诈|好单 GMV ($)|欺诈金额 ($)|",
                  "|---|---:|---:|---:|---:|---:|"]
        for tier, row in sorted(item["result"]["by_disposition"].items()):
            lines.append(f"|{tier}|{row['txn_cnt']}|{row['good_cnt']}|{row['fraud_cnt']}|"
                         f"{row['good_gmv']:,.2f}|{row['fraud_amt']:,.2f}|")
    return lines


def render_report(records: list[dict]) -> str:
    if not records[0]["result"]:
        return "# 支付风险调查\n\n监控期内未检出满足条件的异常日，不推荐新规则。\n"
    day = records[0]["result"][0]
    attribution, entities, joint = (r["result"] for r in records[1:4])
    top = joint[0]
    lines = [
        f"# 支付异常复盘 | {day['txn_date']}", "",
        "## 事件概览", "",
        f"当日 {day['txn_cnt']} 笔，欺诈 {day['fraud_cnt']} 笔。"
        f"欺诈率 {day['fraud_rate']:.2%}，前周日均 {day['rolling_7d_fraud_rate_mean']:.2%}，"
        f"Z 值 {fmt(day['fraud_rate_zscore'])}。",
        f"欺诈损失 ${day['fraud_loss_amt']:,.2f}，前周日均 ${day['rolling_7d_fraud_loss_amt_mean']:,.2f}。",
        "",
        f"当日损失最高的交叉切片：`{top['ProductCD']} / {top['card4']} / {top['DeviceType']}`。"
        f"共 {top['transactions']} 笔，欺诈 {top['frauds']} 笔，损失 ${top['loss']:,.2f}。",
        "", "## 各维度损失增量最大的分组", "",
        "|维度|分组|超额损失 ($)|欺诈率倍数|超额贡献|", "|---|---|---:|---:|---:|",
    ]
    seen = set()
    for row in attribution:
        if row["dim"] not in seen:
            seen.add(row["dim"])
            lines.append(f"|{row['dim']}|{row['category']}|{row['loss_delta']:,.2f}|"
                         f"{fmt(row['rate_lift'])}|{fmt(row['contribution_pct'])}%|")
    lines += ["", "基线损失按前周日均计算，欺诈率倍数使用前周合并交易。不同维度的贡献不可相加。",
              "", "## 关联实体样本", "", "|类型|实体|欺诈笔数|关联卡数|关联设备数|小时历史笔数峰值|",
              "|---|---|---:|---:|---:|---:|"]
    for kind in ("device_key", "uid"):
        for row in [r for r in entities if r["kind"] == kind][:3]:
            lines.append(f"|{kind}|`{row['entity']}`|{row['fraud_cnt']}|{row['cards']}|"
                         f"{row['devices']}|{row['peak_uid_1h']}|")
    graph = next(item["result"] for item in records if item["tool"] == "detect_fraud_rings")
    lines += ring_section(graph) + rule_section(records)
    best = choose_rule(records)
    recommendation = "预算内无正增量候选，维持现有策略。"
    if best:
        outside = best["result"]["outside"]
        scope = ("仅建议作为事件应急规则进行影子验证，暂无常态收益证据"
                 if outside["expected_incremental_net_savings"] <= 0 else "建议进入影子验证")
        recommendation = f"{scope}：`{best['arguments']['where_clause']}`。"
    lines += ["", recommendation,
              "候选规则在观察到异常后提出，属于事后回测，不计入冻结策略的盲测收益。",
              "", "这是按交易日回溯的成熟标签分析。实体关联用于提出调查假设，不代表已证实的攻击来源。"]
    return "\n".join(lines) + "\n"


def verify_report_numbers(report_md: str, evidence_registry: EvidenceRegistry | list[dict]) -> bool:
    """Check each value in context, including labels and ordering, not a bag of numbers."""
    records = (evidence_registry.records() if isinstance(evidence_registry, EvidenceRegistry)
               else evidence_registry)
    try:
        return bool(records) and report_md == render_report(records)
    except (KeyError, IndexError, StopIteration, TypeError, ValueError):
        return False


def live_choice(client, name, candidates, context, trace):
    # The model can choose only an approved argument set. Never send entity trails.
    fields = {key: {"type": "string", "enum": [c[key] for c in candidates]}
              for key in candidates[0]}
    spec = {"type": "function", "function": {
        "name": name, "description": "Investigate the incident using an approved local tool.",
        "parameters": {"type": "object", "properties": fields,
                       "required": list(fields), "additionalProperties": False}}}
    response = client.chat.completions.create(
        model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
        messages=[{"role": "user", "content": "Choose the next investigation call. "
                   "Prioritize incremental capture with low false positives. " + json.dumps(context)}],
        tools=[spec], tool_choice={"type": "function", "function": {"name": name}},
        parallel_tool_calls=False,
    )
    calls = response.choices[0].message.tool_calls
    if not calls or len(calls) != 1 or calls[0].function.name != name:
        raise ValueError("Unexpected tool selection")
    args = json.loads(calls[0].function.arguments)
    if args not in candidates:
        raise ValueError("Unapproved tool arguments")
    trace.append({"response_id": response.id, "tool": name, "context": context, "arguments": args})
    return args


def investigate(tools: RiskTools, reports: Path, mode: str) -> dict:
    registry, calls = EvidenceRegistry(), []
    client = None
    if mode == "live":
        if not os.getenv("OPENAI_API_KEY"):
            raise ValueError("Live mode requires OPENAI_API_KEY")
        if OpenAI is None:
            raise RuntimeError("Install the openai SDK for live mode")
        client = OpenAI()
    elif mode != "offline":
        raise ValueError(mode)

    def call(name, options, context=None):
        nonlocal registry
        args = (live_choice(client, name, options, context or {}, calls)
                if client else options[0])
        result = getattr(tools, name)(**args)
        registry = registry.record(name, args, result)
        return result

    days = call("run_readonly_sql", [{"query": TOP_DAY}])
    if days:
        day = days[0]["txn_date"]
        target = [{"target_date": day}]
        slices = call("dimension_attribution", target, days[0])
        entities = call("fetch_top_risk_entities", target, slices[:3])
        joint = call("run_readonly_sql", [{"query": f"""
            SELECT ProductCD, card4, DeviceType, sum(txn_cnt) AS transactions,
                   sum(fraud_cnt) AS frauds, sum(fraud_loss_amt) AS loss
            FROM ads_risk_daily_slice WHERE txn_date = '{day}'
            GROUP BY ProductCD, card4, DeviceType
            ORDER BY loss DESC, ProductCD, card4, DeviceType LIMIT 1"""}])[0]
        call("detect_fraud_rings", target, joint)
        clauses = []
        for key in ("ProductCD", "card4", "DeviceType"):
            value = joint[key]
            clauses.append(f"{key} IS NULL" if value is None
                           else f"{key} = '" + value.replace("'", "''") + "'")
        segment = " AND ".join(clauses)
        peak = max((e["peak_cards_24h"] for e in entities), default=0)
        strict = max(3, min(peak, 5))
        options = [{"where_clause": f"{segment} AND {condition}", "incident_date": day} for condition in (
            "(dev_distinct_cards_24h >= 1 OR uid_cnt_1h >= 1)",
            "dev_distinct_cards_24h >= 2",
            f"(dev_distinct_cards_24h >= {strict} OR uid_cnt_1h >= 2)",
        )]
        context = {"joint": joint, "peak_cards": peak, "budget": MIN_DELTA}
        while options:
            result = call("backtest_policy_rule", options, context)
            options.remove(registry.records()[-1]["arguments"])
            context = {**context, "last_result": result}

    records = registry.records()
    report = render_report(records)
    trace = {"mode": mode, "t_block": tools.t_block, "t_stepup": tools.t_stepup,
             "friction": tools.friction, "min_delta": MIN_DELTA,
             "evidence_registry": records, "live_calls": calls, "recommended": choose_rule(records)}
    trace_path = reports / "agent_trace.json"
    trace_path.write_text(json.dumps(trace, indent=2, allow_nan=False))
    if not verify_report_numbers(report, json.loads(trace_path.read_text())["evidence_registry"]):
        raise ValueError("Report does not match persisted evidence")
    (reports / "sample_incident_report.md").write_text(report, encoding="utf-8")
    return trace
