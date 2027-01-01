# payguard-risk-copilot

> **文档类型**：工程说明与策略实验报告\
> **创建时间**：2027-01-01\
> **主题**：支付反欺诈建模、决策回放与异常归因

用同一批交易回答三个问题：支付时能看到哪些历史信号？在好单通过率约束下，哪些交易值得验证？异常发生后，新规则能多拦多少欺诈，又会误伤多少好单？

```text
 Synthetic (seed 42) / IEEE-CIS CSV
                 |
         DuckDB: raw_* -> dwd_payment_txn
                 |                     |
       SQL historical windows    SQL daily mart
                 |                     |
        dws_txn_features       ads_risk_daily_{monitor,slice}
                 |                     |
     M0 vs M1 / OOT + PSI              |
                 |                     |
       oot_scored -> decisions         |
                 |                     |
       strategy sweep + tasks.jsonl <--+
                 |                     |
                 +--> read-only tools <-+
                            |
              evidence -> verified Markdown
```

## 快速运行

在项目根目录执行。需要 Python 3.10+；本次使用 macOS arm64、Python 3.11.13、DuckDB 1.5.6、LightGBM 4.7.0、scikit-learn 1.8.0。macOS 如提示找不到 `libomp.dylib`，先安装 OpenMP 运行库 `libomp`。

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python run_pipeline.py --data-mode synthetic --agent-mode offline
pytest -q
```

默认离线，无需密钥。每次执行会重建 `data/payguard.duckdb` 中的项目表并覆盖 `reports/` 同名产物。测试使用独立临时目录。切换数据源前如需保留上次结果，请先归档这两处产物。

**IEEE-CIS**：从 [Kaggle IEEE-CIS Fraud Detection](https://www.kaggle.com/competitions/ieee-fraud-detection/data) 获取训练集，解压到 `data/raw/train_transaction.csv` 和 `data/raw/train_identity.csv`，保留原始表头。运行：

```bash
python run_pipeline.py --data-mode ieee-cis --agent-mode offline
```

DuckDB 用 `read_csv_auto` 读取并投影核心字段。主键重复、无效金额和标签会阻断入库；缺失身份行通过左连接保留。时间原点统一为 `2025-01-01`，映射日期不代表 Kaggle 真实日历。原始文件、数据库及含实体信息的报告已加入 `.gitignore`。

**在线调查**：安装可选 SDK，在环境中设置 `OPENAI_API_KEY`，可选 `OPENAI_MODEL` 和 `OPENAI_BASE_URL`。服务需支持 Chat Completions 函数调用。

```bash
python -m pip install 'openai>=1.55,<3'
python run_pipeline.py --agent-mode live
```

在线模式会发送预批准查询、聚合切片、候选条件和回测摘要，不发送实体轨迹。模型在当前阶段的参数集合中选择函数调用；本地验证并执行，拒绝越界参数。模型不能改写 KPI、决定最终排序或发布规则。

## 时间与标签

- `00_schema_ingest.sql` 从秒偏移生成 `txn_ts`。`uid` 组合卡号代理、地址和邮箱域；`device_key` 组合设备类型、设备信息和地址。它们是关联代理，不是唯一身份，缺失值聚合可能产生共享实体。
- `01_velocity_graph_feat.sql` 用闭左开右的窗口统计过去 10 分钟、1 小时、24 小时、7 天的笔数与金额。先按实体和时间去重再做 `LAG`，同秒交易互不可见。历史均值、标准差不足时保留空值。已确认欺诈只取 `[t-30天, t-7天]`。
- 按交易时间排序，约 70% / 15% / 15% 切分，边界同秒整体归后段。检查 ID 唯一和时间不交叠。训练截止到验证开始前 7 天，早停仅用 OOT 开始前已成熟的验证样本；类别字典仅从拟合样本建立。完整 Val、OOT 分别评估，OOT 不参与模型拟合或早停。
- `02_daily_monitor_mart.sql` 用前 7 个完整日建立基线。`(Z >= 2.5 且欺诈笔数 >= 10)` 或正欺诈率达到基线的 1.8 倍即告警。按交易日复盘成熟标签，因此有确认延迟，不能把它当作当日实时告警。

## 合成基准实测

以下均来自默认 synthetic/offline 运行，不是 Kaggle 成绩或线上损益。90 天共 **79,699 笔**，其中 **2,781 笔欺诈（3.4894%）**。生成器注入递增金额连刷、同设备多卡、换设备大额交易，以及第 82、83 天的移动端集中攻击。训练 / 验证 / OOT 各 55,789 / 11,955 / 11,955 笔；其中 49,625 笔用于拟合，5,887 笔用于早停。

| 模型 | 集合 | ROC-AUC | PR-AUC | KS | R@0.5% FPR | R@1% FPR | P@1% FPR |
|---|---|---:|---:|---:|---:|---:|---:|
| M0 静态 | Val | 0.6146 | 0.0771 | 0.2084 | 0.0031 | 0.1146 | 0.2606 |
| M1 静态 + SQL | Val | 0.8368 | 0.6328 | 0.6340 | 0.5882 | 0.6130 | 0.6387 |
| M0 静态 | OOT | 0.4911 | 0.0651 | 0.0363 | 0.0014 | 0.0346 | 0.1791 |
| M1 静态 + SQL | OOT | 0.8521 | 0.6735 | 0.6693 | 0.5209 | 0.5382 | 0.7691 |

PR-AUC 使用 Average Precision。固定 FPR 指标取不超过预算的最后一个实际 ROC 点，不拆分同分交易。M1 的前三项增益来自 `uid_cnt_1h`、`uid_amt_ratio_7d`、`dev_distinct_cards_24h`。模拟攻击刻意包含这些行为，模型增益不能直接外推。

PSI 使用训练分数十分位切点，合并重复和空的首箱，每箱加 0.5 平滑。OOT 每 3 天比较一次，峰值为 **0.04479**（3 月 24 日起）。同期日欺诈率已明显抬升，单看全量分数漂移会漏掉局部风险。

### 策略回放

`score >= T_block` 硬拒绝；`T_stepup <= score < T_block` 验证；其余放行。验证平均拦截 75% 欺诈、损失 12% 好单，每笔成本 $0.50；流失好单按 GMV 的 3% 计损。可通过 `--catch`、`--friction`、`--cost` 调整。净节省 = 拦截欺诈金额 - 流失好单毛利 - 验证成本。

| 策略 | 验证阈值 | 拒绝阈值 | 好单通过率 | 欺诈金额捕获 | 欺诈笔数召回 | 预期净节省 |
|---|---:|---:|---:|---:|---:|---:|
| 两档硬拒绝 | 无 | 0.084451 | 99.094% | 69.929% | 53.680% | $62,420.24 |
| 三档决策 | 0.028934 | 0.131603 | 98.539% | 79.405% | 68.759% | $70,246.23 |

两种策略都在好单通过率至少 98.5% 的网格点中最大化净节省。三档策略放行 10,495 笔、验证 1,038 笔、拒绝 422 笔，预期净节省增加 **$7,825.99**。阈值在 OOT 上搜索并回放，属于探索性策略模拟；上线评估需要冻结阈值后再用独立的未来窗口验证。

### 调查结论

按超出前周日均的欺诈损失排序，首位是 **2025-03-24**。当日 1,067 笔交易中有 217 笔欺诈，欺诈率 20.34%，前周日均 2.70%。交叉切片 `C / visa / mobile` 有 215 笔，其中 180 笔欺诈，损失 $15,164.94。各维度分别分解超额损失，不能跨维度相加；其他分组损失下降时，单组贡献可以超过 100%。

```sql
ProductCD = 'C' AND card4 = 'visa' AND DeviceType = 'mobile'
AND dev_distinct_cards_24h >= 2
```

这条候选在全 OOT 相对已有硬拒绝新增 146 笔真阳性、38 笔误伤，对应欺诈金额 $12,269.78。该金额未扣除验证环节已拦截的部分。新增误伤占全部好单的 0.337%，符合单规则 0.5% 预算；但叠加三档策略后好单通过率只有 **98.212%**，低于组合下限。建议仅做影子验证，重选组合阈值后再评估。

## 证据与产物

| `reports/` 产物 | 用途 |
|---|---|
| `model_metrics.json`、`psi_monitor.png` | 数据审计、时间边界、消融、增益排名、稳定性 |
| `strategy_summary.json`、`tradeoff_curve.png` | 成本参数、最优点、策略前沿 |
| `investigation_tasks.jsonl` | 金额最高的 20 笔灰区交易和全部 13 个异常日；逐条通过 `schemas/investigation_task_v1.json` 校验 |
| `agent_trace.json`、`sample_incident_report.md` | 工具参数、结果快照、候选选择及中文报告 |

调查连接以只读方式打开，并关闭外部访问。查询经过 SQL AST 白名单校验，最多返回 200 行；规则仅允许指定字段与字面量比较，禁止引用 `isFraud`。工具结果写入不可变快照。校验器从落盘证据重建整份报告并逐字符比对，因此能发现数字换位、改写或额外插入。校验保证报告与给定证据一致，不证明原始数据正确，也不防止报告和证据被同时改写。

```bash
python - <<'PY'
import json
from pathlib import Path
from src.agent.copilot import verify_report_numbers

reports = Path("reports")
trace = json.loads((reports / "agent_trace.json").read_text())
report = (reports / "sample_incident_report.md").read_text()
assert verify_report_numbers(report, trace["evidence_registry"])
print("Evidence verified")
PY
```

本机验证：默认完整命令墙钟时间 2.258 秒，`pytest -q` 为 33 passed。CSV 路径使用临时兼容样本测试；未使用 Kaggle 全量数据或向在线模型发请求。
