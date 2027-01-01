# payguard-risk-copilot

支付平台如何在好单通过率不低于 98.5% 的前提下减少欺诈损失，并从异常交易中找出值得复核的关联群体？在 12,163 笔合成时间外交易（OOT）上，三档策略以 **98.564%** 的好单通过率捕获 **75.916%** 的欺诈金额，比两档硬拒绝预计多节省 **$3,083.86**。

[异常调查与规则回测](reports/sample_incident_report.md) · [快速运行](#快速运行)

**结果摘要｜确定性合成基准（seed 42，离线）**。支持通过 `--data-mode ieee-cis` 切换至 Kaggle 训练集。

| 业务指标 | 对照 | 结果 |
|---|---:|---:|
| [模型](reports/model_metrics.json) · 静态特征 → 加入历史特征，OOT PR-AUC | 0.0637 | 0.6035 |
| [策略](reports/strategy_summary.json) · 两档 → 三档，预计净节省 | $64,371.92 | $67,455.77 |
| [关联调查](reports/fraud_rings.json) · 不限间隔 → 相邻交易最多间隔 6 小时，复核覆盖率 | 99.62% | 6.37% |
| [候选规则](reports/agent_trace.json) · 集中攻击日 → 其余日期，增量净节省 | $2,720.56 | -$0.33 |

金额增量按未舍入值计算，展示时统一保留两位小数。候选规则来自事件复盘，收益与冻结策略分开核算。

```text
Synthetic / IEEE-CIS CSV
  -> DuckDB SQL Mart (features + daily monitoring)
  -> LightGBM OOT + Val-Frozen 3-Tier Policy
       |-> Union-Find Ring Clustering
       |     -> Constrained Copilot & Rule Backtester -> Incident Report
       |-> Async Investigation Queue (JSONL)
```

## 快速运行

在项目根目录执行，推荐 Python 3.11。macOS 如提示找不到 `libomp.dylib`，先安装 OpenMP 运行库 `libomp`。

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python run_pipeline.py --data-mode synthetic --agent-mode offline
```

默认离线运行，无需密钥。合成基准使用 `data/payguard.duckdb`，更新 `reports/` 下的图表、指标、调查报告和[异步任务队列](reports/investigation_tasks.jsonl)。指定其他 `--output-dir` 时，数据库和报告都写入该目录，重复指定同一目录会覆盖同名产物。

**IEEE-CIS**：从 [Kaggle IEEE-CIS Fraud Detection](https://www.kaggle.com/competitions/ieee-fraud-detection/data) 获取训练集，解压到 `data/raw/train_transaction.csv` 和 `data/raw/train_identity.csv`，保留原始表头。运行：

```bash
python run_pipeline.py --data-mode ieee-cis --agent-mode offline --output-dir reports/ieee_cis
```

DuckDB 以字符串读取 CSV，仅投影核心字段并按列转换类型，可空数值字段用 `try_cast`。主键重复、无效金额和无效标签会阻断入库，身份表通过左连接合并，时间原点统一映射至 `2025-01-01`。`reports/` 根目录只发布合成样例。请将真实数据产物写入已忽略的 `reports/ieee_cis/`，避免覆盖公开样例。

**在线调查**：安装可选 SDK，在环境中设置 `OPENAI_API_KEY`，可选 `OPENAI_MODEL` 和 `OPENAI_BASE_URL`。服务需支持 Chat Completions 函数调用。

```bash
python -m pip install 'openai>=1.55,<3'
python run_pipeline.py --agent-mode live --output-dir reports/live
```

在线模式只发送预批准查询与聚合切片，以及候选条件和回测摘要，不外发实体轨迹。模型在当前允许的参数范围内选择函数调用，由本地校验后再执行并拦截越界参数，无权改写 KPI、决定最终排序或发布规则。

## 时间与标签

- `00_schema_ingest.sql` 将空白及 `na` 等占位符转为 NULL。`uid` 必须包含卡号代理，`email_addr` 要求地址和邮箱域齐全。若设备类型和设备信息均缺失，地址不会单独生成 `device_key`。缺键行保留在交易表内，不参与对应窗口或图边计算，关联计数回填 0。
- `01_velocity_graph_feat.sql` 用闭左开右的窗口统计过去 10 分钟、1 小时、24 小时、7 天的笔数与金额。先按实体和时间去重再做 `LAG`，同秒交易互不可见。历史均值、标准差不足时保留空值。已确认欺诈只取 `[t-30天, t-7天]`。
- 按交易时间约 70% / 15% / 15% 切分，边界同秒整体归后段，检查 ID 唯一与时间不交叠。拟合标签必须在验证开始前成熟，类别字典只用拟合样本。早停和阈值选择都只使用 OOT 开始前已满 7 天的验证交易。完整 Val 和 OOT 分别评估模型。
- `02_daily_monitor_mart.sql` 用前 7 个完整日建立基线。`(Z >= 2.5 且欺诈笔数 >= 10)` 或正欺诈率达到基线的 1.8 倍即告警。按交易日复盘成熟标签，因此有确认延迟，不能把它当作当日实时告警。

### Optional PySpark feature parity

[Spark](src/spark_features.py) reads Parquet exports of DuckDB's validated `raw_transaction` and `raw_identity` tables and writes a new feature directory in `local[*]` mode. The default pipeline still uses DuckDB. With JDK 17:

```bash
python -m pip install '.[spark]'
python -m pytest -q tests/test_spark_parity.py
python -m src.spark_features transactions.parquet identities.parquet features
```

Epoch-second windows include `[t - lookback, t - 1s]`; confirmed fraud uses `[t - 30d, t - 7d]`. The [parity test](tests/test_spark_parity.py) checks counts, decimal sums, keys and nulls exactly, allowing floating-point tolerance only for ratios and z-scores.

Windows partition by UID, device, card or email/address. Use `--broadcast-identity` only for a lookup that fits on every executor. For hot devices or cards, split by time bucket with a full lookback overlap and emit only each bucket's own rows. Random salting would split the history needed for exact distinct counts.

## 合成基准实测

以下结果均基于默认合成数据（seed 42）的离线运行。90 天共生成 **81,085 笔**交易，其中 **2,781 笔欺诈（3.4297%）**。样本既包含递增金额连刷、同设备多卡和换设备大额等典型欺诈，也注入了移动端集中攻击，同时保留正常的批量下单与共享设备行为。例如近一小时内已有至少两笔交易的 1,347 笔样本中，欺诈占 826 笔，说明单纯依赖高频阈值容易误伤正常交易。训练 / 验证 / OOT 分别占 56,759 / 12,163 / 12,163 笔，其中 50,486 笔用于拟合，5,962 笔用于早停。

| 模型 | 集合 | ROC-AUC | PR-AUC | KS | R@0.5% FPR | R@1% FPR | P@1% FPR |
|---|---|---:|---:|---:|---:|---:|---:|
| M0 静态 | Val | 0.6277 | 0.0764 | 0.2414 | 0.0000 | 0.1146 | 0.2569 |
| M1 静态 + SQL | Val | 0.8301 | 0.5509 | 0.6217 | 0.3963 | 0.5542 | 0.6237 |
| M0 静态 | OOT | 0.4865 | 0.0637 | 0.0324 | 0.0014 | 0.0361 | 0.1825 |
| M1 静态 + SQL | OOT | 0.8474 | 0.6035 | 0.6408 | 0.3131 | 0.4877 | 0.7511 |

PR-AUC 按 Average Precision 计算，固定 FPR 指标取不超过预算的最后一个实际 ROC 点，不拆分同分交易。M1 增益最高的前三个特征是 `secs_since_prev_uid_txn`、`uid_amt_ratio_7d` 与 `uid_cnt_1h`，主要对应合成数据中注入的连刷与突发行为特征，反映当前基准下的提升幅度。

PSI 使用训练分数十分位切点，合并重复和空的首箱，每箱加 0.5 平滑。[分桶监控图](reports/psi_monitor.png)展示互不重叠的三日分桶。下图则逐日比较截至当天的过去三个日历日与训练期分数，开头不足三日时仅用可用 OOT 样本。柱形来自日监控表，首个日期按完整交易日统计。

3 月 24 日欺诈率达 **20.17%**，当天滚动 PSI 仅 **0.00861**，整个 OOT 的滚动峰值 **0.03415** 也低于 0.10。仅监控全局分数分布会漏掉这次局部异常。

![逐日欺诈率和三日滚动分数 PSI](reports/psi_vs_daily_spike.png)

### 策略回放

`score >= T_block` 硬拒绝；`T_stepup <= score < T_block` 验证；其余放行。验证环节默认拦截 75% 欺诈、损失 12% 好单，每笔成本 $0.50，分别通过 `--catch`、`--friction`、`--cost` 调整。流失好单按 GMV 的 3% 计损。净节省 = 拦截欺诈金额 - 流失好单毛利 - 验证成本。

两档和三档策略都在 `val_scored WHERE label_mature` 的 5,962 笔交易上做网格搜索，在好单通过率不低于 98.5% 的前提下最大化预期净节省。若验证区间无可行解，则自动回退到两档策略。两套阈值在验证集冻结后直接送入 `oot_scored` 盲测回放，下表阈值仅展示时做了舍入，实际执行使用原始精度。

| 策略 | 验证阈值 | 拒绝阈值 | Val 好单通过率 | OOT 好单通过率 | OOT 金额捕获 | OOT 笔数召回 | OOT 预期净节省 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 两档硬拒绝 | 无 | 0.084451 | 98.643% | 98.710% | 72.270% | 54.545% | $64,371.92 |
| 三档决策 | 0.047742 | 0.103874 | 98.571% | 98.564% | 75.916% | 61.039% | $67,455.77 |

三档策略共放行 11,312 笔，另有 365 笔进入验证、486 笔直接拒绝。左图为验证集前沿和选点，右图展示两套冻结策略的盲测结果。

**按日复核**：`strategy_summary.json` 的 `sensitivity` 按日期配对两套策略的净节省。14 个日期中有 7 天低于通过率下限，6 天净增量为负。剔除 3 月 24–25 日两天集中攻击后，其余日期的净增量合计为 $498.84。对按日净增量做 4,000 次有放回重采样，合计净增量的 2.5%–97.5% 分位区间为 $328.46–$7,020.37。考虑到首日为部分交易日且集中事件存在跨日相关性，该区间用于衡量这 14 天样本内的波动范围。

![验证集策略前沿及盲测结果](reports/tradeoff_curve.png)

### 电商团伙调查

`src/graph_rings.py` 用并查集按设备键、用户键、卡号代理、地址与邮箱域组合连接交易，不同键类型互相独立，空键、标签和模型分数均不参与连边。建图前会按窗口过滤高频键：单键超过 50 笔或关联超过 12 张卡则跳过，卡号代理按关联 UID 数计数。这两个阈值支持配置，设得偏低时可能将大型团伙拆成多个小分量。

默认只连接同键下相邻间隔不超过 6 小时的交易，传递链总时长不受此限，最终保留至少 5 笔且关联至少 2 张卡或 2 个 UID 的分量。`fraud_rings.json` 同时保存时序图与不限间隔的基线统计，下表指标覆盖全部保留分量，未按欺诈标签预筛选。

| OOT 连边方式 | 分量数 | 无欺诈分量 | 覆盖交易 | 候选内欺诈率 | 欺诈交易召回 |
|---|---:|---:|---:|---:|---:|
| 不限间隔 | 454 | 308 | 12,117（99.62%） | 5.71% | 99.86% |
| 相邻 ≤ 6 小时 | 91 | 45 | 775（6.37%） | 58.19% | 65.08% |

加入 6 小时约束明显缩小了复核范围，代价是会漏掉部分低频活动。第五个工具 `detect_fraud_rings` 默认取异常日前后各一天，按事后欺诈损失返回前 5 个分量。在 3 月 23–25 日窗口里，损失最高的分量是 `R-2987228`，13 笔交易中有 12 笔欺诈，损失 $1,355.22，主要落在 `C / visa / mobile` 切片，共涉及 7 张卡和 7 个 UID，集中在 2 个设备键上。分量 ID 取组内最小交易 ID，均分仅覆盖有 OOT 分数的交易。以上均为交易级覆盖指标，共享实体键用来辅助人工排查线索。

### 调查结论

按超出前周日均的欺诈损失排序，首位是 **2025-03-24**。当日 1,076 笔交易中有 217 笔欺诈，欺诈率 20.17%，前周日均 2.65%。交叉切片 `C / visa / mobile` 有 230 笔，其中 180 笔欺诈，损失 $15,164.94。各维度贡献不可相加。

```sql
ProductCD = 'C' AND card4 = 'visa' AND DeviceType = 'mobile'
AND (dev_distinct_cards_24h >= 5 OR uid_cnt_1h >= 2)
```

这条候选命中 177 笔，其中 107 笔已被拒绝。对其余交易，逐档核算新增影响：

| 原处置 | 好单 / 欺诈 | 好单 GMV | 欺诈金额 |
|---|---:|---:|---:|
| 自动放行 | 1 / 34 | $11.05 | $1,843.14 |
| 二次验证 | 0 / 35 | $0.00 | $3,439.68 |
| 已拒绝 | 5 / 102 | $286.94 | $8,967.53 |

- 新增流失 1 笔好单，组合通过率为 **98.555%**。
- 原验证环节已能拦下 75% 的欺诈，预计新增拦截 $2,703.06，新增好单毛利损失 $0.33。
- 少付 35 笔验证费，节省 $17.50。增量净节省为 **$2,720.23**。

Agent 筛选候选规则需同时满足新增好单流失不超过 0.5%、组合通过率不低于下限且增量净节省为正，达标后再按增量净节省排序。3 月 24–25 日命中 169 笔且全部为欺诈；其余日期仅命中 8 笔，其中 2 笔欺诈均已被原策略拒绝，增量净节省为 **-$0.33**。因此仅将这条规则作为应急候选，先记录命中，不改变支付结果。
