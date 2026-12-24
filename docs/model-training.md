# 离线模型训练与标签口径

本文对应简化后的 BTC Select 架构：桌面端只提供行情盯盘、图表指标与模型管理，**不再包含训练 GUI、研究工作台或「设置 → 训练与策略」**；模型的离线校验、两阶段训练、打包与验证由本地 `btc-select-ctl model ...` CLI 完成。模型启用始终由用户在桌面「模型管理」中手动决定。历史研究报告仅本地归档于被 `.gitignore` 屏蔽的 `docs/research/`，不随仓库分发。

## 入口与产物

| 入口 | 目标与过程 | 产物与权限 |
|---|---|---|
| 离线两阶段训练（`btc-select-ctl model train`） | 先在物理裁剪的 `< sealed_start` 快照上以 `--research-only` 做配置/特征/窗口选择，再用 `--frozen-from` 在完整历史上拟合模型并单次评估封存年 | 输出 `report.json`（Stage 1 为 `mode: "research"`，Stage 2 为 `mode: "frozen"` 与 `manifest.json`），可选 `--package` 导出 `.btcmodel.zip` |
| 模型包管理（`model export` / `model verify` / 桌面「模型管理」） | 打包单模型 v1 或集成 v2 模型目录；校验 ZIP/Booster/探针并可回放；桌面导入、查看参考指标/回放、手动启用/停用/导出/删除 | 用户手动「启用版本」后才参与盯盘；导入不会自动启用 |
| 独立离线退出/风险研究 | 组合入场、规则退出与逐仓/强平/资金费评估的独立脚本与报告 | 不接入桌面分类训练、模型包或自动启用 |

入口之间的差别涉及训练目标、数据访问与模型登记。运行完一组研究不表示模型已通过验收，已登记版本也不表示已启用。

## 数据范围与时间划分

- 从本地完整 15 分钟 OHLCV 开始。先按训练范围裁剪，再计算特征；4h 和日线按 UTC 聚合，只使用已收盘数据。
- 离线训练默认 `history_days = 1095`（至少 820 天的整数或 `"full"`），该范围包含最近 365 天封存区间；可用 `--history-days` 或配置字段覆盖。
- `model snapshot` 默认 `--sealed-days 365` 把本地历史物理裁剪为 `research_only_before_sealed_start.feather`（`< sealed_start`），并写 `snapshot.json`（SHA-256、UTC 范围、`sealed_start_utc`、行数）。Stage 1 只读取该裁剪快照，不接触封存区间；Stage 2 必须读取包含封存年的完整数据，并保持与 Stage 1 相同的配置与边界。
- 总历史 `history_days` 与每折拟合窗口 `windows` 独立。窗口可选 `1y`、`2y`、`3y`、`full` 的子集，历史不足的窗口会跳过，不能越过当前所选范围。
- 在封存区间之前按 90 天划分滚动验证期，首个验证期之前至少有 365 天。用 840 天合成行情即可得到 1 个研究折（475 天研究期 = 365 天拟合 + 90 天验证 + 余量）。
- 拟合窗口末端留出约 90–120 天用于校准。低频候选不足时，尝试带时间间隔剔除的分块 OOF 校准。报告记录实际校准模式，仍可能因样本不足而无法拟合。
- 标签在拟合、校准、验证和封存边界分别计算，按 24 或 72 小时预测期剔除跨界样本。窗口比较使用共同验证折（报告中的 `rolling_validation.common_fold_indices`），不混合不同日期的成绩。
- 断点与报告保存在输出目录；Stage 1 `selection` 冻结后供 Stage 2 使用，Stage 2 不再搜索或比较。

## 分类模型与标签

每个合约、每个方向独立拟合 CPU 模型。Freqtrade `IStrategy` 提供候选和数值型 `%` 特征，FreqAI 使用 XGBoostClassifier，之后进行单调 Platt sigmoid 概率校准。报告保留校准前后的 Brier 分数。

### 标准 24 小时标签

`Baseline`、`SqueezeExpansion`、`SqueezeTrend4h`、`MaCross4h` 等策略默认使用 `six-4h-from-signal-v1`。

从信号收盘开始，每隔 4 小时观察一次，共六次。至少四次收盘处于有利方向，第六次相对信号价格的有利变化至少达到信号时 4h ATR 的一半，记为命中。空头对称计算。

对应 `ret_B`、`ret_S` 记录 24 小时方向价格变化并扣除 0.10% 双边费用。分类目标本身是上述命中标签。该收益统计没有纳入规则化出场、历史资金费或 20x 强平。

### 既有 72 小时 ATR 波段标签

`Ma144MacdReversal` 声明 `atr-tp25-sl20-72h-v1`。从信号价开始，在未来 72 小时检查 2.5 ATR 止盈与 2.0 ATR 止损，同一根 15 分钟线同时触及时优先按止损处理。未触及时按 72 小时价格变化结算，扣除双边费后大于零记为命中。

这套标签与标准方向标签分别记录、比较和验收。它同样不会执行策略文件里的持仓管理方法，未接入历史资金费或逐仓强平。

## 参数选择与配置解耦

离线训练由显式 JSON 配置驱动。`btc-select-ctl model validate --config <file>` 展开并校验配置，返回 `resolved_config`；示例见 [agent-experiment.json](../examples/agent-experiment.json)（注意配置中不接受 `hypothesis` 字段）。

| 配置 | 当前作用 |
|---|---|
| `strategy`、`strategy_params` | 选择内置或自定义单文件 `.py` 策略，固定或搜索其声明的整数参数 |
| `features.czsc`、`include`、`exclude`、`ablation` | 开关或比较 CZSC，选择实际数值特征并保留推理顺序，`ablation: "auto"` 在滚动折上消融 |
| `label` | 标签和退出/成本参数（TP/SL/期限/手续费/滑点等） |
| `history_days`、`windows` | 独立控制总历史与每折拟合长度 |
| `xgb.B`、`xgb.S` | 分方向设置树数、树深、学习率、最小子节点权重、行列采样与 L2 正则 |
| `search` | 分开控制策略与 B/S 搜索次数，并固定随机种子 |
| `resources` | 线程数（命令行 `--threads` 覆盖）与资源/兼容字段 |

`model train` 另支持 `--threads`、`--trials`、`--history-days`、`--version`、`--research-only`、`--frozen-from`、`--package` 与 `--force`。固定参数不会被搜索覆盖；未知字段、非法范围与不兼容标签会拒绝。

参数搜索使用 Optuna。排序依据由标签与验收模式决定，记录样本数、命中率、Wilson 区间等信息。命中率选优不能直接证明策略费后稳定优于随机，相关证据要通过另外的收益和匹配基准研究评估。

## 离线研究与冻结评估流程

1. 准备隔离的 15m 历史副本；用 `btc-select-ctl model snapshot --symbol <SYM> --data-dir <dir> --out <snap> --sealed-days 365 --json` 只读导出 `< sealed_start` 快照。不要把快照、训练输出或模型包写进用户真实桌面数据目录。
2. 用 `model strategies --json` 检查内置策略，用 `model strategies --strategy <path.py>` 校验自定义插件，用 `model check-causality` 检查截断与未来扰动的逐值因果性。
3. 用 `model validate --config <config.json>` 校验配置。Stage 1 用 `model train ... --input <snap> --research-only` 迭代单变量假设；报告为 `mode: "research"`、`sealed_test.status: "not_evaluated"`，不含封存结果、不生成可导入模型。
4. 选定配置后运行 Stage 2：`model train ... --input <完整历史目录/Feather> --frozen-from <stage1>/report.json --package <out.btcmodel.zip>`。冻结特征顺序、窗口、策略参数和超参，不再搜索或比较；拟合完成后才评估封存区间，报告为 `mode: "frozen"`、`selection.frozen: true`、`sealed_test.status: "evaluated"`。
5. 用 `model verify --package <zip> --input <完整历史> --replay-out <csv> --tier 55 --json` 校验完整性、Booster、探针与可选回放；或用 `model export --model-dir <dir> --out <zip>` 重新打包既有模型目录。
6. 将 `.btcmodel.zip` 交给用户，在桌面「模型管理 → 导入模型包」导入，核对参考指标/回放后手动「启用版本」。导入不会自动启用，也不会伪造封存验收通过状态。

协议、配置字段细节与桌面操作见 [Agent 使用说明](agent-training.md)；模型包格式见 [模型包说明](model-packages.md)。

## 入场、退出和风险的职责

策略文件可按 Freqtrade 约定同时定义指标、入场和出场方法。当前应用实际调用 `advise_indicators` 与 `advise_entry`，读取特征、`enter_long`、`enter_short` 与趋势资格，未调用 `populate_exit_trend`、`custom_exit` 或交易生命周期。

策略 `trend` 用于策略方向资格和提醒去重。桌面端的用户自定义行情状态只用于自选与悬浮条展示，无法改写训练或 B/S 计算。当前尚无经过前瞻验证的连续状态预测模型，展示的规则状态不应解释为未来预测。详见 [TrendState 4H](trend-state-4h.md)。

因此，单文件内出现出场方法不会改变训练标签。独立的离线退出/风险研究配置采用独立格式，不能直接传给 `btc-select-ctl model train` 或桌面导入流程。

2026-12-20 的均线研究以完整 4h SMA48/96/144/200 为锚点，比较价格穿越与六组均线交叉。主组使用 MA48 退出，另做 24h/1% 停滞敏感性分析。20x 逐仓模拟使用 15 分钟标记价极值检查强平，计入历史资金费和双边吃单费，维持保证金率暂按 0.4%。未知资金费的结果不用于训练，未退出持仓保持未结算。

上述研究收益按单笔入场名义本金计算。历史维持保证金档位、滑点、点差与真实强平撮合尚未完整验证，不能将逐笔收益相加或直接解释为账户复利。多轮历史已被查看，本轮尚未建立稳定正收益及随机超额的独立验证。

## 模型登记、验收指标与手动启用

- 离线训练由 CLI 进程直接执行，`--threads` 控制线程数；单合约任务应串行运行，避免同时启动多个重型训练进程。进度输出到 stderr，stdout 为单行 JSON，输出目录包含 `report.json`、`manifest.json`（Stage 2）、断点与模型文件。
- Stage 1 报告包含共同折滚动指标、窗口比较、CZSC 比较与特征消融；Stage 2 冻结后保存模型并在封存区间评估一次。标准模式按方向验收，每档至少 30 次提醒、命中率达到档位且 95% Wilson 下限至少 50%。既有波段模式有两条通过路径，一条使用至少 8 次封存提醒、至少 30 次滚动提醒以及命中率、正收益和盈亏因子联合条件，另一条使用至少 30 次封存提醒、命中率、Wilson 下限和收益条件。实际分支与数值见 `apply_wave_acceptance` 和报告。
- 每段符合资格的连续趋势每方向最多提醒一次。模型登记、方向通过与模型启用分别记录，替换从下一次 15 分钟收盘生效；导入模型包后不会自动启用，用户需手动确认。
- 可启用模型保留特征顺序、配置、策略副本、标签与规则版本和推理文件，兼容已有 v2 模型包（含集成推理 v2）。历史评估重叠会在导入报告与界面中保留提示，但不会替代前瞻观察。
- Stage 1 预期约定：单方向策略的未训练侧会如实报告 `status: "insufficient"` 与 0 候选；`inference.json` 中 XGBoost `iteration_range=[0, 0]` 表示使用全部树；`Could not find step di in pipeline` 日志为无害噪声。

## 主要代码入口

| 文件 | 职责 |
|---|---|
| [cli.py](../engine/btc_select/cli.py) | 离线 `model` 子命令：快照、策略校验、因果检查、配置校验、两阶段训练、导出与验证 |
| [experiment_config.py](../engine/btc_select/ml/experiment_config.py) | 配置展开、边界校验与能力查询 |
| [training.py](../engine/btc_select/ml/training.py) | 分类训练、校准、选优、纯研究与冻结拟合 |
| [training_reports.py](../engine/btc_select/ml/training_reports.py) | 研究/冻结/普通报告与 manifest 组装、冻结选择归一化 |
| [validation.py](../engine/btc_select/ml/validation.py) | 历史范围、时间折与窗口比较 |
| [signals.py](../engine/btc_select/ml/signals.py) | 两套标签、趋势去重与指标 |
| [model_packages.py](../engine/btc_select/ml/model_packages.py) | 模型包导出、校验与导入准备 |
| [portable_model.py](../engine/btc_select/ml/portable_model.py) | 原生 CPU XGBoost 推理与集成模型加载 |
| [history.py](../engine/btc_select/runtime/history.py) | 15m Feather 行情缓存路径与读取 |
| [ma_cross.py](../engine/btc_select/strategies/ma_cross.py) | 4h 价格与均线穿越候选 |

当前验证边界见[验证记录](../VERIFICATION.md)。Windows 实装与异构模型验证继续延后。
