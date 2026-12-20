# 近期比特币策略资料核查

检索日期为 2026-12-20。本文聚焦可以给 BTC Select 的 15m 提醒、4h 趋势背景、B/S 独立评估提供参考的近期资料。论文所报结果属于各自的数据、市场、预测目标和交易规则，不能直接移植为本项目的预期收益。

## 结论

近期直接相关的证据支持先研究“低频方向或趋势候选 + 成本感知触发 + 规则化风险/状态过滤”，并把可用性判断放在逐笔净收益、滚动折和匹配随机对照上。现有资料没有证明增加复杂模型就会改善结果。

最贴近本项目的两项研究给出互补信号。

- 2026 年 12 月的小时级 BTC 方向研究使用 2019–2022 开发期和冻结的 2023–2026 最终样本。预测 24h 方向的样本外 AUC 为 0.49–0.54，准确率最高 52%，没有模型胜过常数预测的 log loss。1h 和 4h 方向的 pooled AUC 较高，约为 0.54–0.56 和 0.533–0.551，但论文明确没有检验这两个较短 horizon 的交易费后盈利。其 funding、OI、ETH 特征未改善结果。
- 2026 年 5 月的 BTCUSDT 小时级预测交易研究报告成本感知持仓切换门槛在部分设置中恢复正净表现。报告的主要成本是假设每单位换手 10bp，门槛规则让模型预测幅度超过与交易成本成比例的阈值才改变仓位。但结果跨折和市场状态不均匀，对被动基准的 bootstrap 优势不显著，源码需向作者索取。

因此，近期更实用的假设是比较更短方向标签、持续趋势条件和少交易的成本门槛。项目现有 24h 标签可以保留作主验收之一，同时把 4h 或 6h 标签作为独立研究分支。短 horizon 的排序能力不能代替提醒收益验证，且项目已有 15m 持有 24h 诊断结果，仍须在相同提醒时点、相同 B/S 数量与适配的随机机会下重新评估。

## 近期一手资料

### 1. Bitcoin 下一日方向的严格冻结测试

- Suwanphibun、Prakash、Soo，*What Can Machine Learning Learn About Bitcoin's Next-Day Direction?*，arXiv v1 提交于 2026-12-11。
- 原文：[arXiv:2612.18797](https://arxiv.org/abs/2612.18797)，[论文 PDF](https://arxiv.org/pdf/2612.18797)。代码、行情、预测和结果：[作者仓库 MFE230P](https://github.com/Shivesh777/MFE230P)。仓库 README 声明仓库包含 BTC、ETH、资金费率和持仓数据及模型预测，给出全流程复跑命令，约需两核十小时。GitHub API 于检索日显示仓库创建于 2026-12-06，最后推送 2026-12-11。
- 研究每小时预测 BTC/USDT 下一 24h 方向，使用 Binance spot OHLCV 派生的 25 个因果价格、波动与订单流特征，对比 20 个监督模型和多个朴素基准。开发样本为 2019–2022，按季度 purge walk-forward 调参，之后冻结方案仅跑 2023–2026。论文摘要报告测试 AUC 0.49–0.54、最高准确率 52%、没有模型胜过常数模型的 log loss，RBF SVM 的开发 AUC 0.539 降至最终测试 0.503。
- 这是一项预测评估，**不是费后策略回测**。论文称 1h、4h方向 AUC 分别约 0.546–0.561 和 0.533–0.551，但在局限中明确指出没有测试短周期费后交易表现。它适合支持“可以独立研究较短 horizon”，不足以支持实盘或提示收益结论。
- 与项目匹配点是逐时 B/S 方向、purge、季度滚动和冻结期，研究同时发现复杂度和调参未解决 pooled 24h 信号。差异在于其主要数据是 Binance spot 小时线，目标是小时触发后的定点方向标签，不是项目的 4h 候选状态、24h 六点标签和每趋势段首次提醒。BTC Select 对 funding/OI 的无增益结果也只是另一数据集和特征定义中的统计发现，不证明这些变量在所有低频应用中无效。

### 2. 预测强弱与执行门槛

- Bysik、Ślepaczuk，*Machine Learning-Based Bitcoin Trading Under Transaction Costs: Evidence From Walk-Forward Forecasting*，arXiv v1 提交于 2026-05-19。
- 原文：[arXiv:2606.00060](https://arxiv.org/abs/2606.00060)，[论文 PDF](https://arxiv.org/pdf/2606.00060)。论文数据和代码声明是“向通讯作者索取”，没有公开仓库链接。
- 研究 BTC/USDT 小时收益预测，报告 2018–2025 的 27 个顺序测试折。成本感知规则根据预测收益幅度是否大于预期换手成本来切换持仓。主要设定按每单位持仓变化收取 10bp，作者将其解释为涵盖费率、吃价差、滑点和其他摩擦的保守综合成本。该模型没有模拟逐笔盘口深度、部分成交、maker/taker 路由或随时间变化的点差。
- 论文报告朴素的预测符号持仓在加入成本后崩落，成本门槛显著减少交易次数，并在部分 XGBoost 配置中恢复正净收益。最强 long-only 设置报告年化收益高于 65%、Sharpe 高于 1，但模型和规则结果在市场阶段间不均匀，bootstrap 不支持对被动基准的显著优势，也没有证明稳定支配其他架构。
- 它给出一个简洁、可证伪的项目候选：将模型预测转换成 B/S 候选后，只有预测的预期有利幅度覆盖换手相关成本与安全边际时才发提醒，低幅度信号继续观测；提醒频率、样本数量和方向分别记录。BTC Select 当前不执行持仓，因此应把该规则理解成“净收益超过成本门槛才提醒”的研究筛选器，不能不加转换地复制该论文的仓位收益结果。

### 3. 市场状态下的趋势跟随

- Bui、Nguyen，*Systematic Trend-Following with Adaptive Portfolio Construction: Enhancing Risk-Adjusted Alpha in Cryptocurrency Markets*，arXiv v1 日期 2026-02-12。
- 原文：[arXiv:2602.11708](https://arxiv.org/abs/2602.11708)，[论文 PDF](https://arxiv.org/pdf/2602.11708)。
- 提出的 AdaptiveTrend 在 6h K 线上以动量阈值进场，并以 ATR 动态追踪止损；每月按先前表现选币和调参，同时做多空配置。论文的成本模型包括每笔 4bp taker 费、依据历史盘口成交量校准的滑点和每 8h 资金费。它报告 2022–2024 的 150 多个永续合约样本外结果。
- 论文摘要报告 Sharpe 2.41 和最大回撤 −12.7%。但正文存在关键期间描述不一致。数据和方法段写 OOS 为 2022-01 至 2024-12，正文另称曲线延至 2025-10。策略还使用每月滚动 Sharpe 选币、月度参数网格搜索和多币组合配置，难以从 BTC 单合约策略拆出独立收益。作者关于排序门槛、时框、成本与限制的细节可以作为消融假设，摘要回测数值不应作为本项目的证据。
- 对 BTC Select 可借鉴的窄假设是测试 4h/6h 已收盘动量、ATR 状态和退出/冷却确认是否帮助标注趋势段与大致转折。应保持规则参数在训练与评估期间隔离，并测 B/S 两侧。若只做提醒，不必复制该文的多币组合、月度选币或自动仓位。

### 4. 趋势判断与风险治理分层

- Su 等，*SwingGuard: Risk-Conditioned Multi-Agent Swing Trading with Dual-Timescale Governance*，arXiv v1 日期 2026-10-09。
- 原文：[arXiv:2610.12988](https://arxiv.org/abs/2610.12988)，[论文 PDF](https://arxiv.org/pdf/2610.12988)。
- 摘要描述日频多源策略研究，配合每五分钟风险状态控制。该论文报告 BTC 和 ETH 回测扣费后为正，但样本主要为 2024-08 到 2025-01，且是 long-only 仓位、风险治理和多代理系统。它既不是 BTC 单方向低频提醒测试，也未与项目的匹配随机触发进行同目标比较。
- 对本项目更适合作为架构线索。较慢的趋势/候选分析和较快的风险状态过滤可拆开评估，先确定四小时或日线趋势，再用低周期确认风险与转折。不要把多代理描述、仓位结果或较短样本视为策略盈利证明。

### 5. 近期规则生成实验

- *Writing Rules and Returns-Only Inputs for Better Evaluation of LLM Trading Agents in Financial Backtests across Three Markets*，arXiv:2612.17914v1，2026-12-11。
- 原文：[arXiv:2612.17914](https://arxiv.org/abs/2612.17914)，[论文 PDF](https://arxiv.org/pdf/2612.17914)。
- 论文研究让 LLM 写出固定规则后由程序在历史时期执行，并用 returns-only 输入减少模型认出资产或时期的记忆影响。报告 BTC 参与的多个市场对中固定规则相较日更决策的回测结果，但使用一个模型、明确的历史/近期窗口和每天改变仓位的设定；假设每次仓位变化成本 10bp。作者也承认固定成本未包括现实滑点。论文规则可能利用训练期记忆，且并非 BTC Select B/S、提醒频率和随机对照目标。可参考它固定规则、隐藏日期的评估方法，不能把其 BTC 结果概括成新 BTC 策略。

## 对本项目的建议候选

按改动小、信息价值和项目目标排序。此处是研究建议，尚未实施。

1. **优先增加独立 4h / 6h 方向标签研究**。沿用现有严格时序与 purge，比较简单动量/正则线性模型与 XGB，逐方向报告每折费后收益和匹配随机优势。24h 结果继续保留作为较长趋势目标。该优先级来自近期研究中较短预测 horizon 比 24h 有更强排序信号的发现，能否转化成提醒超额仍未知。
2. **为候选提醒增加成本覆盖门槛与迟滞**。在每个已收盘提醒时点记录模型估计的未来净幅度，预先固定成本假设和门槛。对当前“不执行交易”的产品，手续费、点差、滑点和永续资金费只用于提醒收益的可达性估计。对照须匹配方向、每折机会和提醒数，避免只减少样本数就看似变好。
3. **拆开趋势分类和转折确认**。用 4h 动量/均线斜率/ATR 状态界定当前趋势，再单独试突破失败、动量衰减或回踩确认作为转折预警。趋势提示和转折提示分别输出 B/S 证据、提醒数、时间提前量和假转折成本，防止将高命中方向预测误当成转折能力。
4. **将 funding/OI/基差作为小型消融组，而非必选大特征集**。近期 24h 方向研究发现 funding 和 OI 没有增量，但仍可测试它们是否帮助识别拥挤与转折风险。需要注明交易所、数据时间戳、历史覆盖、采样与资金费实际发生时点。只有增量在多个折内持续超过随机与纯价格模型，才保留。

## 采用前仍需核对

- 当前的 0.10% 双边手续费诊断仍未计滑点、价差和资金费。若策略使用 OKX 永续，要在同一个数据期和信号持有定义下添加这些成本敏感性，并核查实际费率等级与资金费规则。
- 近期论文的收益口径并不相同。方向 AUC、单次提醒 24h 收益、仓位策略复利收益和跨资产组合 Sharpe 不能直接比较。
- “稳定优于随机”仍需固定随机机会集合、条件状态、方向、提醒数量和持有窗口。训练/阈值筛选结束后保留未查看的新行情期，避免再次把已经反复查看的历史称为封存测试。
- 论文预印本的摘要和回测参数还没有独立复现。AdaptiveTrend 的 OOS 叙述有期间不一致。SwingGuard 和 LLM 规则实验的公开摘要未能证明目标与本项目一致。不要用高 Sharpe 摘要替代逐折原始结果。

## 来源索引

- Suwanphibun, Prakash, Soo (2026-12-11), *What Can Machine Learning Learn About Bitcoin's Next-Day Direction?* [arXiv](https://arxiv.org/abs/2612.18797) | [code and data](https://github.com/Shivesh777/MFE230P)
- Bysik, Ślepaczuk (2026-05-19), *Machine Learning-Based Bitcoin Trading Under Transaction Costs: Evidence From Walk-Forward Forecasting*. [arXiv](https://arxiv.org/abs/2606.00060)
- Bui, Nguyen (2026-02-12), *Systematic Trend-Following with Adaptive Portfolio Construction*. [arXiv](https://arxiv.org/abs/2602.11708)
- Su et al. (2026-10-09), *SwingGuard: Risk-Conditioned Multi-Agent Swing Trading with Dual-Timescale Governance*. [arXiv](https://arxiv.org/abs/2610.12988)
- *Writing Rules and Returns-Only Inputs for Better Evaluation of LLM Trading Agents in Financial Backtests across Three Markets* (2026-12-11). [arXiv](https://arxiv.org/abs/2612.17914)
