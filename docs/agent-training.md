# 外部 Agent 研究与人工验收

发布版的本机研究接口面向用户信任的 Agent，支持通过配置迭代策略参数、特征、窗口和 B/S 模型超参数。新增算法代码与任意依赖安装属于后续扩展。

## 先准备研究

1. 在数据管理中下载至少 820 天连续、已收盘的 15 分钟行情。只有可用研究折的窗口才参与训练，长窗口需要更多历史。
2. 在训练页打开研究面板，选择合约、基线策略、允许的策略版本和主要观察档位。标准标签与波段标签分别创建研究。
3. 分别设置总预算与基线配置，在「训练历史」选择授权研究可用的总区间。总预算包含基线、失败尝试和后续变体。线程数、累计时间、磁盘和搜索次数分别限制。
4. 创建研究后先运行基线。每个研究固定一份行情内容快照，后续同步不改变该研究的输入。
5. 创建有有效期的授权。界面只显示凭据文件路径。将路径提供给受信任的 Agent，避免把文件正文放进聊天、日志或版本库。

研究可整体暂停、恢复和关闭，也可在界面调整累计预算。关闭研究会停止研究实验并撤销全部授权，已启动验收继续保留，关闭后不能重新开放。仅在任务停止后允许清理研究产物，清理保留验收使用史、正式模型与已有报告索引。

研究目录与下载历史独立。删除下载历史会保留被实验引用的研究快照。封存使用记录也独立保存，不能通过清理研究或更换策略消除使用史。

## 配套 Agent Skills（推荐）

仓库内置了两份按需加载的 Skill（无需额外部署 MCP Server，支持终端的 Agent 自动发现）：

- [btc-select-research](../.agents/skills/btc-select-research/SKILL.md)：面向桌面授权研究，规范 `btc-select-ctl` 的能力检查、单变量假设提交（含特征自动消融/白名单与标签退出参数）、共同折对比及提交人工推荐流程。
- [btc-select-strategy-dev](../.agents/skills/btc-select-strategy-dev/SKILL.md)：面向工作区新策略研发，固化随机基准校验、Freqtrade v3 `IStrategy` 因果编码、点时扰动测试与离线两阶段训练验收流程。

在桌面「外部 Agent 授权」卡片中可直接点击 **「复制 Agent 启动提示」**，一键带入研究信息与授权路径（不含凭据正文）启动本机 Agent。

## 使用 CLI

Ubuntu 安装后命令为 `btc-select-ctl`。Windows 的 `btc-select-ctl.exe` 位于应用安装目录，可以使用完整路径调用。无需系统 Python，也无需打开调试端口。桌面必须运行，且授权文件必须有效。

Linux shell 可先设置凭据文件路径。

```sh
export BTC_SELECT_GRANT='/绝对路径/research/grants/grant_....json'
btc-select-ctl capabilities --json
btc-select-ctl study get --json
btc-select-ctl experiment list --limit 20 --offset 0 --json
```

Windows PowerShell 对应调用如下。

```powershell
$env:BTC_SELECT_GRANT = 'C:\Users\用户\AppData\Local\io.btcselect.desktop\research\grants\grant_....json'
& 'C:\安装目录\btc-select-ctl.exe' capabilities --json
```

也可以在每次调用中提供 `--grant <文件路径>`。文件路径由桌面实际返回值决定，示例不限定用户数据目录。

先校验配置，再提交。

```sh
btc-select-ctl experiment validate --file agent-experiment.json --json
btc-select-ctl experiment submit --file agent-experiment.json --request-id experiment_001 --json
btc-select-ctl experiment get run_实际编号 --json
btc-select-ctl experiment report run_实际编号 --limit 20 --offset 0 --json
btc-select-ctl experiment trials run_实际编号 --limit 20 --offset 0 --json
btc-select-ctl experiment pause run_实际编号 --json
btc-select-ctl experiment resume run_实际编号 --json
btc-select-ctl experiment cancel run_实际编号 --json
```

请求立即返回实验编号，训练在后台排队。调用超时后，保留原请求编号重试，可避免重复创建。相同编号配合不同内容会返回冲突。请求编号仅支持英文字母、数字、下划线和连字符，最长 128 个字符。实验配置修改后必须创建新实验。

## 配置维度分别生效

安装包包含 [agent-experiment.json](../examples/agent-experiment.json)。示例选择最近 900 天，其中研究期 535 天，可做 1 个 90 天验证期。若研究上限小于 900 天，请省略示例中的 `history_days` 以继承基线。示例固定 B 的树深、关闭 CZSC、限制为一年拟合窗口并关闭搜索。默认桌面基线也关闭搜索，用户可分别设置策略与 B/S 搜索次数或范围。固定字段不会产生搜索试验预留。它用于验证调用流程，无改善保证。正式研究可以扩大各自预算。

| 配置 | 作用 |
|---|---|
| `features.czsc` | `true`、`false` 或 `"auto"`，分别为启用、关闭或比较 |
| `features.include`、`features.exclude` | 选择或排除 `%` 开头的实际数值特征。空特征集与未来标签列会拒绝 |
| `history_days` | 总历史，含封存年。从末根已收盘 15 分钟线向前取至少 820 个整天，或用 `"full"` 取当前研究快照全部历史 |
| `windows` | 每折允许拟合的历史窗口。可用 `1y`、`2y`、`3y`、`full` 的非空子集，`full` 只覆盖所选研究期内本折之前的数据 |
| `strategy_params` | 已许可策略声明的整数参数，支持固定值或 `min/max/step` 范围 |
| `xgb.B`、`xgb.S` | 各自的七项 XGBoost 参数，支持固定值与搜索区间 |
| `search.strategy_trials` | 策略搜索总试验数 |
| `search.xgb_trials.B`、`search.xgb_trials.S` | 两个方向独立的模型搜索次数 |
| `search.seed` | 可复现种子，环境信息另行记录 |
| `resources.threads` | 单实验申请线程，受全局资源与授权上限约束 |
| `resources.max_runtime_seconds` | 单实验累计运行时限，暂停及排队不计费 |
| `resources.max_disk_bytes` | 单实验产物磁盘上限 |

省略字段继承本研究的基线。`parent_run_id` 只记录实验来源。复制完整配置后做单变量修改更便于解释效果。`capabilities` 返回实际支持的策略、参数边界和资源说明，`experiment validate` 返回展开配置及差异。固定参数不会被后续搜索覆盖，未知字段和非法范围会拒绝。

基线也消耗总预算。提交时预留运行时长、试验次数与产物空间，停止后按实际消耗结算。申请过大的单次预算可能导致其他实验无法排队。同合约串行运行，手动训练与研究共用最多两个训练进程槽。CPU 或内存压力会暂停工作，手动暂停状态单独保留。

### 调整总区间

桌面默认 1095 天。至少留出 365 天拟合、90 天验证和 365 天封存。行情充足时，默认研究期有 730 天、最多 4 个连续验证期，可比较 `1y` 和 `full`。窗口不足时跳过该窗口，若没有可验证的窗口会拒绝提交。保留本地完整行情，研究快照只覆盖所选范围。新下载数据不会移动已有研究和断点的截止线。

Agent 先查看 `capabilities` 的 `config.history_days`。其中 `study_limit` 指基线选择的上限。只改变总区间的变体可以直接提交 `{"history_days": 910}`，其他字段继承基线。可再缩短或恢复到原研究的整个快照。选择超过本地长度的基线时使用实际可用行情。需要更多历史时请在桌面另建研究。同一快照中不同区间的实验只比较双方日期完全一致且都评估过的验证折。

内置 `SqueezeTrend4h` 在 4 小时收盘筛选收缩突破，使用最后一个完整小时和最近已收盘日线的特征。桌面与 Agent 的概率训练沿用 24 小时标签。独立的 [20 倍逐仓回放与收益回归](research/2026-12-20-isolated-trend-4h.md) 需要成交价、标记价和资金费率，参数文件只供离线脚本使用。

内置 `MaCross4h` 的 `strategy_params.crossing_id` 支持 0–9。编号 0–3 分别为价格穿越 4h MA48、MA96、MA144、MA200，编号 4–9 为六组均线交叉，完整映射见[均线穿越研究](research/2026-12-20-ma-cross-4h.md#入场)。创建研究时需将该策略加入许可清单。Agent 的训练继续使用统一 24 小时方向标签，策略文件中的出场方法不会参与计算。[ma-cross-4h.json](../examples/ma-cross-4h.json) 使用独立离线研究格式，不能直接传给 `experiment submit`。

## 比较和推荐

```sh
btc-select-ctl experiment compare --baseline baseline_实际编号 --candidate run_实际编号 --json
btc-select-ctl recommendation submit --file recommendation.json --request-id recommendation_001 --json
```

推荐文件示例如下。

```json
{
  "candidate_id": "run_实际编号",
  "summary": "描述假设、实际差异与共同验证折上的证据",
  "risks": ["列出退化方向、样本不足和多次选择偏差"]
}
```

研究必须具备相同合约、快照、标签和评分规则。比较使用实际日期对齐的共同折，按提醒数汇总命中率，并分别报告 B/S。没有共同折、样本不足或没有改善时可以不推荐。收益序列统计不包含完整仓位和成交约束，不能当作实际账户收益。

Agent 可以读取自己的授权研究、提交与控制自己创建的实验、比较和推荐。它不能启用模型、发起封存验收、修改门槛、管理其他授权的实验或读取封存成绩。原始日志和文件路径不会通过研究报告接口提供。

## 人工验收与启用

用户在桌面选择已完成候选并发起验收。引擎冻结特征顺序、窗口、策略与模型参数，在研究数据上拟合，记录模型内容摘要后才评分封存区间。验收不再搜索参数。

每次实际读取封存区间前记录使用历史。若与已有训练、验收或导入模型的封存区间重叠（或存在日期不明的旧模型记录），界面会提前提示历史评估次数与来源，并把结果诚实标记为**探索性**回测；**仍会正常登记到模型列表**供人工审核与手动启用（不会自动启用）。标准规则使用 24 小时标签，波段规则使用 72 小时 ATR 标签及其独立或联合验收条件。50% 至 80% 七个档位及现有门槛保持不变。由于历史数据有限，冻结后的新行情前瞻观察才是真正的样本外验证。

## 撤销、恢复与错误

在桌面撤销授权后，后续请求立即拒绝，相关活动实验停止并保留断点。授权到期也会停止实验。退出桌面终止训练进程，下次打开后由用户或有效授权显式恢复。恢复校验快照、配置、策略、引擎代码和依赖版本。冻结验收失败或中断后，桌面可恢复原冻结候选，已使用的封存区间记录持续保留。原实验运行时限已耗尽时应创建新实验，已用预算不会清零。

CLI 的 stdout 始终是一行 JSON，成功包含 `ok=true` 与 `result`，失败包含 `ok=false`、`error.code`、`error.message`，stderr 仅供简短诊断。

| 退出码 | 含义 |
|---|---|
| 0 | 成功 |
| 2 | 请求格式、大小或参数格式错误 |
| 3 | 桌面未运行、端点关闭或失效 |
| 4 | 授权无效、到期或已撤销 |
| 5 | 方法或操作超出授权 |
| 6 | 配置无效 |
| 7 | 对象不存在 |
| 8 | 请求冲突 |
| 9 | 预算不足 |
| 10–13 | 队列满、引擎不可用、限流、超时 |
| 1 | 其他内部错误 |

本机接口默认无授权不监听。Linux 使用私有 Unix socket，Windows 使用当前用户命名管道。同一数据目录只有一个桌面实例。拥有该操作系统账户完整文件权限的 Agent 仍能直接访问本地文件，这一接口没有提供系统级沙箱。请仅授权受信任的 Agent。

## 验证范围

构建、安装、真实训练和跨平台运行记录见 [验证记录](../VERIFICATION.md)。CI 工作流的存在不表示对应平台已经验收。新增策略与特征代码、训练器、校准器及 MCP 封装属于后续独立扩展规划（原 P8，暂未纳入第一版）。


### 安装包真实研究复现

包内提供 `scripts/verify-agent-training.py`，须使用包内 Python、已有的真实 Feather 行情副本和全新输出目录。脚本只写隔离目录，自动验证基线、已授权安装版 CLI、幂等、暂停续训、取消、比较、推荐、人工入口验收、重叠诊断和撤销授权。Linux 需要图形会话，可使用 Xvfb。完整真实训练可能需要数分钟，输出包含最终验收结果，请勿把该目录提供给用于研究的 Agent。

```sh
/opt/btc-select/engine/.venv/bin/python /opt/btc-select/scripts/verify-agent-training.py \
  --history /绝对路径/BTC历史副本.feather \
  --output /绝对路径/尚不存在的验证目录 \
  --engine /opt/btc-select/engine \
  --app /usr/bin/btc-select --cli /usr/bin/btc-select-ctl
```

安装版操作说明在 Ubuntu 的 `/opt/btc-select/docs/` 和 Windows 的安装目录 `docs/` 中。发布 CI 的自动 smoke 检查包内引擎、协议、CLI 拒绝未授权和文档链接。手动安装集成工作流另生成固定的 840 天合成行情，执行包内研究和验收流程。合成结果仅验证功能，真实历史、实际在线和桌面操作验收需单独记录。
