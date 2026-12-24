# 离线模型研究与桌面模型管理

BTC Select 桌面端负责行情盯盘、图表指标与模型管理，不再提供研究工作台、训练启动入口或「设置 → 训练与策略」。策略校验、两阶段离线训练与模型打包由本机 `btc-select-ctl model ...` CLI 完成；用户核对指标后在桌面「模型管理」中手动导入、启用或停用模型。

## 配套 Agent Skills（推荐）

仓库内置两份按需加载的 Skill（无需额外部署 MCP Server，支持终端的 Agent 自动发现）：

- [btc-select-research](../.agents/skills/btc-select-research/SKILL.md)：面向无授权（grant-free）离线模型研究，规范 `btc-select-ctl model` 的快照、校验、Stage 1 迭代、Stage 2 冻结评估、打包校验与交接流程。
- [btc-select-strategy-dev](../.agents/skills/btc-select-strategy-dev/SKILL.md)：面向工作区新策略研发，固化随机基准校验、Freqtrade v3 `IStrategy` 因果编码、点时扰动测试与离线两阶段训练流程。

## 命令分层与运行前提

`btc-select-ctl` 有两组命令：

| 命令组 | 运行方式 | 权限与前提 |
|---|---|---|
| `model snapshot/strategies/check-causality/validate/train/export/verify` | 分发到包内 Python `python -m btc_select.cli ...` | 本地离线运行，**无需桌面运行，也无需 grant 文件**；只读写显式传入的本地路径 |
| `indicator import/list/activate/deactivate/remove/export` | 经桌面本机控制通道 | 桌面必须运行，使用数据目录下 `indicator-agent/grant.json` 的独立指标授权 |

Ubuntu 安装后 CLI 为 `btc-select-ctl`；Windows 的 `btc-select-ctl.exe` 位于应用安装目录。无需系统 Python。需要显式指定引擎目录时（测试或便携环境），可设置 `BTC_SELECT_ENGINE=<engine_dir>`。`$BTC_SELECT_DATA` 只影响 `model snapshot` 未传 `--data-dir` 时的默认读取目录，以及 `indicator` 查找授权的位置。

### 数据隔离与安全边界

- `model snapshot` 对源数据目录只读；研究过程仍应使用隔离的数据副本，通过 `--data-dir` 指定，并将快照、Stage 1/2 输出和 `.btcmodel.zip` 写到仓库外或忽略目录（如 `/tmp/btc-research-*`）。
- **绝不修改**用户真实桌面数据目录（Linux 默认 `$XDG_DATA_HOME/io.btcselect.desktop`，未设 XDG 时为 `~/.local/share/io.btcselect.desktop`；Windows 为对应本地应用数据目录）。
- 模型导入桌面后**不会自动启用**；用户必须在界面手动「启用版本」。Agent 也不得直接写桌面数据目录或数据库。

## `model` 命令速查

所有命令成功时 stdout 输出单行 JSON：`{"protocol_version":1,"ok":true,"result":{...}}`；失败时为 `{"protocol_version":1,"ok":false,"error":{"code":"...","message":"..."}}` 并返回非零退出码。`model train` 的进度日志写入 stderr，不会污染 stdout。

### 1. 导出隔离快照：`model snapshot`

```sh
btc-select-ctl model snapshot --symbol BTC --data-dir /path/to/isolated_data \
  --out /tmp/btc-research/snapshot --sealed-days 365 --json
```
- 从 `<data-dir>/data/futures/<SYM>_USDT_USDT-15m-futures.feather`（或单文件 Feather）只读读取 15m 历史。
- 默认 `--sealed-days 365`：物理裁剪出 `< sealed_start` 的行写入
  `research_only_before_sealed_start.feather`，并在同目录写 `snapshot.json`，包含
  `symbol`、`research_only`、`sealed_days`、`sealed_start_utc`、`source_rows`、`rows`、
  `start_utc`、`last_bar_open_utc`、`end_exclusive_utc`、`file`、`sha256`、`source_file`。
- 若 `--sealed-days 0`，输出完整历史副本（`research_only: false`），不用于 Stage 1 研究。
- 输出目录非空时需显式 `--force` 覆盖。

### 2. 策略列表与校验：`model strategies`

```sh
btc-select-ctl model strategies --json
btc-select-ctl model strategies --strategy /abs/path/CustomStrategy.py --json
```
不带 `--strategy` 时返回内置策略（`builtin_strategies` 与每个策略的 `label_version`、参数、`%` 特征列表）。带 `--strategy` 时校验单个自定义 `.py` 是否符合 Freqtrade v3 `IStrategy` 约定并返回元数据。

### 3. 点时因果性检查：`model check-causality`

```sh
btc-select-ctl model check-causality --strategy Baseline \
  --input /tmp/btc-research/snapshot --symbol BTC --no-czsc --checks 3 --json
btc-select-ctl model check-causality --strategy /abs/path/CustomStrategy.py \
  --input /path/to/15m.feather --symbol BTC --czsc --params '{"rsi_period":14}' --json
```
- 默认使用 3600 根合成 15m K 线；提供 `--input` 时读取该目录/Feather（最多取最后 6000 根）。
- 在 UTC 4h 决策点执行前缀截断与未来 OHLCV `1.85x` 扰动，逐值比对全部 `%` 特征、`trend`、
  `enter_long`、`enter_short`；失败时返回 `causality_failed` 及至多 20 条差异明细。
- 至少需要 400 根 15m K 线。

### 4. 配置校验：`model validate`

```sh
btc-select-ctl model validate --config examples/agent-experiment.json --json
btc-select-ctl model validate --config /tmp/variant.json --strategy Baseline --json
```
展开并校验配置，返回 `valid: true` 与完整 `resolved_config`；未知字段、非法范围、策略/标签不兼容会返回 `invalid_config`。配置中的 `strategy` 可被 `--strategy` 覆盖（自定义 `.py` 路径作为策略引用时，训练会把策略快照复制进模型目录）。

### 5. 离线训练：`model train`

```sh
# Stage 1：纯研究，只读取 < sealed_start 快照
btc-select-ctl model train --symbol BTC --input /tmp/btc-research/snapshot \
  --output /tmp/btc-research/stage1 --config /path/to/config.json \
  --version research-v1 --research-only --threads 2 --json

# Stage 2：冻结选择，在完整历史上拟合并单次评估封存年，同时导出模型包
btc-select-ctl model train --symbol BTC --input /path/to/isolated_data \
  --output /tmp/btc-research/stage2 --config /path/to/config.json \
  --version frozen-v1 --frozen-from /tmp/btc-research/stage1/report.json \
  --package /tmp/btc-research/frozen-v1.btcmodel.zip --threads 2 --json
```
- `--input` 可以是 15m Feather 文件或目录。目录定位优先 `research_only_before_sealed_start.feather`，
  其次 `data/futures/<SYM>_USDT_USDT-15m-futures.feather`、`futures/...` 或唯一 Feather。
  **Stage 2 必须传入包含封存年的完整数据目录或 Feather，不能传 Stage 1 的裁剪快照目录。**
- `--research-only` 与 `--frozen-from` 互斥；`--research-only` 不允许配合 `--package`。
- Stage 1 输出 `report.json`（`mode: "research"`、`research_only: true`、
  `sealed_test.status: "not_evaluated"`、无 `manifest.json`），不读取封存区间、不生成可导入模型。
- Stage 2 从 Stage 1 报告读取 `selection`，冻结特征顺序、窗口、策略参数与 XGBoost 超参，
  跳过所有搜索与比较；使用与 Stage 1 **完全相同**的 `--config`（尤其 `label`、`features`），
  在完整数据上重新按相同边界切分并拟合，随后单次评估封存年，写出 `manifest.json` /
  `report.json`（`mode: "frozen"`、`selection.frozen: true`、`sealed_test.status: "evaluated"`）。
- `--package` 可在 Stage 2 结束后立即打包并校验 `.btcmodel.zip`。
- `--version` 覆盖模型版本名（默认输出目录名）；`--threads` 限制线程（1–64）；`--trials`
  在未传 `--config` 时使用；`--history-days <N|full>` 覆盖配置中的 `history_days`（与配置冲突时拒绝）。
- 输出目录非空时需显式 `--force` 覆盖。

### 6. 打包与独立验证：`model export` / `model verify`

```sh
btc-select-ctl model export --model-dir /tmp/btc-research/stage2 \
  --out /tmp/btc-research/frozen-v1.btcmodel.zip --force --json

btc-select-ctl model verify --package /tmp/btc-research/frozen-v1.btcmodel.zip \
  --input /path/to/isolated_data --replay-out /tmp/btc-research/replay.csv \
  --tier 55 --json
```
- `model export` 可打包单模型推理 v1 或集成推理 v2 的已训练模型目录，输出路径须以 `.zip` 结尾
  （推荐命名 `*.btcmodel.zip`），并返回 `sha256`、`symbol`、`version`、`strategy`。
- `model verify` 校验 ZIP 与逐文件 SHA-256、模型身份、原生 CPU XGBoost Booster 与推理探针
  （`atol=1e-6`）；传入 `--input` 时额外在 15m 历史上回放，统计各方向候选/提醒并可写
  `--replay-out` CSV（`--tier` 为 50–80 的整数档位，默认 55）。回放包含训练样本，仅用于推理
  一致性复核，不代表前瞻表现。

## 实验配置字段

安装包包含 [agent-experiment.json](../examples/agent-experiment.json)，它是一个可直接
`model validate` / `model train` 的示例：`strategy` 为 `Baseline`、最近 900 天、
`windows: ["1y"]`、关闭 CZSC、固定 B 的 `max_depth=3`、关闭搜索（`seed: 42`）、
单线程及资源字段。它只用于验证调用流程，无改善保证。配置中不接受 `hypothesis` 字段；
假设请记录在实验备注或报告中。

| 配置 | 作用 |
|---|---|
| `schema_version` | 当前为 `1` |
| `strategy` | 内置策略名或自定义策略 `.py` 路径（可被 `--strategy` 覆盖） |
| `label` | 标签与退出/成本参数（如 `atr_barrier` 的 TP/SL/horizon/fee/slippage） |
| `features.czsc` | `true`、`false` 或 `"auto"`，分别为启用、关闭或比较 CZSC |
| `features.include`、`features.exclude` | 选择或排除 `%` 开头的实际数值特征；空特征集与未来标签列会拒绝 |
| `features.ablation` | `"auto"` 启用基于滚动折的特征自动消融 |
| `history_days` | 总历史，含封存年；至少 820 天的整数或 `"full"`（默认 1095 天） |
| `windows` | 每折允许拟合的历史窗口，可用 `1y`、`2y`、`3y`、`full` 的非空子集 |
| `strategy_params` | 策略声明的整数参数，支持固定值或 `min/max/step` 范围 |
| `xgb.B`、`xgb.S` | 各自七项 XGBoost 参数，支持固定值与搜索区间 |
| `search.strategy_trials` | 策略搜索总试验数 |
| `search.xgb_trials.B`、`search.xgb_trials.S` | 两方向独立的模型搜索次数 |
| `search.seed` | 可复现种子 |
| `resources.threads` | 线程数（命令行 `--threads` 会覆盖写入配置） |
| `resources.max_runtime_seconds`、`resources.max_disk_bytes` | 配置校验与兼容字段；离线 CLI 直接运行进程，不设独立预算账本 |

固定字段不会被搜索覆盖。完成一次探索后只做单变量修改更便于解释效果；内置策略的参数边界和
特征可通过 `model strategies --json` 查看。注意内置 `MaCross4h` 等的策略参数与标签口径以
元数据与 [model-training.md](model-training.md) 为准。

## 桌面模型管理

用户在桌面「模型管理」页完成模型生命周期操作：

1. 点击 **导入模型包** 选择 `.btcmodel.zip`；导入前会校验包完整性、推理文件与特征探针。
2. 导入后不会自动启用。可在版本列表查看该版本（待启用状态）及参考指标、封存评估或历史回放报告。
3. 用户手动点击 **启用版本**（下一根 15m 收盘生效）或 **停用盯盘**；也可 **导出模型** 生成
   `.btcmodel.zip`，或对未启用且无历史引用/信号的版本 **删除版本**。
4. 导入模型携带的是历史评估参考，不代替冻结后的前瞻观察；界面会保留封存评估状态与使用记录。

## 图表指标命令（`indicator`）

图表 JSON 指标的导入、列表、启停、删除与导出仍通过桌面控制通道完成，详见
[主图 JSON 指标文件](chart-indicator-files.md)：

```sh
btc-select-ctl indicator import --file examples/indicators/double-volume-color.json --json
btc-select-ctl indicator list --json
btc-select-ctl indicator activate <指标ID或标题> --json
btc-select-ctl indicator deactivate --json
btc-select-ctl indicator remove <指标ID或标题> --json
btc-select-ctl indicator export <指标ID或标题> --out /tmp/indicator.json --json
```
该组命令要求桌面正在运行；授权文件为 `<data>/indicator-agent/grant.json`，无权或未运行时
仍返回机器可读 JSON 错误与非零退出码。

## 安装包真实模型生命周期验证

包内提供 `scripts/verify-agent-training.py`，须使用包内 Python、已有的真实 Feather 行情副本和
全新输出目录。脚本只写隔离目录：把行情副本复制到隔离的桌面数据目录，依次执行
`model strategies` → `model snapshot` → `model check-causality` → `model validate` →
`model train --research-only`（Stage 1）→ `model train --frozen-from ... --package`（Stage 2
与导出）→ `model verify --replay-out`，最后在隔离数据目录验证桌面
`Desktop.import_model(...)` 不会自动启用且手动 `activate` 后进入待接管状态。无需网络。

```sh
/opt/btc-select/engine/.venv/bin/python /opt/btc-select/scripts/verify-agent-training.py \
  --history /绝对路径/BTC历史副本.feather \
  --output /绝对路径/尚不存在的验证目录 \
  --engine /opt/btc-select/engine \
  --app /usr/bin/btc-select --cli /usr/bin/btc-select-ctl
```
完整训练可能需要数分钟；输出目录包含封存评估与模型包，请勿提供给用于后续研究的 Agent。

安装版操作说明在 Ubuntu 的 `/opt/btc-select/docs/` 和 Windows 安装目录的 `docs/` 中。发布 CI
的自动 smoke 检查包内引擎与 CLI 导入、JSON Lines 握手、`--help` 列出 `model`/`indicator`、
`model strategies --json`、未授权 `indicator list --json` 的机器可读错误以及打包文档链接。手动
安装集成工作流另生成固定的 840 天合成行情，执行上述包内模型生命周期验证。合成结果仅验证功能，
真实历史、实际在线与桌面操作验收需单独记录。

验证历史见 [验证记录](../VERIFICATION.md)。
