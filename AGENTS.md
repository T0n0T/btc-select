# AGENTS.md

BTC Select 是一个面向 OKX USDT 本位永续合约的桌面盯盘与离线模型研究工具，**仅接入公共行情，无交易所密钥管理、实盘或模拟盘下单功能**。桌面端聚焦行情监控、图表指标与模型管理；离线策略校验、因果训练与模型打包由本地 CLI（`btc-select-ctl model ...`）与 Agent Skills 完成。

开展模型训练、标签口径或研究工作前，请先查阅 [`docs/`](docs/) 下的相关文档（如 [model-training.md](docs/model-training.md)、[agent-training.md](docs/agent-training.md)、[model-packages.md](docs/model-packages.md)）以及 `.agents/skills/` 下的流程说明；`docs/research/` 已在 `.gitignore` 中屏蔽，仅作为本地离线归档使用。

## 架构与分层

项目由前端 UI、Rust 桌面壳/Python 引擎组成，通过管道 JSON Lines 通信；离线模型命令由 Rust CLI 直接分发到包内 Python `btc_select.cli`，不依赖运行中的桌面：

```text
Vue 3 前端 (src/) ──Tauri IPC──> Rust 壳/状态缓存 (src-tauri/) ──JSON Lines──> Python 引擎 (engine/btc_select/)
  主窗口 + 悬浮条                   Tokio 子进程管理 + 本机控制 CLI                  CCXT/Pro + SQLite + Feather + XGBoost
                                         │
                                         └── btc-select-ctl model ... ──> python -m btc_select.cli（本地离线，无授权/桌面要求）
```

| 层级 | 目录 | 核心模块与职责 |
|---|---|---|
| 前端 UI | `src/` | Vue 3 + TypeScript + Pinia + Naive UI + Lightweight Charts。`pages/`（自选看盘、模型管理、信号记录、设置）；`components/`（主窗口、悬浮条、K 线、模型导入/参考报告/版本列表与回放、设置分区）；`stores/app.ts` 与 `stores/frames.ts`（双窗口状态订阅、修订号与增量合并）；`api/` & `types/`（IPC 与模型类型）；`utils/`（指标、格式化）。桌面不包含研究工作台、训练启动入口或「设置 → 训练与策略」 |
| 桌面壳 | `src-tauri/src/` | Tauri 2 + Tokio。`main.rs`（窗口、托盘与退出）；`engine.rs`（Python 子进程生命周期、并发请求、超时与自动重启）；`state.rs`（共享缓存、窗口投影与修订号）；`control.rs`（本机控制通道，保留图表 `indicator.*` 命令的 `indicator-agent/grant.json` 授权）；`bin/btc-select-ctl.rs`（独立 CLI：`model ...` 调用本地 `btc_select.cli`，`indicator ...` 经桌面控制通道） |
| 引擎主流程 | `engine/btc_select/` | Python 3.12（CPU）。入口 `app.py`（盯盘、收盘调度、模型导入/导出/删除/手动启用）；`runtime/`（`ipc.py` 桌面命令与增量推送；`history.py` 15m Feather 行情缓存；`store.py` 自选、信号、模型与启用时间线；`market.py`、`replay.py`、`resources.py`）；`strategies/`（`loader.py` Freqtrade `IStrategy` 基线与插件校验，内置策略如 `ma_cross.py`、`macd_deep_reversal.py`）；`ml/`（`features.py` TA-Lib + 因果增量 CZSC 特征；`signals.py` 标签、去重、Wilson 区间与验收；`experiment_config.py` / `training.py` / `validation.py` 切分、Optuna 调参、sigmoid 校准；`model_packages.py` / `portable_model.py` 模型包导入导出与便携推理）；`cli.py`（离线 `model snapshot / strategies / check-causality / validate / train / export / verify`） |
| 配置与文档 | `docs/`、`examples/`、`.agents/skills/`、`scripts/`、`.github/workflows/` | 训练/CLI/模型包文档、可导入策略示例 [ExampleStrategy.py](examples/ExampleStrategy.py)、示例配置 [agent-experiment.json](examples/agent-experiment.json)、研究/策略开发 Skill、环境准备与安装包/验证脚本、双平台构建与便携性 CI（`release.yml`、`installed-integration.yml`、`model-portability.yml`） |

已移除 `engine/btc_select/research/` 以及桌面研究工作台/训练 GUI；离线训练与打包统一经 `engine/btc_select/cli.py` + `btc-select-ctl model ...` 完成。

### 运行期数据目录

- Linux 默认 `$XDG_DATA_HOME/io.btcselect.desktop`（未设 XDG 时为 `~/.local/share/io.btcselect.desktop`）；可用 `BTC_SELECT_DATA` 隔离测试或研究目录。
- `data/futures/` 存 15m Feather 行情，`models/<版本>/` 存模型、报告与策略副本，SQLite 存自选、信号、模型版本与启用时间线，`indicator-agent/grant.json` 存图表指标导入授权。开发、测试与离线研究中不要直接读写或修改用户真实数据目录。

## 代码库维护规范

1. **保持三层契约同步**
   - 修改桌面 IPC 命令、事件或数据结构时，须同步更新 `engine/btc_select/runtime/ipc.py` / `app.py`、`src-tauri/src/`（`protocol.rs`、`state.rs`、`engine.rs`、`control.rs`）以及 `src/types/`、`src/api/`、`src/stores/frames.ts`。
   - 修改离线 `model` 命令参数、JSON 输出或报告字段时，须同步更新 `engine/btc_select/cli.py`、`src-tauri/src/bin/btc-select-ctl.rs`、`docs/agent-training.md`、`.agents/skills/` 及相关脚本。
   - 引擎 IPC 读写与阻塞 I/O 分离：管道推送保持增量合并与独立修订号；文件读取、策略校验等耗时操作放线程执行，避免阻塞心跳和控制命令。`model` 离线命令的进度写 stderr，stdout 只输出单行 JSON。
   - 涉及版本发布时同步更新 `package.json`、`src-tauri/tauri.conf.json`、`src-tauri/Cargo.toml`、`engine/pyproject.toml`（PEP 440 格式）及锁文件；依赖变更需维护 `pnpm-lock.yaml`、`src-tauri/Cargo.lock`、`engine/uv.lock`（兼容 Linux x86_64 与 Windows x64）。
2. **目录与版本管理**
   - 临时脚本、中间结果、原始行情、离线模型与缓存写入仓库外或 `/data/`、`/research/`、`/models/`、`/artifacts/` 等忽略目录；不要将 `docs/research/` 下的冗余离线产物强行加入版本管理。
   - 保留工作区中非本任务的已有改动；未经明确要求，不提交、不推送、不打标签发布。
   - 新策略或研究逻辑按职责拆分独立模块，并保持 Ruff 规则（`line-length = 110`，`select = ["E4", "E7", "E9", "F", "B", "SIM114", "UP017", "UP035", "UP037", "UP041"]`）与跨平台兼容（Linux/Windows）。
3. **验证命令**（按改动范围执行）
   - 前端：`pnpm test`、`pnpm build`（含 `vue-tsc -b`）
   - Rust：`cargo fmt --manifest-path src-tauri/Cargo.toml --check`、`cargo clippy --locked --manifest-path src-tauri/Cargo.toml --all-targets --features custom-protocol -- -D warnings`、`cargo test --locked --manifest-path src-tauri/Cargo.toml --features custom-protocol`
   - Python：`cd engine && .venv/bin/ruff check btc_select tests && .venv/bin/python -m pytest -q`
   - 离线 CLI：`cd engine && .venv/bin/python -m btc_select.cli strategies --json`（源码态；安装版使用 `btc-select-ctl model strategies --json`）。
   - 安装包验证：`scripts/smoke-packaged.py`（引擎导入与握手、CLI 帮助/`model strategies`/未授权 `indicator list`、打包文件与文档链接）与 `scripts/verify-agent-training.py`（隔离目录内快照、因果检查、配置校验、两阶段训练、打包校验与桌面导入/手动启用）。
   - 历史研究报告仅本地归档于被 `.gitignore` 屏蔽的 `docs/research/`，不随仓库分发。
   - 需联网访问 OKX 时使用 `BTC_SELECT_PROXY` 环境变量，不硬编码代理或凭据。

## 模型与策略开发指南

1. **先读文档与保持职责解耦**
   - 离线分类训练、标签定义、时间切分、验收分支与配置字段说明见 [docs/model-training.md](docs/model-training.md)；`btc-select-ctl model ...` 命令、快照隔离与模型包交接流程见 [docs/agent-training.md](docs/agent-training.md)；模型包格式与推理兼容见 [docs/model-packages.md](docs/model-packages.md)。
   - 入场策略、特征、训练窗口、B/S 超参、资源配置与退出/风险模拟应保持分开配置。注意桌面主流程仅调用策略的 `advise_indicators` 和 `advise_entry`，**不会执行** `populate_exit_trend` / `custom_exit`；规则退出净收益与逐仓强平评估属于独立离线研究模块，不接入桌面分类训练或启用流程。
2. **编写策略与特征（严防未来函数泄漏）**
   - 可导入插件需为单文件 Freqtrade v3 `IStrategy`（参考 [ExampleStrategy.py](examples/ExampleStrategy.py)），提供 `populate_indicators`、`populate_entry_trend`、数值型 `%` 特征、`enter_long` / `enter_short`（推荐 `trend` 列：`up` / `down` / `flat`）。
   - 高周期（4h / 1d / 1M）聚合必须严格按 UTC 对齐，决策时点只使用已收盘或截至当前时刻的临时数据；CZSC 特征按时间顺序增量更新，不得回填分型或笔；先裁剪数据范围再计算指标与特征。
   - 改写决策点之后的行情时，决策点特征与信号必须逐值不变（须运行 `btc-select-ctl model check-causality ...` 并编写点时因果测试）。
   - 插件以当前用户权限执行，只导入可信代码；桌面模型导入不会执行策略快照，但回放与盯盘会执行。Agent 研究不得绕过 `btc-select-ctl` 权限边界或直接写入桌面数据目录。
3. **训练、验证与评估约束**
   - 拟合、校准、滚动验证与封存集合严格分离，按标签最终结算时间 purge 跨界样本；特征顺序、缺失处理、预处理与校准器随模型版本保存，确保推理与训练一致。
   - 纯研究路径（`model train --research-only`）只能读取物理裁剪后的 `< sealed_start` 数据，不得读取封存区间或生成可导入模型；Stage 2（`--frozen-from`）冻结特征顺序、窗口、策略参数与超参，不再搜索或比较。模型登记、方向通过与手动启用是独立状态，**不得自动启用模型**（包括桌面导入模型包后）。
   - 离线策略评估需同时计入双边手续费与模拟滑点（并注明是否含资金费），分别报告 B/S 方向、样本量、零提醒季度、回撤/尾部风险与匹配随机基准超额；已多次查看的历史区间只能标注为探索性筛选，冻结后须以新行情做前瞻观察。
   - 模型包交接：默认不读写用户真实桌面数据目录；由用户手动在桌面「模型管理 → 导入模型包」，核对参考指标/回放后手动「启用版本」，可「停用盯盘」「导出模型」或「删除版本」。
   - 修改模型包格式、特征预处理或原生 XGBoost 推理路径时，必须保证 [model_packages.py](engine/btc_select/ml/model_packages.py) / [portable_model.py](engine/btc_select/ml/portable_model.py) 与对应测试（`test_portable_model.py`）通过，不破坏已有 v2 模型包兼容。
