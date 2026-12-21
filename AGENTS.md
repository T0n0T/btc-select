# AGENTS.md

BTC Select 是一个面向 OKX USDT 本位永续合约的桌面盯盘与离线模型研究工具，**仅接入公共行情，无交易所密钥管理、实盘或模拟盘下单功能**。

开展模型训练、标签口径或研究工作前，请先查阅 [`docs/`](docs/) 下的相关文档（如 [model-training.md](docs/model-training.md)、[agent-training.md](docs/agent-training.md)、[model-packages.md](docs/model-packages.md) 以及已有实验复盘）；`docs/research/` 已在 `.gitignore` 中屏蔽，仅作为本地离线归档使用。

## 架构与分层

项目由前端 UI、Rust 桌面壳和 Python 量化引擎三层组成，通过管道 JSON Lines 通信：

```text
Vue 3 前端 (src/) ──Tauri IPC──> Rust 壳/状态缓存 (src-tauri/) ──JSON Lines──> Python 引擎 (engine/btc_select/)
  主窗口 + 悬浮条                   Tokio 子进程管理 + 授权 CLI                  CCXT/Pro + SQLite + Feather + XGBoost
```

| 层级 | 目录 | 核心模块与职责 |
|---|---|---|
| 前端 UI | `src/` | Vue 3 + TypeScript + Pinia + Naive UI + Lightweight Charts。`pages/`（自选、训练、信号、设置）；`components/`（主窗口、悬浮条、K 线、研究面板、滚动报告）；`stores/app.ts` 与 `stores/frames.ts`（双窗口状态订阅、修订号与增量合并）；`api/` & `types/`（IPC 与研究类型）；`utils/`（指标、格式化、研究配置归一化） |
| 桌面壳 | `src-tauri/src/` | Tauri 2 + Tokio。`main.rs`（窗口、托盘与退出）；`engine.rs`（Python 子进程生命周期、并发请求、超时与自动重启）；`state.rs`（共享缓存、窗口投影与修订号）；`control.rs` 与 `bin/btc-select-ctl.rs`（本机授权控制通道与独立 CLI） |
| 引擎主流程 | `engine/btc_select/` | Python 3.12（CPU）。`app.py` / `ipc.py`（命令、收盘调度与增量推送）；`market.py` / `history.py` / `candles.py`（OKX 公共行情、15m Feather 缓存、UTC 聚合）；`features.py`（TA-Lib + 因果增量 CZSC 特征）；`strategy.py`（Freqtrade `IStrategy` 基线与插件校验）；`signals.py`（标签、去重、Wilson 区间与验收）；`training.py` / `validation.py` / `experiment_config.py`（切分、Optuna 调参、sigmoid 校准）；`jobs.py` / `resources.py`（最多 2 个训练槽与 CPU 资源控制）；`replay.py` / `store.py`（在线评分、离线补算、SQLite 状态）；`model_packages.py` / `portable_model.py`（模型包导入导出与便携推理） |
| Agent 研究 | `engine/btc_select/` | `research.py`、`research_jobs.py`、`research_budget.py`、`research_reports.py`、`research_store.py`、`snapshots.py`（固定快照、预算执行、纯研究隔离封存数据与人工冻结验收） |
| 离线研究 | `engine/btc_select/` + `scripts/` | `*_exit*.py`、`*_research.py`、`derivative_features.py`、`nominal_*.py` 及 `scripts/research-*.py`。与桌面主训练流程解耦，产物不自动登记或启用模型 |
| 配置与文档 | `docs/`、`examples/`、`scripts/`、`.github/workflows/` | 训练/接口/模型包文档、可导入策略示例 [ExampleStrategy.py](examples/ExampleStrategy.py)、环境准备与安装包脚本、双平台构建与便携性 CI（`release.yml`、`installed-integration.yml`、`model-portability.yml`） |

### 运行期数据目录

- Linux 默认 `$XDG_DATA_HOME/io.btcselect.desktop`（未设 XDG 时为 `~/.local/share/io.btcselect.desktop`）；可用 `BTC_SELECT_DATA` 隔离测试或研究目录。
- `data/futures/` 存 15m Feather 行情，`models/<版本>/` 存模型、报告与策略副本，SQLite 存自选、信号与版本时间线。开发与测试中不要直接读写用户真实数据目录。

## 代码库维护规范

1. **保持三层契约同步**
   - 修改 IPC 命令、事件或数据结构时，须同步更新 `engine/btc_select/ipc.py` / `app.py`、`src-tauri/src/`（`protocol.rs`、`state.rs`、`engine.rs`、`control.rs`）以及 `src/types/`、`src/api/`、`src/stores/frames.ts`。
   - 引擎 IPC 读写与阻塞 I/O 分离：管道推送保持增量合并与独立修订号；文件读取、策略校验等耗时操作放线程执行，避免阻塞心跳和控制命令。
   - 涉及版本发布时同步更新 `package.json`、`src-tauri/tauri.conf.json`、`src-tauri/Cargo.toml`、`engine/pyproject.toml`（PEP 440 格式）及锁文件；依赖变更需维护 `pnpm-lock.yaml`、`src-tauri/Cargo.lock`、`engine/uv.lock`（兼容 Linux x86_64 与 Windows x64）。
2. **目录与版本管理**
   - 临时脚本、中间结果、原始行情与缓存写入仓库外或 `/data/`、`/research/`、`/models/`、`/artifacts/` 等忽略目录；不要将 `docs/research/` 下的冗余离线产物强行加入版本管理。
   - 保留工作区中非本任务的已有改动；未经明确要求，不提交、不推送、不打标签发布。
   - 新策略或研究逻辑按职责拆分独立模块，并保持 Ruff 规则（`line-length = 110`，`select = ["E4", "E7", "E9", "F"]`）与跨平台兼容（Linux/Windows）。
3. **验证命令**（按改动范围执行）
   - 前端：`pnpm test`、`pnpm build`（含 `vue-tsc -b`）
   - Rust：`cargo fmt --manifest-path src-tauri/Cargo.toml --check`、`cargo clippy --locked --manifest-path src-tauri/Cargo.toml --all-targets --features custom-protocol -- -D warnings`、`cargo test --locked --manifest-path src-tauri/Cargo.toml --features custom-protocol`
   - Python：`cd engine && .venv/bin/ruff check btc_select tests && .venv/bin/python -m pytest -q`
   - 需联网访问 OKX 时使用 `BTC_SELECT_PROXY` 环境变量，不硬编码代理或凭据。

## 模型与策略开发指南

1. **先读文档与保持职责解耦**
   - 桌面分类训练、标签定义、时间切分、验收分支与配置字段说明见 [docs/model-training.md](docs/model-training.md)；授权研究接口与预算边界见 [docs/agent-training.md](docs/agent-training.md)；模型包格式与推理兼容见 [docs/model-packages.md](docs/model-packages.md)。
   - 入场策略、特征、训练窗口、B/S 超参、资源配置与退出/风险模拟应保持分开配置。注意桌面主流程当前仅调用策略的 `advise_indicators` 和 `advise_entry`，**不会执行** `populate_exit_trend` / `custom_exit`；规则退出净收益与逐仓强平评估属于独立离线研究模块。
2. **编写策略与特征（严防未来函数泄漏）**
   - 可导入插件需为单文件 Freqtrade v3 `IStrategy`（参考 [ExampleStrategy.py](examples/ExampleStrategy.py)），提供 `populate_indicators`、`populate_entry_trend`、数值型 `%` 特征、`enter_long` / `enter_short`（推荐 `trend` 列：`up` / `down` / `flat`）。
   - 高周期（4h / 1d / 1M）聚合必须严格按 UTC 对齐，决策时点只使用已收盘或截至当前时刻的临时数据；CZSC 特征按时间顺序增量更新，不得回填分型或笔；先裁剪数据范围再计算指标与特征。
   - 改写决策点之后的行情时，决策点特征与信号必须逐值不变（应编写点时因果测试）。
   - 插件以当前用户权限执行，只导入可信代码；Agent 研究接口不得绕过权限边界或直接写入任意 Python。
3. **训练、验证与评估约束**
   - 拟合、校准、滚动验证与封存集合严格分离，按标签最终结算时间 purge 跨界样本；特征顺序、缺失处理、预处理与校准器随模型版本保存，确保推理与训练一致。
   - 纯研究路径不得读取封存区间数据或生成可直接启用的验收结论；模型登记、方向通过和手动启用是独立状态，**不得自动启用模型**。
   - 离线策略评估需同时计入双边手续费与模拟滑点（并注明是否含资金费），分别报告 B/S 方向、样本量、零提醒季度、回撤/尾部风险与匹配随机基准超额；已多次查看的历史区间只能标注为探索性筛选，冻结后须以新行情做前瞻观察。
   - 修改模型包格式、特征预处理或原生 XGBoost 推理路径时，必须保证 [model_packages.py](engine/btc_select/model_packages.py) / [portable_model.py](engine/btc_select/portable_model.py) 与对应测试（`test_portable_model.py`）通过，不破坏已有 v2 模型包兼容。
