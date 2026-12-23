# BTC Select

面向 OKX USDT 本位永续合约的桌面盯盘与离线模型研究工具。主窗口管理自选、行情、策略、训练与信号记录，悬浮条显示报价、可配置行情状态与已验收 B/S。**仅接入公共行情，无密钥管理、实盘或模拟盘下单功能。**

[训练方式](docs/model-training.md) · [Agent 研究](docs/agent-training.md) · [模型包](docs/model-packages.md) · [主图指标文件](docs/chart-indicator-files.md) · [架构与规范](AGENTS.md) · [验证记录](VERIFICATION.md) · [实施规格](IMPLEMENTATION_SPEC.md)

趋势研究当前没有证明可用的连续状态预测模型。桌面行情状态可沿用策略当前状态、改为自定义均线状态或隐藏。它只描述已收盘行情，不代表预测能力。研究结论与边界见 [TrendState 4H](docs/trend-state-4h.md)。

当前源码为 `0.1.1-rc.1`，`release/` 内已有安装包可能早于源码，新功能请重新构建。

## 安装与运行

**Ubuntu 24.04 x86_64**（内置 Python、Freqtrade、CZSC 与 CPU 版 XGBoost；系统需 GTK 3、WebKitGTK 4.1、libgomp、Ayatana AppIndicator）：

~~~sh
(cd release && sha256sum -c btc-select_0.1.1_amd64.deb.sha256)
sudo apt install ./release/btc-select_0.1.1_amd64.deb
btc-select
~~~

**Windows x64**：发布产物为未签名的当前用户 NSIS 安装包（需 WebView2，缺少时自动下载）。Windows 实装尚未在本机验证。

**源码运行**（可直连 OKX 时省略代理）：

~~~sh
BTC_SELECT_PROXY=http://127.0.0.1:7890 ./src-tauri/target/debug/btc-select
~~~

基本流程：添加自选（默认 BTC、ETH）→「设置 → 数据管理」手动下载 15m 历史（仅完成初始化的合约自动追赶收盘）→「训练验证」选择合约、策略与历史范围（默认近 1095 天，含 365 天封存；滚动验证至少需 820 天，最多 2 个并发任务）→ 审核滚动与封存报告后**手动启用**（下一根 15m 收盘生效）。

## 架构与数据

`Vue 3 前端 (src/)` ⇄ `Rust / Tauri 2 壳 (src-tauri/)` ⇄ `Python 3.12 引擎 (engine/btc_select/)`。完整模块划分、IPC 与并发约定见 [AGENTS.md](AGENTS.md)。

- Linux 默认数据目录：`$XDG_DATA_HOME/io.btcselect.desktop`（未设 XDG 时为 `~/.local/share/io.btcselect.desktop`）；Windows 使用对应本地应用数据目录。可用 `BTC_SELECT_DATA` 隔离。
- `data/futures/` 存 15m Feather，`models/<版本>/` 存模型、报告与策略副本，SQLite 存自选、信号与版本时间线。

## 策略与训练

- 桌面使用 Freqtrade `IStrategy`、FreqAI `XGBoostClassifier`、Optuna 与 sigmoid 校准，仅调用 `advise_indicators` / `advise_entry`（不执行策略内的出场方法）。详细标签、时间切分、验收分支与授权研究流程见 [docs/model-training.md](docs/model-training.md) 和 [docs/agent-training.md](docs/agent-training.md)。
- 可导入单文件 Freqtrade v3 策略（示例：[ExampleStrategy.py](examples/ExampleStrategy.py)）。插件以当前用户权限执行，请只导入可信代码。
- 强化学习、实盘交易与 CUDA 不在范围内；离线研究产物不自动登记或启用模型。

## 开发、校验与打包

依赖：Node.js 24、pnpm、Rust stable、uv 与 Tauri 2 系统库（Ubuntu：`build-essential pkg-config libwebkit2gtk-4.1-dev librsvg2-dev libssl-dev libgomp1 ca-certificates`）。

~~~sh
# 初始化与开发
uv python install 3.12.9
uv sync --directory engine --frozen --python 3.12.9
pnpm install --frozen-lockfile
pnpm tauri dev

# 校验与打包（Linux）
pnpm test && pnpm build
cargo fmt --manifest-path src-tauri/Cargo.toml --check
cargo clippy --locked --manifest-path src-tauri/Cargo.toml --all-targets --features custom-protocol -- -D warnings
cargo test --locked --manifest-path src-tauri/Cargo.toml --features custom-protocol
(cd engine && .venv/bin/ruff check btc_select tests && .venv/bin/python -m pytest -q)
bash scripts/build-deb.sh
~~~

Windows x64 本地构建（PowerShell，需 VS C++ Build Tools 与 WebView2 开发环境）：

~~~powershell
uv python install 3.12.9
pnpm install --frozen-lockfile
$python = (uv python find --managed-python 3.12.9).Trim()
& $python scripts/prepare-windows-runtime.py
pnpm exec tauri build --ci --bundles nsis --config src-tauri/tauri.windows-release.conf.json -- --locked
~~~

**标签发布**：推送 `v0.1.1` 或 `v1.2.3-rc.1`（Python 对应 PEP 440 如 `1.2.3rc1`）前须同步版本文件，由 [release.yml](.github/workflows/release.yml) 并行构建双平台包、校验并发布 Release。

~~~sh
git tag v0.1.1 && git push origin v0.1.1
~~~
