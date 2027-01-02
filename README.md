# BTC Select

面向 OKX USDT 本位永续合约的桌面盯盘与离线模型研究工具。主窗口管理自选、行情、模型与信号记录，悬浮条显示已星标自选合约的报价、可配置行情状态与已启用模型的 B/S 提醒。**仅接入公共行情，无密钥管理、实盘或模拟盘下单功能。**

[训练方式](docs/model-training.md) · [Agent 研究](docs/agent-training.md) · [模型包](docs/model-packages.md) · [主图指标文件](docs/chart-indicator-files.md) · [架构与规范](AGENTS.md) · [验证记录](VERIFICATION.md) · [实施规格](IMPLEMENTATION_SPEC.md)

趋势研究当前没有证明可用的连续状态预测模型。桌面行情状态可沿用策略当前状态、改为自定义均线状态或隐藏。它只描述已收盘行情，不代表预测能力。研究结论与边界见 [TrendState 4H](docs/trend-state-4h.md)。

当前源码为 `0.1.3-rc.4`，`release/` 内已有安装包可能早于源码，新功能请重新构建。

## 安装与运行

**Ubuntu 24.04 x86_64**（内置 Python、Freqtrade、CZSC 与 CPU 版 XGBoost；系统需 GTK 3、WebKitGTK 4.1、libgomp、Ayatana AppIndicator）：

~~~sh
(cd release && sha256sum -c btc-select_0.1.3-rc.4_amd64.deb.sha256)
sudo apt install ./release/btc-select_0.1.3-rc.4_amd64.deb
btc-select
~~~

**Windows x64**：发布产物包含未签名的当前用户 NSIS 安装包（需 WebView2，缺少时自动下载）与便携版 `btc-select_<版本>_x64-portable.zip`。便携版完整解压后直接运行同目录的 `btc-select.exe`（需系统已安装 WebView2，Windows 10/11 通常自带），命令行工具为 `btc-select-ctl.exe`。Windows 实装尚未在本机验证。

**源码运行**（可直连 OKX 时省略代理）：

~~~sh
BTC_SELECT_PROXY=http://127.0.0.1:7890 ./src-tauri/target/debug/btc-select
~~~

基本流程：添加自选（默认 BTC、ETH；每行的星标按钮单独控制是否显示于悬浮条，取消星标仍保留自选与盯盘）→「设置 → 数据管理」手动下载 15m 历史（仅完成初始化的合约自动追赶收盘）→ 离线使用 `btc-select-ctl model ...`（或配套 Agent Skills）完成快照隔离、策略因果校验、两阶段训练与 `.btcmodel.zip` 打包 → 在桌面「模型管理」导入 `.btcmodel.zip`、核对参考指标/回放后**手动启用**（下一根 15m 收盘生效）。

## 架构与数据

`Vue 3 前端 (src/)` ⇄ `Rust / Tauri 2 壳 (src-tauri/)` ⇄ `Python 3.12 引擎 (engine/btc_select/)`。完整模块划分、IPC 与并发约定见 [AGENTS.md](AGENTS.md)。

- Linux 默认数据目录：`$XDG_DATA_HOME/io.btcselect.desktop`（未设 XDG 时为 `~/.local/share/io.btcselect.desktop`）；Windows 使用对应本地应用数据目录。可用 `BTC_SELECT_DATA` 隔离。
- `data/futures/` 存 15m Feather，`models/<版本>/` 存模型、报告与策略副本，SQLite 存自选、信号与版本时间线。

## 策略与训练

- 离线模型研究与训练统一经本地 `btc-select-ctl model ...`（直连内置 Python `btc_select.cli`，无需授权或运行桌面）完成，支持快照隔离（`snapshot`）、策略校验（`strategies` / `check-causality`）、配置校验（`validate`）、单变量研究与冻结训练（`train`）、导出打包（`export`）与验包回放（`verify`）。详细口径见 [docs/model-training.md](docs/model-training.md)、[docs/agent-training.md](docs/agent-training.md) 和 [docs/model-packages.md](docs/model-packages.md)。
- 桌面盯盘仅调用已启用模型内嵌策略的 `advise_indicators` / `advise_entry`（不执行策略内出场方法），支持单文件 Freqtrade v3 策略（示例：[ExampleStrategy.py](examples/ExampleStrategy.py)）。插件以当前用户权限执行，请只导入可信模型包。
- 强化学习、实盘交易与 CUDA 不在范围内；导入模型包后不会自动启用，须在桌面「模型管理」手动点击启用。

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
