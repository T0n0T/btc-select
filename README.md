# BTC Select · 0.1.1-rc.1

在桌面上盯 OKX USDT 本位永续合约。主窗口管理自选、数据、策略、训练与历史记录，独立悬浮条显示报价、趋势和经过验收的 B/S。只接入公共行情，无需交易所密钥，没有实盘或模拟盘交易功能。

[训练方式](docs/model-training.md) · [研究索引](docs/research/README.md) · [实施规格](IMPLEMENTATION_SPEC.md) · [T01–T16 任务拆分](IMPLEMENTATION_PLAN.md) · [交互原型](btc-select-prototype.html) · [验证记录](VERIFICATION.md)

当前源码版本为 `0.1.1-rc.1`。`release/` 中已有的本地安装包可能早于当前源码，新增功能请重新构建后使用。下面 `0.1.1` 的命令保留为已有稳定包示例。

外部 Agent 研究支持独立资源、特征、窗口、策略参数及 B/S 超参配置，提供发布版本机 CLI、预算授权、研究比较和人工验收。使用方法见[Agent 使用说明](docs/agent-training.md)，阶段范围见[实施计划](docs/agent-training-implementation-plan.md)，已验证环境见[验证记录](VERIFICATION.md)。

## 运行

Ubuntu 24.04 x86_64 可直接安装 release 下的包。Python、Freqtrade、CZSC 和 CPU 版 XGBoost 已经随包提供。系统需要 GTK 3、WebKitGTK 4.1、libgomp 和 Ayatana AppIndicator，apt 会按需安装。离线安装需要提前准备好系统库。

~~~sh
(cd release && sha256sum -c btc-select_0.1.1_amd64.deb.sha256)
sudo apt install ./release/btc-select_0.1.1_amd64.deb
btc-select
~~~

Windows x64 的发布流水线生成当前用户安装的 NSIS 安装程序，内含 Python、Freqtrade、CZSC 和 CPU 版 XGBoost。Windows 10 及以上系统需要 WebView2 运行时，缺少时安装程序会联网下载。安装包当前未签名，系统可能显示安全提示。Windows 安装和桌面运行尚未在本机验证。

当前开发机使用 Arch Linux，可直接从项目根目录运行已构建的桌面程序。需要走本机代理时用下面的例子，能直连 OKX 时可省略环境变量。

~~~sh
BTC_SELECT_PROXY=http://127.0.0.1:7890 ./src-tauri/target/debug/btc-select
~~~

1. 默认关注 BTC、ETH。添加自选只订阅报价。行情条左侧可拖动，点合约回到主窗口。关闭主窗口会停止所有任务，最小化可继续盯盘。
2. 在「设置 → 数据管理」勾选合约，手动下载历史。初次按 15 分钟向前分页，后续可暂停、继续、重试和清理。移除自选保留本地行情。只有完成初始化的合约才在盯盘时自动追赶最新收盘。
3. 在「训练验证」选择合约、策略和历史范围。默认近 3 年（1095 天），也可选近 4 年、近 5 年、自定天数或全部历史。首次建议先运行 1 次试验检查数据和依赖。滚动验证至少需要 820 天连续数据，窗口不足时不开放对应比较。最多同时运行两个合约任务。训练中可暂停和继续，关闭应用会终止未完成的训练，已写入的行情保留。
4. 先看滚动结果、封存年各档命中率和样本数，再手动启用。新版本从下一次 15 分钟收盘生效。默认 70% 档，方向独立验收，至少 30 次、命中率达到所选档位、95% Wilson 下限至少 50%。未通过时不会发出该方向提醒。模型训练超过 90 天会显示提示。
5. 同一趋势每方向只提醒一次，下一次收盘从行情条清除。历史保留原信号、离线补算标记和结果。24 小时标签从信号收盘开始每隔 4 小时观察一次，六次中至少四次在有利方向，最后一次至少移动信号时 4 小时 ATR 的一半。

## 项目结构

~~~text
btc-select/
├── .github/workflows/release.yml  标签触发的双平台构建和发布
├── README.md                 安装、开发与项目结构
├── IMPLEMENTATION_SPEC.md    需求、标签和验收标准
├── IMPLEMENTATION_PLAN.md    分阶段任务
├── VERIFICATION.md           实测范围与已知限制
├── btc-select-prototype.html 交互原型
├── docs/
│   ├── model-training.md      当前训练入口、标签、验证与配置职责
│   ├── agent-training.md      授权、CLI、预算与候选验收
│   └── research/              离线研究索引、报告与复现结果
├── package.json              前端和 Tauri 命令
├── pnpm-lock.yaml            前端依赖锁
├── src/                      Vue 3、TypeScript、Pinia、Naive UI
│   ├── api/ipc.ts            命令及窗口事件
│   ├── types/ipc.ts          请求与响应类型
│   ├── stores/app.ts         两窗口状态订阅和操作
│   ├── stores/frames.ts      状态版本、增量合并与断线恢复
│   ├── pages/                自选、训练、信号、设置
│   ├── components/           主窗口、悬浮条、Lightweight Charts、滚动报告
│   ├── styles/               主题和窗口布局
│   └── utils/                格式化与信号可见性
├── src-tauri/
│   ├── src/main.rs           窗口、屏幕容量、IPC 和退出处理
│   ├── src/engine.rs         Tokio 子进程、并发请求、超时与重连
│   ├── src/control.rs        本机授权控制通道
│   ├── src/bin/btc-select-ctl.rs  安装版独立 CLI
│   ├── src/state.rs          共享缓存、窗口投影和事件版本
│   ├── tauri.conf.json       主窗口与悬浮窗口
│   ├── capabilities/         Tauri 窗口权限
│   └── Cargo.lock            Rust 依赖锁
├── engine/
│   ├── pyproject.toml        Python 3.12 与 CPU 依赖
│   ├── uv.lock               量化与行情库版本锁
│   ├── btc_select/
│   │   ├── app.py            命令、同步队列与收盘调度
│   │   ├── ipc.py            并发 JSON Lines 命令和增量推送
│   │   ├── jobs.py           训练子进程、CPU 与资源控制
│   │   ├── market.py         CCXT REST、CCXT Pro WebSocket、重连
│   │   ├── history.py        OKX 分页、缺口修复、Feather 缓存
│   │   ├── candles.py        UTC 聚合和图表数据
│   │   ├── features.py       TA-Lib 与逐根 CZSC 多周期特征
│   │   ├── strategy.py       Freqtrade 基线、插件加载及验证
│   │   ├── signals.py        标签、去重、Wilson 区间和档位验收
│   │   ├── training.py       Optuna、FreqAI、XGBoost、概率校准
│   │   ├── validation.py     时间切分、窗口比较与排序
│   │   ├── experiment_config.py  特征、窗口、超参与资源配置
│   │   ├── research.py       授权研究、实验比较与冻结验收
│   │   ├── research_jobs.py  研究子进程、预算与恢复
│   │   ├── snapshots.py      固定数据快照与内容校验
│   │   ├── replay.py         在线评估、离线补算、到期结算
│   │   └── store.py          SQLite 状态、信号与版本时间线
│   └── tests/                行情、特征、训练与桌面集成测试
├── examples/ExampleStrategy.py  可导入的策略示例
├── scripts/                  独立 Python 环境、安装包、版本和运行检查
└── release/                  生成的安装包和 SHA-256 校验文件
~~~

## 进程和数据

~~~mermaid
flowchart LR
  UI[Vue 主窗口] --> T[Tauri / Tokio]
  Bar[悬浮行情条] --> T
  T <-->|JSON Lines| E[Python 行情与调度]
  E <-->|CCXT 和 CCXT Pro| OKX[OKX 公共行情]
  E <--> DB[(SQLite)]
  E --> F[(Feather 15m)]
  F --> C[UTC 聚合 4h / 1d]
  C --> S[IStrategy + TA-Lib + CZSC]
  S --> R[在线评分与离线补算]
  S --> P[训练子进程]
  P --> O[Optuna / FreqAI / 校准 / 验收]
  O --> M[(版本与报告)]
  M -->|手动启用| R
  R --> DB
~~~

Linux 默认数据目录为 `$XDG_DATA_HOME/io.btcselect.desktop`，未设置 XDG 时为 `~/.local/share/io.btcselect.desktop`。Windows 使用 Tauri 对应的本地应用数据目录。可用 `BTC_SELECT_DATA` 指定独立目录。SQLite 存自选、行情状态、信号、版本和生效时间，窗口位置与可见性存在 window.json。data/futures 存 Freqtrade 兼容的 Feather 文件。models/版本号 下有 report.json、manifest.json、训练日志和成功训练的分方向模型。用户导入的插件随版本复制。图表最多展示最近 1500 根完整 K 线，历史文件仍保留完整数据。

## 窗口与引擎通信

Rust 启动并管理单个 Python 引擎。请求携带编号，响应按编号匹配，行情与任务状态通过同一连接主动推送。两个窗口启动时从 Rust 内存读取一次状态，此后接收各自的增量事件。悬浮条只接收自选、报价、趋势、有效信号、门槛和连接状态。报价和任务、数据进度仅发送变化的合约。市场列表只在变化时发送。

主窗口在打开信号记录时按筛选条件从 SQLite 分页查询，统计使用全部筛选结果。训练页按所选合约读取验收指标，完整报告按选中版本读取。图表按合约和周期读取。K 线读取与报告查询在线程中执行，策略文件校验同样放在线程中。引擎启动后在后台检查本地历史覆盖，同一合约的同步、暂停、删除会协调，其他合约可以继续操作。

Python 每 150 毫秒合并一批状态变化，空闲 10 秒发送心跳。IPC 读写使用独立线程，避免共享线程池繁忙时影响控制命令。Rust 为窗口维护独立修订号，遇到事件缺失时从内存重新获取状态。引擎退出或心跳超时时会自动重启，保留界面上的最后报价并标记离线，重新接收行情后恢复。请求超时不会单独重启引擎，重启时不会自动重放未确认的写操作。每条消息的字节仍须顺序写入管道，队列和并发量有上限，繁忙时会返回错误。请求超时也不保证后台线程中的文件读取或策略代码立即停止。

## 策略和训练

「设置」和「训练验证」共用新任务的历史范围偏好。最近 365 天留作封存，默认近 3 年通常有 730 天用于研究、最多 4 个 90 天验证期。每折再从所选区间内比较符合长度条件的拟合窗口。所有历史文件继续保留，断点沿用原始区间。[Agent 研究](docs/agent-training.md#调整总区间)支持用 `history_days` 缩短已授权的快照。

内置 `SqueezeTrend4h` 新增 4 小时收缩突破、1 小时确认和日线环境特征。应用仍训练原有 24 小时方向概率。另见 [BTC 20 倍逐仓研究](docs/research/2026-12-20-isolated-trend-4h.md)，提供可复现的规则退出与收益回归实验，不会启用模型或下单。

内置 `MaCross4h` 支持 4 小时价格穿越 MA48、MA96、MA144、MA200 及六组均线交叉，`crossing_id` 默认 0，即价格穿越 MA48。入场插件、退出与逐仓风险在研究中分别配置。[2022 年起的均线穿越研究](docs/research/2026-12-20-ma-cross-4h.md)包含累积训练、近一年滚动对照与同阶段随机基准。当前桌面训练不会执行策略文件中的出场方法，退出净收益回归仍通过独立离线脚本验证。

内置 Baseline 是可替换的起点。15 分钟快慢 EMA 价差和收盘位置定义趋势，RSI 极值回转及当根涨跌产生候选。4 小时与日线只在收盘后加入概率特征。CZSC 逐根观察分型、笔和中枢，使用状态列区分结构尚未形成。相同历史前缀可复用计算结果。训练按 365 天和 90 天近似年和季度，比较 1、2、3 年及全量窗口。拟合、校准、滚动验证与封存集分别生成标签，剔除跨界结果。

采用 Freqtrade 的 IStrategy、IntParameter 和 FreqAI XGBoostClassifier。使用 Optuna 调参，直接回放去重提醒，按样本充足性和命中率排序。每个合约的 B/S 分开拟合并用独立时间段做 sigmoid 校准。同一份历史反复试验会削弱封存测试的独立性，报告只说明该次训练中保留的时间段。

完整流程见[模型训练方式](docs/model-training.md)。标准策略预测未来 24 小时方向，`Ma144MacdReversal` 保留已有 72 小时 ATR 波段标签，两者分别验收。普通训练与授权研究共用分类训练器，离线研究另行评估规则退出净收益和逐仓风险。通过命中率验收不能单独证明费后稳定超额。

导入单文件 Freqtrade v3 Python 策略时，提供 populate_indicators、populate_entry_trend、数值型 % 特征、enter_long 或 enter_short。推荐提供 trend 列，值为 up、down 或 flat，省略时使用 EMA 回退。支持整数参数和本地特征钩子。示例见 [ExampleStrategy.py](examples/ExampleStrategy.py)。插件会以当前用户权限执行，请仅导入可信代码。自行编写的插件仍需检查未来数据泄漏。

## 开发和打包

使用 Node.js 24、pnpm、Rust stable、uv 与 Tauri 2 所需的系统开发库。在 Ubuntu 24.04 上可安装 build-essential、pkg-config、libwebkit2gtk-4.1-dev、librsvg2-dev、libssl-dev、libgomp1 和 ca-certificates。Python 锁文件覆盖 Linux x86_64 和 Windows x64。以下 Linux 开发命令从仓库根目录执行。

~~~sh
uv python install 3.12.9
uv sync --directory engine --frozen --python 3.12.9
pnpm install --frozen-lockfile
pnpm tauri dev
~~~

~~~sh
pnpm test
pnpm build
cargo fmt --manifest-path src-tauri/Cargo.toml --check
cargo clippy --locked --manifest-path src-tauri/Cargo.toml --all-targets --features custom-protocol -- -D warnings
cargo test --locked --manifest-path src-tauri/Cargo.toml --features custom-protocol
(cd engine && .venv/bin/ruff check btc_select tests && .venv/bin/python -m pytest -q)
bash scripts/build-deb.sh
~~~

Linux 安装包脚本将独立 CPython 和锁定的生产依赖复制到 /opt/btc-select/engine/.venv，桌面入口为 /usr/bin/btc-select。

Windows x64 的本地构建从仓库根目录执行以下 PowerShell 命令。需要 Visual Studio C++ Build Tools、WebView2 开发环境和 Tauri 2 的 Windows 构建依赖。

~~~powershell
uv python install 3.12.9
pnpm install --frozen-lockfile
$python = (uv python find --managed-python 3.12.9).Trim()
& $python scripts/prepare-windows-runtime.py
pnpm exec tauri build --ci --bundles nsis --config src-tauri/tauri.windows-release.conf.json -- --locked
~~~

### 标签发布

推送形如 `v0.1.1` 的标签后，[发布工作流](.github/workflows/release.yml)先检查标签与前端、Tauri、Rust 和 Python 版本一致，再并行构建 Ubuntu 24.04 x86_64 的 `.deb` 与 Windows x64 的 NSIS `-setup.exe`。两端都会安装产物并检查包内引擎导入和 IPC，Windows 还会运行桌面引擎及训练任务测试。两端均成功后，工作流校验 SHA-256 并创建 GitHub Release，或向已有 Release 上传同名资产。重跑会覆盖同名资产。每个安装包均附带 `.sha256` 文件。

也支持 `v1.2.3-alpha.1`、`v1.2.3-beta.1` 和 `v1.2.3-rc.1`，新建时标记为预发布。Python 版本分别使用 PEP 440 格式，例如 `1.2.3rc1`。仓库需允许 GitHub Actions 写入 Release，标签发布前应同步各版本文件。

~~~sh
git tag v0.1.1
git push origin v0.1.1
~~~

仅使用本地包时仍需能访问 OKX 才能更新行情。交易、强化学习和 CUDA 不在本版范围内。
