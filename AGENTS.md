# AGENTS.md

BTC Select is an OKX USDT-M perpetual monitor and offline model research tool. **Public market data only — no exchange API keys, live trading, or paper trading.**

Read [model-training.md](docs/model-training.md), [agent-training.md](docs/agent-training.md), [model-packages.md](docs/model-packages.md), and `.agents/skills/` before changing labels, training, strategies, or packaging.

## Guardrails

- **Data isolation**: never read or modify the user's real desktop data dir (`$XDG_DATA_HOME/io.btcselect.desktop`, `~/.local/share/io.btcselect.desktop`, or Windows `%LOCALAPPDATA%\io.btcselect.desktop`). Isolate runs with `BTC_SELECT_DATA`. Put temporary scripts, raw data, models, and artifacts outside the repo or in ignored paths.
- **Git**: preserve unrelated working-tree changes. Do not commit, push, or tag unless explicitly asked.
- **Network & portability**: keep Linux/Windows compatibility. Read OKX proxy settings from `BTC_SELECT_PROXY`; never hardcode proxies or credentials.
- **Runtime**: keep the engine IPC loop non-blocking (offload slow file I/O and strategy checks to threads); preserve incremental merge and independent revisions. Offline `model` commands write progress to stderr and a single JSON envelope to stdout.
- **Verification quirks**: run Rust checks with `--features custom-protocol`; run `pytest` from `engine/` (so `btc_select` resolves in subprocesses).
- **Security**: strategy plugins run with user privileges — only import trusted code. Desktop model import does not execute strategy snapshots, but replay and live monitoring do. Never bypass `btc-select-ctl` / `indicator-agent/grant.json` boundaries.

## Strategy & Model Rules

- Keep entry strategy, features, windows, B/S hyperparameters, resources, and exit/risk simulation configured separately. Desktop only invokes `advise_indicators` and `advise_entry`; it never runs `populate_exit_trend` or `custom_exit`.
- **Causality**: align HTF aggregation (4h / 1d / 1M) strictly to UTC closes using closed or causal in-progress bars only; update CZSC incrementally without backfilling; clip history before computing indicators/features. Run `btc-select-ctl model check-causality` after strategy or feature edits.
- **Holdout & activation**: keep fit, calibration, rolling validation, and sealed sets strictly separated and purge cross-boundary labels by final settlement time. Stage 1 (`--research-only`) uses only physically sliced `< sealed_start` data and emits no importable model; Stage 2 (`--frozen-from`) freezes selection with no re-search. **Never auto-enable models** (including after desktop import).
- **Evaluation**: report fees, slippage (and whether funding is included), B/S separately, sample counts, zero-alert quarters, drawdown/tail risk, and excess over a matched-timeframe random baseline. Label repeatedly viewed historical ranges exploratory; only untouched post-freeze data is forward evidence.
