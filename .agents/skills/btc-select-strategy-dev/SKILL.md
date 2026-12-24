---
name: btc-select-strategy-dev
description: >-
  End-to-end runbook for researching, implementing, causality-testing, and training
  new BTC Select Freqtrade IStrategy entry plugins and probability models in this
  repository. Use whenever the user asks to explore a chart pattern or trading idea,
  test whether a signal beats random, implement a new strategy plugin, or run
  two-stage offline classification training without leaking the 365-day sealed holdout.
---

# BTC Select Strategy Development & Model Training

Use this workflow when developing a new entry strategy, validating a trading hypothesis
on historical 15m/4h/1d BTC/OKX perpetual data, or running offline two-stage probability
training with the local `btc-select-ctl model ...` CLI.

## Non-Negotiable Guardrails

1. **Read core docs first**: review [docs/model-training.md](../../../docs/model-training.md),
   [docs/agent-training.md](../../../docs/agent-training.md), and
   [docs/model-packages.md](../../../docs/model-packages.md) before changing labels, training,
   or portable inference.
2. **Never modify the user's real desktop data directory**
   (`~/.local/share/io.btcselect.desktop` or the Windows equivalent). `model snapshot` is
   read-only, but research runs should use an isolated copy via `--data-dir <isolated_data>`
   and write snapshots, stage outputs, and packages under an isolated path outside the repo
   (e.g. `/tmp/btc-research-*`) or an ignored directory. Use `BTC_SELECT_DATA` for isolation
   when running any desktop/engine code.
3. **No lookahead / future leakage**:
   - Aggregate HTF candles (1h / 4h / 1d) strictly aligned to UTC closes; only use closed bars or
     causal in-progress bar state up to the decision timestamp.
   - Clip history to the requested range *before* computing indicators/features.
   - CZSC and swing/wave states must update incrementally in chronological order; never backfill.
4. **Sealed holdout discipline**:
   - Never inspect or tune on the final 365-day sealed holdout during exploration.
   - All strategy/feature/window selection must happen strictly with `model train --research-only`
     on the physically sliced `< sealed_start` snapshot (`research_only_before_sealed_start.feather`).
   - Evaluate the 365-day sealed set **once** with `model train --frozen-from <stage1_report.json>`
     on the full 15m history.
5. **Never auto-enable models**, never write directly into the desktop data directory, and never
   commit/push/tag unless the user explicitly asks.

## Step-by-Step Procedure

### 1. Hypothesis & Matched Random Baseline Check

Before writing production strategy code:
- Quantify the proposed entry pattern on historical 15m/4h data using the exact target label
  (`six-4h-from-signal-v1` or `atr-tp25-sl20-72h-v1` / custom `label_config`).
- Always compare against a **matched-timeframe random baseline** (e.g. all closed 4h bars in the
  same period under the identical barrier, fee, and slippage).
- Contrast historical **positive vs negative** examples to derive interpretable, causal domain
  filters and numerical `%` features rather than blind curve-fitting.

### 2. Implement the Freqtrade v3 `IStrategy`

Follow [examples/ExampleStrategy.py](../../../examples/ExampleStrategy.py) and existing built-ins
such as [engine/btc_select/strategies/macd_deep_reversal.py](../../../engine/btc_select/strategies/macd_deep_reversal.py):
- Provide `INTERFACE_VERSION = 3`, `timeframe = "15m"`, `populate_indicators`, and
  `populate_entry_trend`.
- Output numeric, finite `%`-prefixed features (e.g. `%-...`), binary `enter_long` / `enter_short`,
  and `trend` (`"up"` / `"down"` / `"flat"`).
- Declare `btc_select_label_mode` (e.g. `"atr-tp25-sl20-72h-v1"` for low-frequency 4h wave setups,
  or `"six-4h-from-signal-v1"` for standard 24h setups) and `btc_select_alert_trends`.
- Remember: offline classification training and desktop inference invoke `advise_indicators` and
  `advise_entry` only; they do **not** execute `populate_exit_trend` or `custom_exit`.
- If registering as a built-in strategy, update:
  - `engine/btc_select/__init__.py` (`BUILTIN_STRATEGIES`)
  - `engine/btc_select/strategies/loader.py` (`BUILTIN_STRATEGY_CLASSES`)
- Validate any built-in or custom single-file `.py` plugin with:
  ```sh
  btc-select-ctl model strategies --strategy /abs/path/MyStrategy.py --json
  ```
  The command checks the Freqtrade v3 interface and returns label metadata, integer parameters, and
  the `%` feature list. A custom plugin is snapshotted into the trained model directory and into
  the exported `.btcmodel.zip`; only import trusted code.

### 3. Mandatory Point-in-Time Causality & Integrity Tests

Run the built-in point-in-time causality check against synthetic data or an isolated 15m snapshot:
```sh
btc-select-ctl model check-causality --strategy Baseline --input /tmp/btc-research/snapshot --symbol BTC --no-czsc --checks 3 --json
btc-select-ctl model check-causality --strategy /abs/path/MyStrategy.py --input /tmp/btc-research/snapshot --symbol BTC --czsc --json
```
It checks 4h decision bars with prefix truncation and a `1.85x` future OHLCV perturbation, comparing
every `%` feature, `trend`, `enter_long`, and `enter_short` bitwise.

Also create unit tests under `engine/tests/test_<strategy>.py` covering:
1. Registration, metadata (`strategy_meta`), empty/short frame safety, and finite `%` features.
2. Exact HTF close alignment (e.g. 4h strategies fire only on UTC 4h-closing 15m bars).
3. Truncation & future perturbation causality at decision bar `t`.
4. Missing-candle gap isolation (no silent cross-gap rolling corruption).

Verify with:
```sh
cd engine && .venv/bin/ruff check btc_select tests && .venv/bin/python -m pytest -q
```

### 4. Two-Stage Offline Probability Training

All model commands run locally via the bundled Python (`python -m btc_select.cli ...`); no desktop
instance or grant file is required. Set `BTC_SELECT_ENGINE=<engine_dir>` only when you need to
point the CLI at an explicit engine directory.

#### Prepare an isolated research snapshot and config

```sh
btc-select-ctl model snapshot --symbol BTC --data-dir /path/to/isolated_data \
  --out /tmp/btc-research/snapshot --sealed-days 365 --json
btc-select-ctl model validate --config examples/agent-experiment.json --json
```
- `snapshot` writes `research_only_before_sealed_start.feather` + `snapshot.json` (rows, UTC range,
  `sealed_start_utc`, SHA-256) and physically slices `< sealed_start` (default 365 days). It is
  read-only for the data directory and never modifies `~/.local/share/io.btcselect.desktop`.
- Keep the full 15m history (including the sealed year) separate for Stage 2.
- `validate` expands the JSON config and rejects unknown fields, invalid ranges, or unsupported
  strategy/label combinations. Start from [examples/agent-experiment.json](../../../examples/agent-experiment.json)
  (no `hypothesis` field inside the config).

#### Stage 1 (`--research-only`)

```sh
btc-select-ctl model train --symbol BTC --input /tmp/btc-research/snapshot \
  --output /tmp/btc-research/stage1 --config /path/to/config.json \
  --version research-v1 --research-only --threads 2 --json
```
- **Window set & common-fold alignment**: with ~4 years of pre-sealed data, leaving
  `windows=["1y","2y","3y","full"]` shrinks `common_fold_indices` to only the last 3 folds
  (because `3y` requires 3 years of prior history), making ablation/window scores cover far
  fewer folds than final `rolling_metrics`. Explicitly constrain `windows` (e.g.
  `["1y","full"]` or `["2y","full"]`) for low-frequency strategies and always report the
  number of common folds evaluated.
- Compare disciplined single-variable configs: custom `label` (TP/SL/horizon/fee/slippage),
  `features` (`ablation: "auto"` or explicit `include` whitelist), and fitting `windows`.
- For low-frequency wave strategies, prefer conservative shallow trees (shallow `xgb` params)
  and avoid aggressive Optuna search on `< 120` samples.
- Research reports have `mode: "research"`, `research_only: true`, and
  `sealed_test.status: "not_evaluated"`; no model manifest is exported.

#### Stage 2 (`--frozen-from` + `--package`)

```sh
btc-select-ctl model train --symbol BTC --input /path/to/isolated_data \
  --output /tmp/btc-research/stage2 --config /path/to/config.json \
  --version frozen-v1 --frozen-from /tmp/btc-research/stage1/report.json \
  --package /tmp/btc-research/frozen-v1.btcmodel.zip --threads 2 --json
```
- Reuse the **exact same `config` dict** from Stage 1 (including `label` — `frozen_selection`
  freezes the `selection` fields, while `label` still comes from `--config`). Stage 2 fits the
  frozen selection on pre-sealed data, records the model digest, and evaluates the sealed year once
  with no search or comparison.
- After Stage 2, assert that `label_config`, `feature_columns`, `chosen_window`, `best_params`, and
  `sealed_start` match Stage 1 (`manifest.json` / `report.json` in the Stage 2 output directory).
- `--package` immediately exports and verifies a desktop-importable `.btcmodel.zip`. For an existing
  model directory use `model export --model-dir <dir> --out <file.btcmodel.zip> --json`.
- Verify the package independently (ZIP checksums, native CPU XGBoost boosters, `atol=1e-6`
  verification probes, and optional replay on 15m data):
  ```sh
  btc-select-ctl model verify --package /tmp/btc-research/frozen-v1.btcmodel.zip \
    --input /path/to/isolated_data --replay-out /tmp/btc-research/replay.csv --tier 55 --json
  ```
- **Expected conventions / harmless notes**:
  - Long-only (`enter_short=0`) or short-only strategies naturally report `status="insufficient"`,
    0 candidates, and no `side_S` / `side_B` directory for the inactive side.
  - In `inference.json`, XGBoost `iteration_range=[0, 0]` means "use all boosted trees" (not zero trees).
  - Per-fold FreqAI log lines such as `Could not find step di in pipeline, returning None` are
    harmless noise and can be ignored.
  - Training progress prints to stderr; stdout is a single JSON envelope.

### 5. Handoff to Desktop Model Management

Never write into the user's desktop data directory or auto-enable a model. Give the user the
verified `.btcmodel.zip` path and a summary; the user manually uses **模型管理 → 导入模型包**,
inspects the reference metrics/replay, and explicitly clicks **启用版本** (or **停用盯盘** /
**导出模型** / **删除版本**). Importing never activates a model.

### 6. Honest Reporting Checklist

In every experiment summary, explicitly report:
- B and S directions separately (candidate count, alerted count, hit rate, net expectancy, PF, max DD;
  note inactive side explicitly for single-direction strategies).
- Empty quarters (zero-alert quarters) and sample-size caveats.
- Exact cost assumptions (round-trip fee + slippage; note explicitly whether funding rate is included).
- Probability quality:
  - Rolling calibration Brier is stored per candidate inside
    `rolling_validation.feature_ablation[*].calibration_brier` or
    `rolling_validation.window_comparison[*].calibration_brier` (common-fold scope).
  - Sealed ROC-AUC, sealed Brier vs climatology, empty quarters, and the matched-timeframe random
    baseline are not all in top-level `report.json` and should be computed from `predict(...)` +
    `with_labels(..., label_config=...)` or reported directly from Stage 2 `report.json`.
- Excess performance vs the matched-timeframe random baseline under the identical barrier and cost.
- Clearly distinguish exploratory historical screening from untouched forward/sealed evidence.
