---
name: btc-select-research
description: >-
  Grant-free offline model research runbook using btc-select-ctl model commands.
  Use whenever the user asks an agent to snapshot local 15m history, validate or
  check strategy causality, iterate single-variable training configs/feature
  ablations/exit-label variants in Stage 1 research-only mode, run a frozen
  Stage 2 sealed evaluation, package and verify a .btcmodel.zip, or hand a model
  package to the user for manual desktop import and activation.
---

# BTC Select Offline Model Research (`btc-select-ctl model`)

Use this workflow for iterative offline model research and packaging. The `model`
commands run locally through the bundled Python engine and do **not** need a running
desktop or a grant file. Only chart indicator commands (`btc-select-ctl indicator ...`)
talk to the desktop control channel.

## Security & Scope Rules

1. **Isolated data only**: never modify the user's real desktop data directory
   (`~/.local/share/io.btcselect.desktop` or the Windows equivalent). `model snapshot` is
   read-only, but pass `--data-dir <isolated_data>` (or an explicit copy) and keep snapshots,
   model outputs, logs, and `.btcmodel.zip` files under an isolated new directory outside the
   repo or under an ignored path.
2. **No grant or desktop required for `model`**: run `btc-select-ctl model ... --json`.
   Set `BTC_SELECT_ENGINE=<engine_dir>` only if the CLI must target an explicit engine
   directory. Do not touch grant files or the indicator grant for model research.
3. **Sealed holdout discipline**: all ideation, config iteration, feature ablation, and selection
   happen strictly in Stage 1 (`--research-only`) on the snapshot's physically sliced
   `< sealed_start` data. Evaluate the 365-day sealed year once in Stage 2 with
   `--frozen-from <stage1_report.json>` and the exact same `--config`.
4. **Never auto-enable models or bypass desktop import**: hand the verified `.btcmodel.zip` path
   to the user for **模型管理 → 导入模型包** and explicit manual **启用版本**. Never write into
   the desktop data directory, never commit/push/tag, and never claim historical results prove
   future performance.

## Standard Iteration Loop

### 1. Prepare an Isolated Snapshot and Full History

```sh
btc-select-ctl model snapshot --symbol BTC --data-dir /path/to/isolated_data \
  --out /tmp/btc-research/snapshot --sealed-days 365 --json
```
Outputs `research_only_before_sealed_start.feather` and `snapshot.json` (row counts, UTC range,
`sealed_start_utc`, SHA-256). The snapshot physically excludes the sealed year; keep the full
15m data directory untouched for Stage 2.

Record the snapshot metadata for the final report; do not attempt to reconstruct or inspect the
sealed slice through the snapshot.

### 2. Inspect Strategies, Check Causality, and Validate Config

```sh
btc-select-ctl model strategies --json
btc-select-ctl model strategies --strategy /abs/path/CustomStrategy.py --json
btc-select-ctl model check-causality --strategy Baseline --input /tmp/btc-research/snapshot \
  --symbol BTC --no-czsc --checks 3 --json
btc-select-ctl model validate --config /tmp/btc-research/config.json --strategy Baseline --json
```
- `check-causality` uses prefix truncation and a `1.85x` future OHLCV perturbation on 4h decision
  bars, comparing every `%` feature, `trend`, `enter_long`, and `enter_short` bitwise. Always run
  it after changing a strategy or feature computation.
- `validate` expands the config, rejects unknown fields/invalid ranges, and reports the resolved
  config. The `hypothesis` field is not part of the config; keep hypotheses in your notes or
  report.

### 3. Formulate a Single-Variable Hypothesis

Start from [examples/agent-experiment.json](../../../examples/agent-experiment.json) and copy the
full config for each variant so deltas are explicit. Change one dimension at a time:
- **Feature selection / auto ablation** (preferred over toggling CZSC alone):
  ```json
  {
    "features": { "czsc": "auto", "ablation": "auto" }
  }
  ```
  Or an explicit feature whitelist (`include` without CZSC columns automatically skips CZSC):
  ```json
  {
    "features": { "czsc": false, "include": ["%-macd_dea_pct_4h", "%-macd_dif_pct_4h"] }
  }
  ```
- **Label / exit barrier & cost sensitivity**:
  ```json
  {
    "label": {
      "kind": "atr_barrier",
      "tp_atr": 3.0,
      "sl_atr": 1.5,
      "horizon_hours": 96,
      "fee_bps": 10.0,
      "slippage_bps": 2.0
    }
  }
  ```
- **Window / history / strategy parameters / search**:
  ```json
  {
    "windows": ["2y", "full"],
    "strategy_params": { "rsi_period": 14 },
    "search": { "strategy_trials": 0, "xgb_trials": { "B": 0, "S": 0 }, "seed": 42 }
  }
  ```
For single-direction strategies the inactive side reporting 0 candidates / `insufficient` is
expected. On ~4 years of pre-sealed data, including `3y` in `windows` shrinks common folds; prefer
`["1y", "full"]` or `["2y", "full"]` for broader common-fold comparisons.

### 4. Stage 1 Iteration (`--research-only`)

```sh
btc-select-ctl model validate --config /tmp/btc-research/variant_01.json --json
btc-select-ctl model train --symbol BTC --input /tmp/btc-research/snapshot \
  --output /tmp/btc-research/stage1_variant_01 \
  --config /tmp/btc-research/variant_01.json --version research_v01 \
  --research-only --threads 2 --json
```
Always use a fresh `--output` directory per run (add `--force` only when intentionally replacing
an isolated output directory). Training progress goes to stderr; stdout is a single JSON envelope
with the report path.

Inspect each Stage 1 `report.json` critically:
- `mode: "research"`, `research_only: true`, `sealed_test.status: "not_evaluated"` — the sealed
  year was untouched and no importable model was produced.
- Compare B and S directions separately on date-aligned common folds
  (`rolling_validation.common_fold_indices`); report the common-fold count.
- Inspect alert count, hit rate, net expectancy, profit factor, Brier score (located under
  `rolling_validation.feature_ablation[*].calibration_brier` or
  `window_comparison[*].calibration_brier`), and empty folds.
- Stop iterating when improvements flatten out or when samples are too small; do not brute-force
  trials.

### 5. Stage 2 Frozen Evaluation and Packaging

Only after selecting a final Stage 1 configuration:
```sh
btc-select-ctl model train --symbol BTC --input /path/to/isolated_data \
  --output /tmp/btc-research/stage2 --config /tmp/btc-research/variant_final.json \
  --version frozen_v1 --frozen-from /tmp/btc-research/stage1_variant_01/report.json \
  --package /tmp/btc-research/frozen_v1.btcmodel.zip --threads 2 --json
```
- Reuse the exact same config as Stage 1 (including `label` and `features`); `frozen_selection`
  freezes `selection` fields and skips all search/comparison.
- Confirm `frozen_mode: true`, `report.json` has `mode: "frozen"`, `selection.frozen: true`, and
  `sealed_test.status: "evaluated"`; confirm `label_config`, `feature_columns`, `chosen_window`,
  `best_params`, and `sealed_start` match Stage 1.
- `--package` immediately writes and verifies the `.btcmodel.zip`. To repackage an existing model
  directory use:
  ```sh
  btc-select-ctl model export --model-dir /tmp/btc-research/stage2 \
    --out /tmp/btc-research/frozen_v1.btcmodel.zip --force --json
  ```

### 6. Independent Verification

```sh
btc-select-ctl model verify --package /tmp/btc-research/frozen_v1.btcmodel.zip \
  --input /path/to/isolated_data --replay-out /tmp/btc-research/replay.csv \
  --tier 55 --json
```
Verification checks ZIP checksums, native CPU XGBoost boosters, verification probes
(`atol=1e-6`), and optional historical replay. Historical replay includes training samples and is
for inference-consistency checking only, not forward evidence.

### 7. Handoff and Honest Reporting

Report explicitly:
- Snapshot SHA-256, row count, and sealed start; Stage 1 config and common-fold B/S evidence;
  Stage 2 frozen/sealed metrics (including sample counts, empty quarters, cost assumptions, and
  whether funding rate is included); matched-timeframe random baseline excess where available.
- Any overlap or repeated use of historical evaluation periods must be labeled exploratory; only
  untouched forward data after freezing is truly out-of-sample.
- Any degraded direction, insufficient sample size, or multiple-testing selection bias.

Give the user the verified `.btcmodel.zip` path and ask them to import it in the desktop
**模型管理 → 导入模型包**, review the reference metrics/replay, and manually choose **启用版本**
(or **停用盯盘** / **导出模型** / **删除版本**). Importing never auto-enables a model.
