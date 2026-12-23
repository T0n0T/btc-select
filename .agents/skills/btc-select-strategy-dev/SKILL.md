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
training inside this repository.

## Non-Negotiable Guardrails

1. **Read core docs first**: review [docs/model-training.md](../../../docs/model-training.md) and
   [docs/model-packages.md](../../../docs/model-packages.md) before changing labels, training, or
   portable inference.
2. **Never read or write the user's real desktop data directory** (`~/.local/share/io.btcselect.desktop`).
   Put offline outputs, scratch scripts, and isolated runs under an isolated path outside the repo
   or an ignored directory (e.g. `BTC_SELECT_DATA` or `/tmp`).
3. **No lookahead / future leakage**:
   - Aggregate HTF candles (1h / 4h / 1d) strictly aligned to UTC closes; only use closed bars or
     causal in-progress bar state up to the decision timestamp.
   - Clip history to the requested range *before* computing indicators/features.
   - CZSC and swing/wave states must update incrementally in chronological order; never backfill.
4. **Sealed holdout discipline**:
   - Never inspect or tune on the final 365-day sealed holdout during exploration.
   - All strategy/feature/window selection must happen strictly in `research_only=True` mode on
     data physically sliced `< sealed_start`.
   - Evaluate the 365-day sealed set **once** with `frozen_selection=...`.
5. **Never auto-enable models** and never commit/push/tag unless the user explicitly asks.

## Step-by-Step Procedure

### 1. Hypothesis & Matched Random Baseline Check

Before writing production strategy code:
- Quantify the proposed entry pattern on historical 15m/4h data using the exact target label
  (`six-4h-from-signal-v1` or `atr-tp25-sl20-72h-v1` / custom `label_config` via `with_labels`).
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
- Remember: desktop classification training invokes `advise_indicators` and `advise_entry` only;
  it does **not** execute `populate_exit_trend` or `custom_exit`.
- If registering as a built-in strategy, update:
  - `engine/btc_select/__init__.py` (`BUILTIN_STRATEGIES`)
  - `engine/btc_select/strategies/loader.py` (`BUILTIN_STRATEGY_CLASSES`)
  - `engine/btc_select/research/snapshots.py` (`engine_hash()` file tuple)

### 3. Mandatory Point-in-Time Causality & Integrity Tests

Create unit tests under `engine/tests/test_<strategy>.py` covering:
1. Registration, metadata (`strategy_meta`), empty/short frame safety, and finite `%` features.
2. Exact HTF close alignment (e.g. 4h strategies fire only on UTC 4h-closing 15m bars).
3. **Truncation & future perturbation causality test**:
   - Run `analyze()` on full history and on a prefix truncated at decision bar `t`.
   - Perturb OHLCV strictly after `t` (e.g. multiply prices by `1.85x`) and re-run `analyze()`.
   - Assert every `%` feature, `trend`, `enter_long`, and `enter_short` at bar `t` is bitwise
     identical across full, truncated, and future-perturbed runs.
4. Missing-candle gap isolation (no silent cross-gap rolling corruption).

Verify with:
```sh
cd engine && .venv/bin/ruff check btc_select tests && .venv/bin/python -m pytest -q
```

### 4. Two-Stage Offline Probability Training

Use `btc_select.ml.training.train()` in an isolated output directory:
- **Stage 1 (`research_only=True`)**:
  - Physically slice input data `< sealed_start` before calling `train()`.
  - **Window set & common-fold alignment**: with ~4 years of pre-sealed data, leaving
    `windows=["1y","2y","3y","full"]` shrinks `common_fold_indices` to only the last 3 folds
    (because `3y` requires 3 years of prior history), making ablation/window scores cover far
    fewer folds than final `rolling_metrics`. Explicitly constrain `windows` (e.g.
    `["1y","full"]` or `["2y","full"]`) for low-frequency strategies and always report the
    number of common folds evaluated.
  - Compare disciplined single-variable configs: custom `label` (TP/SL/horizon/fee/slippage),
    `features` (`ablation: "auto"` or explicit `include` whitelist), and fitting `windows`.
  - For low-frequency wave strategies, prefer conservative shallow trees (`WAVE_DEFAULT_XGB_PARAMS`)
    and avoid aggressive Optuna search on `< 120` samples.
- **Stage 2 (`frozen_selection=...`)**:
  - Reuse the **exact same `config` dict** from Stage 1 (including `label` — note that
    `frozen_selection` only freezes the `selection` fields, while `label` still comes from
    `config`) and pass `frozen_selection=stage1_report["selection"]`.
  - Explicitly assert after Stage 2 completes that `label_config`, `feature_columns`,
    `chosen_window`, `best_params`, and `sealed_start` match Stage 1.
  - Verify the exported portable bundle loads via `PortableClassifier(out_dir / "side_B")`
    (or `side_S`) and matches `predict(...)` probabilities.
  - **Expected conventions / harmless notes**:
    - Long-only (`enter_short=0`) or short-only strategies naturally report `status="insufficient"`,
      0 candidates, and no `side_S` / `side_B` directory for the inactive side.
    - In `inference.json`, XGBoost `iteration_range=[0, 0]` means "use all boosted trees" (not zero trees).
    - Per-fold FreqAI log lines such as `Could not find step di in pipeline, returning None` are
      harmless noise and can be ignored.

### 5. Honest Reporting Checklist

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
    baseline are not in top-level `report.json` and should be computed via a small evaluation script
    from `predict(...)` + `with_labels(..., label_config=...)`.
- Excess performance vs the matched-timeframe random baseline under the identical barrier and cost.
- Clearly distinguish exploratory historical screening from untouched forward/sealed evidence.
