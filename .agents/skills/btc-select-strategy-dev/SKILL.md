---
name: btc-select-strategy-dev
description: >-
  End-to-end runbook for researching, implementing, causality-testing, and training
  new BTC Select Freqtrade IStrategy entry plugins and probability models in this
  repository. Use whenever the user asks to explore a chart pattern or trading idea,
  test whether a signal beats random, implement a new strategy plugin, or run
  two-stage offline classification training without leaking the 365-day sealed holdout.
---

# BTC Select Strategy Development

Read [docs/model-training.md](../../../docs/model-training.md), [docs/agent-training.md](../../../docs/agent-training.md), and [docs/model-packages.md](../../../docs/model-packages.md) before changing labels, training, or portable inference. For the `btc-select-ctl model` snapshot, Stage 1/2, packaging, verification, and handoff workflow, follow [btc-select-research](../btc-select-research/SKILL.md).

## 1. Screen the Hypothesis First

- Measure the candidate pattern with the exact target label (`six-4h-from-signal-v1`, `atr-tp25-sl20-72h-v1`, or custom `label_config`) against a **matched-timeframe random baseline** (e.g. all closed 4h bars in the same period, identical barrier/fee/slippage).
- Contrast historical winners vs losers to derive interpretable, causal filters and numeric `%` features rather than curve-fitting.

## 2. Implement the Freqtrade v3 `IStrategy`

Follow [examples/ExampleStrategy.py](../../../examples/ExampleStrategy.py) and [macd_deep_reversal.py](../../../engine/btc_select/strategies/macd_deep_reversal.py):
- Set `INTERFACE_VERSION = 3`, `timeframe = "15m"`, `btc_select_label_mode`, and `btc_select_alert_trends`.
- Implement `populate_indicators` and `populate_entry_trend` outputting finite `%`-prefixed features, binary `enter_long` / `enter_short`, and `trend` (`"up"` / `"down"` / `"flat"`). Desktop/offline classification never executes `populate_exit_trend` or `custom_exit`.
- For built-in strategies, register in both `engine/btc_select/__init__.py` (`BUILTIN_STRATEGIES`) and `engine/btc_select/strategies/loader.py` (`BUILTIN_STRATEGY_CLASSES`).
- Validate with `btc-select-ctl model strategies --strategy /abs/path/MyStrategy.py --json`.

## 3. Causality & Unit Tests

- Run `btc-select-ctl model check-causality` both with `--no-czsc` and `--czsc` when CZSC features are used.
- Add `engine/tests/test_<strategy>.py` covering:
  1. Registration, `strategy_meta`, empty/short-frame safety, and finite `%` features.
  2. Exact UTC HTF close alignment (e.g. 4h signals fire only on UTC 4h-closing 15m bars).
  3. Truncation and future-perturbation invariance at decision bar `t`.
  4. Missing-candle gap isolation (no silent cross-gap rolling corruption).

## 4. Training & Debugging Notes

- Run the full two-stage flow via [btc-select-research](../btc-select-research/SKILL.md).
- For low-frequency wave strategies (`< 120` samples), prefer shallow conservative trees and avoid aggressive Optuna search.
- Expected harmless outputs:
  - Single-direction strategies report `status="insufficient"` and omit the inactive `side_B`/`side_S` directory.
  - `inference.json` `iteration_range=[0, 0]` means "use all boosted trees".
  - `Could not find step di in pipeline, returning None` from FreqAI is harmless noise.
- Sealed ROC-AUC, sealed Brier vs climatology, empty quarters, and matched random baseline metrics may need to be computed from `predict(...)` + `with_labels(..., label_config=...)` when absent from top-level `report.json`.
