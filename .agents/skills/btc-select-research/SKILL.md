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

# Offline Model Research (`btc-select-ctl model`)

`btc-select-ctl model` runs locally without a running desktop or grant file (set `BTC_SELECT_ENGINE=<engine_dir>` only to override the engine path). Only `indicator` commands talk to the desktop control channel.

## Guardrails

- Pass `--data-dir <isolated_data>` and write snapshots, runs, and packages to a fresh isolated directory; never touch real desktop data or grant files.
- Keep all exploration, feature ablation, and selection in Stage 1 (`--research-only`, `< sealed_start`). Evaluate the 365-day sealed year once in Stage 2 (`--frozen-from`).
- Never auto-enable models, commit/push/tag, or claim historical results prove future performance.

## Workflow

1. **Snapshot**: `btc-select-ctl model snapshot --symbol BTC --data-dir <isolated> --out <snap> --sealed-days 365 --json`
   - Keep full 15m history untouched for Stage 2; do not inspect or reconstruct the sealed slice from the snapshot.
2. **Check & validate**: run `model strategies`, `model check-causality` (4h prefix truncation + `1.85x` future OHLCV perturbation, bitwise check on `%` features, `trend`, `enter_long`, `enter_short`), and `model validate --config <cfg>`.
   - `hypothesis` is not a valid config key; keep hypotheses in your notes/report.
3. **Single-variable iteration** (start from [examples/agent-experiment.json](../../../examples/agent-experiment.json)):
   - Copy the full config per variant and change one dimension (`features.czsc` / `features.ablation` / `features.include`, `label`, `windows`, `strategy_params`, or `search`).
   - On ~4 years of pre-sealed data, `3y` in `windows` shrinks common folds; prefer `["1y", "full"]` or `["2y", "full"]`.
   - Single-direction strategies reporting 0 candidates / `insufficient` on the inactive side is expected.
4. **Stage 1 (`--research-only`)**: run `model train ... --research-only` into a fresh `--output` dir.
   - Verify `mode: "research"`, `research_only: true`, `sealed_test.status: "not_evaluated"`.
   - Compare B and S separately on `rolling_validation.common_fold_indices`; report fold count, alert count, hit rate, net expectancy, PF, empty folds, and `calibration_brier` (under `rolling_validation.feature_ablation[*]` or `window_comparison[*]`).
   - Stop iterating when gains flatten or sample counts get too small.
5. **Stage 2 (`--frozen-from` + `--package`)**: reuse the **exact same `--config`** (including `label` — `frozen_selection` freezes selection fields, not `label`).
   - Confirm `mode: "frozen"`, `selection.frozen: true`, `sealed_test.status: "evaluated"`, and that `label_config`, `feature_columns`, `chosen_window`, `best_params`, and `sealed_start` match Stage 1.
   - Independently verify with `model verify --package <zip> --input <isolated_data> --replay-out <csv> --tier 55 --json`. Replay includes training samples and checks inference consistency only, not forward evidence.
6. **Handoff & report**:
   - Report snapshot SHA-256 / row count / `sealed_start`, Stage 1 common-fold B/S evidence, Stage 2 sealed metrics (sample counts, empty quarters, fee/slippage/funding assumptions), matched-timeframe random baseline excess, degraded sides, small-sample caveats, and multiple-testing risk.
   - Label repeatedly viewed historical periods exploratory; only untouched post-freeze data is out-of-sample.
   - Give the user the verified `.btcmodel.zip` path for manual **模型管理 → 导入模型包** and explicit **启用版本**.
