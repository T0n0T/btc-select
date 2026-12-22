---
name: btc-select-research
description: >-
  Runbook for operating an authorized BTC Select desktop research study via the
  btc-select-ctl CLI. Use whenever the user provides a research grant path
  (BTC_SELECT_GRANT), asks an agent to iterate experiment configs, run feature
  ablation/whitelists or exit-label variants inside a desktop study, compare
  candidates on common rolling folds, or submit a recommendation for human
  frozen acceptance.
---

# BTC Select Authorized Research (`btc-select-ctl`)

Use this workflow when iterating model configurations inside a desktop-created research study
using an issued grant file.

## Security & Scope Rules

1. **Grant path only**: export `BTC_SELECT_GRANT='/abs/path/to/grant_....json'` or pass
   `--grant <path>`. Never print, paste, log, or commit the token contents of a grant file.
2. **Stay inside the authorized control plane**: use `btc-select-ctl` only. Never read the
   sealed holdout directly, never modify files under `~/.local/share/io.btcselect.desktop`,
   and never attempt to activate models or bypass study budgets.
3. **Desktop must be running**: `btc-select-ctl` talks to the local desktop control endpoint
   (Unix socket on Linux, named pipe on Windows).

## Standard Iteration Loop

### 1. Inspect Capabilities, Study Scope, and Baseline

```sh
export BTC_SELECT_GRANT='/abs/path/to/research/grants/grant_....json'
btc-select-ctl capabilities --json
btc-select-ctl study get --json
btc-select-ctl experiment list --limit 20 --offset 0 --json
```

Read the baseline run's metrics and folds before proposing any variant:
```sh
btc-select-ctl experiment report <baseline_run_id> --limit 20 --offset 0 --json
```

### 2. Formulate a Single-Variable Hypothesis

Design one clear, testable change relative to the baseline (or parent run), such as:
- **Feature selection / auto ablation** (preferred over toggling CZSC alone):
  ```json
  {
    "hypothesis": "Run leak-free auto feature ablation on rolling folds to remove noisy dimensions",
    "features": { "czsc": "auto", "ablation": "auto" }
  }
  ```
  Or an explicit feature whitelist (`include` without CZSC columns automatically skips CZSC):
  ```json
  {
    "hypothesis": "Restrict to core 4h/1h/1d non-CZSC feature whitelist",
    "features": { "czsc": false, "include": ["%-macd_dea_pct_4h", "%-macd_dif_pct_4h"] }
  }
  ```
- **Label / exit barrier & cost sensitivity** (if compatible with the study):
  ```json
  {
    "hypothesis": "Test wider 3.0x ATR target and 1.5x ATR stop over 96h with 2bps/side slippage",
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
- **Window / history / strategy parameters**:
  ```json
  {
    "hypothesis": "Lock 2y fit window and deeper DEA percentile gate without Optuna overfitting",
    "windows": ["2y"],
    "strategy_params": { "dea_rank_max_pct": 25 },
    "search": { "strategy_trials": 0, "xgb_trials": { "B": 0, "S": 0 }, "seed": 42 }
  }
  ```

Omitted fields inherit cleanly from the study baseline.

### 3. Validate First, Then Submit Idempotently

Always run `validate` before `submit`, and always attach a unique `--request-id`
(`[A-Za-z0-9_-]{1,128}`):

```sh
btc-select-ctl experiment validate --file /tmp/variant_01.json --json
btc-select-ctl experiment submit --file /tmp/variant_01.json --request-id exp_variant_01 --json
```

If a command times out, retry with the **same** `--request-id` to avoid duplicate runs.

### 4. Monitor & Compare on Common Rolling Folds

```sh
btc-select-ctl experiment get <run_id> --json
btc-select-ctl experiment report <run_id> --limit 20 --offset 0 --json
btc-select-ctl experiment compare --baseline <baseline_run_id> --candidate <run_id> --json
```

Check every candidate critically:
- Compare B and S directions separately on date-aligned common folds (note: for single-direction
  strategies such as long-only `Macd4hDeepReversal`, the inactive `S` side reporting 0 candidates /
  `insufficient` is expected).
- Watch common-fold count: including `3y` in `windows` on ~4 years of pre-sealed history shrinks
  `common_fold_indices` to only the final 3 folds; prefer `["1y", "full"]` or `["2y", "full"]` for
  broader common-fold ablation comparisons.
- Inspect alert count, hit rate, net expectancy, profit factor, Brier score (located under
  `rolling_validation.feature_ablation[*].calibration_brier` or `window_comparison[*].calibration_brier`),
  and empty folds.
- Stop iterating once budget is low or improvements flatten out; do not brute-force trials.

### 5. Submit Recommendation for Human Frozen Acceptance

Only recommend a candidate when common-fold evidence is genuinely stronger and sample sizes
are defensible (if nothing improves over baseline, report that honestly without forcing a
recommendation):

```sh
btc-select-ctl recommendation submit --file /tmp/recommendation.json --request-id rec_01 --json
```

Recommendation JSON format:
```json
{
  "candidate_id": "<run_id>",
  "summary": "Hypothesis, exact config delta, and common-fold B/S rolling evidence.",
  "risks": [
    "Explicit sample size limits or empty quarters",
    "Any degraded direction or multiple-testing selection bias",
    "Sealed holdout remains untouched until manual desktop acceptance"
  ]
}
```

Hand back to the user so they can review and manually trigger **冻结验收 (Frozen Evaluation)**
and optional model activation in the BTC Select desktop UI.
