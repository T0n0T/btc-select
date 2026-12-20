"""Bounded, research-only walk-forward comparison against matched random alerts.

Reuses the production FreqAI fitting, calibration, labels and alert de-duplication.
No model activation, final fitting, sealed evaluation or application data writes.
"""

from __future__ import annotations

import copy
import hashlib
import importlib.metadata
import json
import logging
import math
import shutil
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .candles import STEP
from .experiment_config import resolve_config, validate_resources
from .signals import LABEL_VERSION, ROUND_TRIP_FEE, alert_eligibility, first_alerts, with_labels
from .strategy import analyze, default_params
from .training import _fit_and_calibrate_side, _score_candidates_with_bundle, _select_feature_columns
from .validation import (
    MIN_CAL_SAMPLES,
    MIN_FIT_SAMPLES,
    build_rolling_folds,
    normalize_ohlcv_frame,
    to_json_safe,
    window_train_bounds,
)

DEFAULT_STRATEGIES = ("SwingBreakoutRetest", "SqueezeExpansion", "SqueezeExpansionRetest")


def _write(path: Path, document: Any) -> None:
    path.write_text(json.dumps(to_json_safe(document), ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _bounded(analyzed: pd.DataFrame, folds: list[dict], *, opportunity_period: str = "4h") -> pd.DataFrame:
    pieces = []
    for fold in folds:
        raw = analyzed.loc[analyzed.date.ge(fold["val_start"]) & analyzed.date.lt(fold["val_end"])].reset_index(drop=True)
        labeled = with_labels(raw, label_mode=LABEL_VERSION)
        labeled["fold"] = fold["fold_index"]
        pieces.append(labeled)
    out = pd.concat(pieces, ignore_index=True)
    decision = out.date + STEP
    out["random_opportunity"] = decision.eq(decision.dt.floor(opportunity_period))
    for side in ("B", "S"):
        eligible = alert_eligibility(out, side)
        out[f"leg_{side}"] = (~eligible).cumsum()
    return out


def _pool(frame: pd.DataFrame, side: str) -> pd.DataFrame:
    """Closed higher-timeframe opportunities in each eligible trend leg."""
    decision = frame.date + STEP
    mask = alert_eligibility(frame, side) & frame[f"ret_{side}"].notna()
    mask &= frame["random_opportunity"] if "random_opportunity" in frame else decision.eq(decision.dt.floor("4h"))
    return frame.loc[mask, ["fold", f"leg_{side}", f"ret_{side}"]]


def summarize(frame: pd.DataFrame, side: str, threshold: float) -> dict:
    alerts = first_alerts(frame, side, threshold) & frame[f"ret_{side}"].notna()
    selected = frame.loc[alerts]
    random_pool = _pool(frame, side)
    folds = []
    for fold in sorted(frame.fold.unique()):
        subset = selected.loc[selected.fold.eq(fold)]
        leg_means = random_pool.loc[random_pool.fold.eq(fold)].groupby(f"leg_{side}")[f"ret_{side}"].mean()
        mean = float(subset[f"ret_{side}"].mean()) if len(subset) else None
        null = float(leg_means.mean()) if len(leg_means) else None
        folds.append({"fold": int(fold), "count": len(subset), "mean": mean, "random_expectancy": null, "excess": mean - null if mean is not None and null is not None else None})
    n = len(selected)
    mean = float(selected[f"ret_{side}"].mean()) if n else None
    null = sum((f["random_expectancy"] or 0.0) * f["count"] for f in folds) / n if n else None
    active = sum(f["count"] > 0 for f in folds)
    return {
        "count": n, "label_hits": int(selected[f"label_{side}"].sum()),
        "mean": mean, "mean_after_extra_10bps": mean - 0.001 if mean is not None else None,
        "random_expectancy": null, "excess": mean - null if mean is not None and null is not None else None,
        "positive_folds": sum(f["mean"] is not None and f["mean"] > 0 for f in folds),
        "positive_excess_folds": sum(f["excess"] is not None and f["excess"] > 0 for f in folds),
        "active_folds": active, "total_folds": len(folds), "folds": folds,
    }


def _rank(result: dict) -> tuple:
    if result["mean"] is None:
        return (False, False, -1.0, -math.inf)
    positive = result["mean"] > 0 and result["excess"] > 0
    stability = min(result["positive_folds"], result["positive_excess_folds"]) / max(1, result["total_folds"])
    return (result["count"] >= 30, positive, stability, min(result["mean"], result["excess"]))


def _training_support(analyzed: pd.DataFrame, folds: list[dict]) -> dict[str, int]:
    """Count past-only windows with enough labeled candidates to attempt calibration."""
    result = {"B": 0, "S": 0}
    feature_cols = [c for c in analyzed.columns if c.startswith("%-")]
    for fold in folds:
        start, _, _ = window_train_bounds(analyzed.date.iloc[0], fold["val_start"], "2y")
        past = analyzed.loc[analyzed.date.ge(start) & analyzed.date.lt(fold["val_start"])].reset_index(drop=True)
        past = with_labels(past, label_mode=LABEL_VERSION)
        finite = np.isfinite(past[feature_cols].to_numpy(dtype=float)).all(axis=1)
        for side, signal in (("B", "enter_long"), ("S", "enter_short")):
            labels = past.loc[past[signal].eq(1) & finite, f"label_{side}"].dropna()
            result[side] += int(len(labels) >= MIN_FIT_SAMPLES + MIN_CAL_SAMPLES and labels.sum() >= 4 and (len(labels) - labels.sum()) >= 4)
    return result


def matched_random(frame: pd.DataFrame, side: str, summary: dict, *, draws: int, seed: int) -> dict:
    """Match direction, validation quarter, count and one alert per trend leg.

    Choose eligible trend legs uniformly, then one eligible close uniformly in
    each chosen leg. Keep a leg unique across quarters within every simulation.
    """
    n = summary["count"]
    if not n:
        return {"status": "no_alerts", "draws": 0}
    pool = _pool(frame, side)
    pools = {}
    for fold, group in pool.groupby("fold", sort=True):
        pools[int(fold)] = {int(leg): part[f"ret_{side}"].to_numpy(dtype=float) for leg, part in group.groupby(f"leg_{side}", sort=True)}
    rng = np.random.default_rng(seed)
    values = np.empty(draws, dtype=float)
    for i in range(draws):
        used = set()
        total = 0.0
        for fold in summary["folds"]:
            count = fold["count"]
            if not count:
                continue
            candidates = pools.get(fold["fold"], {})
            legs = np.array([leg for leg in candidates if leg not in used], dtype=np.int64)
            if len(legs) < count:
                return {"status": "insufficient_matched_legs", "fold": fold["fold"], "draws": i}
            chosen = rng.choice(legs, size=count, replace=False)
            for leg in chosen:
                outcomes = candidates[int(leg)]
                total += float(outcomes[rng.integers(len(outcomes))])
                used.add(int(leg))
        values[i] = total / n
    # Quarter block resampling retains within-quarter dependence among alerts.
    counts = np.array([f["count"] for f in summary["folds"]], dtype=float)
    totals = np.array([(f["mean"] or 0.0) * f["count"] for f in summary["folds"]], dtype=float)
    indices = rng.integers(0, len(counts), size=(draws, len(counts)))
    denominators = counts[indices].sum(axis=1)
    bootstrap = totals[indices].sum(axis=1)[denominators > 0] / denominators[denominators > 0]
    return {
        "status": "matched", "draws": draws,
        "median": float(np.median(values)), "interval_95": np.quantile(values, [0.025, 0.975]),
        "fraction_random_at_least_observed": (1 + int(np.sum(values >= summary["mean"]))) / (draws + 1),
        "quarter_block_mean_interval_95": np.quantile(bootstrap, [0.025, 0.975]),
    }


def _model_scores(analyzed, folds, *, side, model, settings, work, check_budget):
    features = settings["feature_sets"][model["features"]]
    columns = _select_feature_columns(analyzed, features)
    params = settings["xgb_sets"][model["xgb"]]
    records, probabilities = [], []
    for fold in folds:
        check_budget()
        start, cal_start, _ = window_train_bounds(analyzed.date.iloc[0], fold["val_start"], model["window"])
        def labeled(a, b):
            raw = analyzed.loc[analyzed.date.ge(a) & analyzed.date.lt(b)].reset_index(drop=True)
            return with_labels(raw, label_mode=LABEL_VERSION)
        fit = labeled(start, cal_start)
        cal = labeled(cal_start, fold["val_start"])
        full = labeled(start, fold["val_start"])
        val = labeled(fold["val_start"], fold["val_end"])
        bundle, info = _fit_and_calibrate_side(
            fit, cal, side=side, pair=f"{settings['symbol']}/USDT:USDT", feature_cols=columns,
            xgb_params=params, threads=settings["resources"]["threads"], work_dir=work / str(fold["fold_index"]),
            full_train_df=full, seed=settings["seed"],
        )
        probabilities.extend(_score_candidates_with_bundle(val, side, bundle))
        records.append({"fold": fold["fold_index"], **info})
    return np.array(probabilities), records, columns


def run(data_path: Path, output: Path, settings: dict) -> dict:
    """Execute a fixed early search, persist its choices, then run later diagnostics."""
    started = time.monotonic()
    output.mkdir(parents=True, exist_ok=False)
    settings = copy.deepcopy(settings)
    settings["resources"] = validate_resources(settings["resources"])
    strategies = tuple(settings.get("strategies", DEFAULT_STRATEGIES))
    if not strategies or any(not isinstance(name, str) for name in strategies):
        raise ValueError("strategies must be a non-empty list of strategy names")
    source_dir = output / "source" / "btc_select"
    source_dir.mkdir(parents=True)
    for source_file in Path(__file__).parent.glob("*.py"):
        shutil.copy2(source_file, source_dir / source_file.name)
    _write(output / "source" / "research-settings.json", settings)
    for logger in ("freqtrade", "datasieve", "sklearn"):
        logging.getLogger(logger).setLevel(logging.ERROR)
    def check_budget():
        if time.monotonic() - started > settings["resources"]["max_runtime_seconds"]:
            raise TimeoutError("Research runtime budget exceeded")
        used = sum(path.stat().st_size for path in output.rglob("*") if path.is_file())
        if used > settings["resources"]["max_disk_bytes"]:
            raise OSError("Research disk budget exceeded")
    check_budget()
    source = pd.read_feather(data_path)
    source["date"] = pd.to_datetime(source["date"], utc=True)
    frame = normalize_ohlcv_frame(source)
    boundary = pd.Timestamp(settings["selection_end"])
    if not frame.date.iloc[0] + pd.Timedelta(days=730 + 90) < boundary < frame.date.iloc[-1]:
        raise ValueError("selection_end needs two years of training, an early validation fold and later data")
    early_folds = build_rolling_folds(frame.date.iloc[0], boundary, min_train=pd.Timedelta(days=730))
    later_folds = []
    cursor = boundary
    end = frame.date.iloc[-1] + STEP
    while cursor + pd.Timedelta(days=90) <= end:
        later_folds.append({"fold_index": len(later_folds), "val_start": cursor, "val_end": cursor + pd.Timedelta(days=90)})
        cursor += pd.Timedelta(days=90)
    if not early_folds or not later_folds:
        raise ValueError("No complete validation folds")
    metadata = {
        "status": "running", "settings": settings,
        "data_path": str(data_path.resolve()), "data_sha256": hashlib.sha256(data_path.read_bytes()).hexdigest(),
        "raw_rows": len(source), "normalized_rows": len(frame), "start": frame.date.iloc[0], "end": end,
        "early_folds": early_folds, "later_folds": later_folds, "excluded_partial_tail_start": cursor,
        "label_version": LABEL_VERSION, "round_trip_fee": ROUND_TRIP_FEE,
        "packages": {name: importlib.metadata.version(name) for name in ("freqtrade", "pandas", "numpy", "xgboost-cpu", "scikit-learn")},
        "source_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (Path(__file__), Path(__file__).with_name("price_action_strategies.py"), Path(__file__).with_name("ma144_strategy.py"), Path(__file__).with_name("signals.py"), Path(__file__).with_name("training.py"), Path(__file__).with_name("strategy.py"))},
    }
    _write(output / "manifest.json", metadata)
    decisions, early_results = {}, {}
    prefix = frame.loc[frame.date.lt(boundary)].reset_index(drop=True)
    grids = settings.get("rule_grids", {})
    opportunity_periods = settings.get("opportunity_periods", {})
    for strategy in strategies:
        check_budget()
        folder = output / strategy
        folder.mkdir()
        if strategy in grids:
            grid = grids[strategy]
        elif strategy == "SwingBreakoutRetest":
            grid = settings["swing_grid"]
        else:
            grid = settings["squeeze_grid"]
        variants = []
        for index, candidate in enumerate(grid):
            params = {**default_params(strategy), **candidate}
            # Validate independent declarations before any fitting or metric selection.
            resolve_config({"strategy": strategy, "strategy_params": params}, strategy=strategy)
            analyzed = analyze(prefix, settings["symbol"], strategy, use_czsc=False, params=params)
            bounded = _bounded(analyzed, early_folds, opportunity_period=opportunity_periods.get(strategy, "4h")).assign(prob_B=1.0, prob_S=1.0)
            metrics = {side: summarize(bounded, side, 0.0) for side in ("B", "S")}
            variants.append({"index": index, "params": params, "metrics": metrics, "training_support": _training_support(analyzed, early_folds)})
        def joint(v):
            ranks = [_rank(v["metrics"][s]) for s in ("B", "S")]
            return (min(v["training_support"].values()),) + tuple(min(a[i] for a in ranks) for i in range(4))
        chosen = max(variants, key=joint)
        _write(folder / "rule-search.json", variants)
        analyzed = analyze(prefix, settings["symbol"], strategy, use_czsc=False, params=chosen["params"])
        base = _bounded(analyzed, early_folds, opportunity_period=opportunity_periods.get(strategy, "4h"))
        searched, chosen_models = {"B": [], "S": []}, {}
        for model in settings["model_candidates"]:
            resolve_config({
                "strategy": strategy, "strategy_params": chosen["params"],
                "features": settings["feature_sets"][model["features"]],
                "windows": [model["window"]],
                "xgb": {s: settings["xgb_sets"][model["xgb"]] for s in ("B", "S")},
            }, strategy=strategy)
            for side in ("B", "S"):
                check_budget()
                print(f"selection {strategy} {side} {model['name']}", flush=True)
                with tempfile.TemporaryDirectory(prefix="btc_select_research_") as temporary:
                    probs, records, columns = _model_scores(analyzed, early_folds, side=side, model=model, settings=settings, work=Path(temporary), check_budget=check_budget)
                scored = base.assign(**{f"prob_{side}": probs})
                for threshold in settings["probability_thresholds"]:
                    searched[side].append({"model": model, "threshold": threshold, "features": columns, "metrics": summarize(scored, side, threshold), "fit_records": records})
                scored[["date", "fold", f"prob_{side}"]].to_feather(folder / f"selection-{model['name']}-{side}.feather")
        for side in ("B", "S"):
            chosen_models[side] = max(searched[side], key=lambda item: _rank(item["metrics"]))
        decisions[strategy] = {"params": chosen["params"], "rule_index": chosen["index"], "models": chosen_models}
        early_results[strategy] = {"rule": chosen["metrics"], "models": searched}
        _write(folder / "model-search.json", searched)
    # Persist all choices before deriving any later candidate or model result.
    _write(output / "selection.json", decisions)
    results = {}
    for index, strategy in enumerate(strategies):
        check_budget()
        print(f"diagnostic {strategy}", flush=True)
        chosen = decisions[strategy]
        analyzed = analyze(frame, settings["symbol"], strategy, use_czsc=False, params=chosen["params"])
        base = _bounded(analyzed, later_folds, opportunity_period=opportunity_periods.get(strategy, "4h"))
        scores = base.copy()
        model_records = {}
        for side in ("B", "S"):
            selected = chosen["models"][side]
            with tempfile.TemporaryDirectory(prefix="btc_select_research_") as temporary:
                probs, records, _ = _model_scores(analyzed, later_folds, side=side, model=selected["model"], settings=settings, work=Path(temporary), check_budget=check_budget)
            scores[f"prob_{side}"] = probs
            model_records[side] = records
        keep = ["date", "fold", "trend", "enter_long", "enter_short", "alert_eligible_B", "alert_eligible_S", "prob_B", "prob_S", "label_B", "label_S", "ret_B", "ret_S", "leg_B", "leg_S", "random_opportunity"]
        scores[keep].to_feather(output / strategy / "diagnostic-scores.feather")
        arms = {}
        for arm in ("rule", "model"):
            evaluation = scores if arm == "model" else base.assign(prob_B=1.0, prob_S=1.0)
            arms[arm] = {}
            for side_i, side in enumerate(("B", "S")):
                check_budget()
                threshold = chosen["models"][side]["threshold"] if arm == "model" else 0.0
                summary = summarize(evaluation, side, threshold)
                random = matched_random(evaluation, side, summary, draws=settings["random_draws"], seed=settings["seed"] + index * 100 + side_i)
                required_positive = math.ceil(len(later_folds) * 2 / 3)
                summary["research_screen_passed"] = (
                    summary["count"] >= 30 and summary["mean"] is not None and summary["mean"] > 0
                    and summary["positive_folds"] >= required_positive
                    and summary["positive_excess_folds"] >= required_positive
                    and random["status"] == "matched"
                    and random["fraction_random_at_least_observed"] < 0.05 / (len(strategies) * 4)
                    and random["quarter_block_mean_interval_95"][0] > 0
                )
                arms[arm][side] = {"threshold": threshold, **summary, "random": random}
        results[strategy] = {"selection": chosen, "arms": arms, "fit_records": model_records}
        _write(output / strategy / "result.json", results[strategy])
    metadata["status"] = "completed"
    check_budget()
    report = {
        "status": "completed", "elapsed_seconds": time.monotonic() - started,
        "manifest": metadata, "results": results,
        "limitations": [
            "All history has been inspected in prior research. Later folds are exploratory rolling diagnostics, not an untouched sealed test.",
            "Costs include a fixed 0.10% round-trip fee. Slippage, spread and funding are absent. Additional 10bps stress is reported separately.",
            "Returns are 24h per-alert outcomes. Horizons across different trend legs/directions can overlap, so these means are not a portfolio equity curve.",
            "Probability predicts the existing six-observation label, while research selection ranks net expectancy and matched-random excess.",
            "Research thresholds below 50% do not change supported desktop tiers or production acceptance.",
            "Random controls condition on eligible trend states, validation quarter and observed alert counts, with one alert per trend leg. They do not establish future profitability.",
            f"The research screen uses 30 alerts, two-thirds positive/excess-positive quarters, a positive quarter-block confidence interval and a descriptive random tail below 0.05/{len(strategies) * 4}. It is not production model acceptance.",
            "Partial final quarters and labels crossing fit/calibration/validation boundaries are excluded. Missing data resets strategy state.",
        ],
    }
    _write(output / "results.json", report)
    _write(output / "manifest.json", metadata)
    return report
