"""Replay frozen BTC alerts and independently regress their realized rule-exit net returns."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import math
import shutil
import tempfile
import time
from collections import Counter
from dataclasses import asdict, dataclass, fields
from pathlib import Path

import numpy as np
import pandas as pd
from xgboost import XGBRegressor

from . import BUILTIN_STRATEGIES
from .candles import STEP
from .experiment_config import validate_resources
from .hourly_exit import HourlyExitMarket, HourlyExitPolicy
from .price_action_research import _bounded, _model_scores, _write
from .rule_exit import ExitMarket, ExitPolicy, RuleExitMarket
from .signals import LABEL_VERSION, alert_eligibility, first_alerts, first_qualified
from .strategy import analyze
from .training import _build_xgb_training_params, _select_feature_columns
from .validation import MIN_FIT_SAMPLES, normalize_ohlcv_frame, window_train_bounds

ARMS = ("rule", "model", "regression")
SIDES = ("B", "S")
Policy = HourlyExitPolicy | ExitPolicy


@dataclass(frozen=True)
class ExitPolicyProfiles:
    """A default exit policy with optional strategy and side overrides."""

    default: Policy
    profiles: dict[str, dict[str, Policy]]

    def resolve(self, strategy: str, side: str) -> Policy:
        if side not in SIDES:
            raise ValueError("Expected B or S")
        return self.profiles.get(strategy, {}).get(side, self.default)


def serialize_exit_policy(policy: Policy | ExitPolicyProfiles) -> dict:
    """Return a JSON-safe policy object, preserving profile boundaries."""
    if isinstance(policy, ExitPolicyProfiles):
        return {
            "default": serialize_exit_policy(policy.default),
            "profiles": {
                strategy: {
                    side: serialize_exit_policy(value)
                    for side, value in sides.items()
                }
                for strategy, sides in policy.profiles.items()
            },
        }
    return asdict(policy)


def resolve_exit_policy(policy: Policy | ExitPolicyProfiles, strategy: str, side: str) -> Policy:
    """Resolve one strategy and side while keeping single-policy callers compatible."""
    if isinstance(policy, ExitPolicyProfiles):
        return policy.resolve(strategy, side)
    return policy


def parse_exit_policy(raw: dict) -> Policy | ExitPolicyProfiles:
    """Read the BTC policy or replay a previously archived daily configuration."""
    if not isinstance(raw, dict):
        raise ValueError("Expected a JSON exit policy object")
    if "profiles" in raw:
        if set(raw) != {"default", "profiles"}:
            raise ValueError("Profiled exit policy accepts only default and profiles")
        if not isinstance(raw["profiles"], dict) or not raw["profiles"]:
            raise ValueError("profiles must be a non-empty object")
        default = parse_exit_policy(raw.get("default"))
        if isinstance(default, ExitPolicyProfiles):
            raise ValueError("Nested exit policy profiles are not supported")
        profiles = {}
        for strategy, sides in raw["profiles"].items():
            if not isinstance(strategy, str) or not strategy:
                raise ValueError("Profile strategy names must be non-empty strings")
            if not isinstance(sides, dict) or not sides or not set(sides).issubset(SIDES):
                raise ValueError(f"Profile {strategy} must contain B and/or S policies")
            profiles[strategy] = {}
            for side, value in sides.items():
                parsed = parse_exit_policy(value)
                if isinstance(parsed, ExitPolicyProfiles):
                    raise ValueError("Nested exit policy profiles are not supported")
                profiles[strategy][side] = parsed
        return ExitPolicyProfiles(default=default, profiles=profiles)
    if "timeframe" not in raw and any(field.name in raw for field in fields(ExitPolicy)):
        return ExitPolicy(**raw)
    return HourlyExitPolicy(**raw)


def regression_scores(
    analyzed, market, folds, *, side, selected, settings, check_budget, target_column="exit_net_return",
    decision_offset=pd.Timedelta(0),
):
    """Walk forward with a continuous return target and a strict, variable-length label embargo."""
    model = selected["model"]
    columns = _select_feature_columns(analyzed, settings["feature_sets"][model["features"]])
    if columns != selected["features"]:
        raise ValueError("Feature list differs from the frozen experiment")
    params = _build_xgb_training_params(
        settings["resources"]["threads"], settings["xgb_sets"][model["xgb"]], settings["seed"]
    )
    params.update(objective="reg:squarederror", eval_metric="rmse")
    candidate = analyzed["enter_long" if side == "B" else "enter_short"].eq(1)
    data = analyzed.loc[candidate & alert_eligibility(analyzed, side), ["date", *columns]]
    data = data.loc[np.isfinite(data[columns].to_numpy(dtype=float)).all(axis=1)]
    labels = market.labels(data.date, side)
    decision_times = data.date + decision_offset
    predictions = pd.Series(np.nan, index=data.date, dtype=float)
    records = []
    for fold in folds:
        check_budget()
        origin = fold["val_start"]
        start, _, _ = window_train_bounds(analyzed.date.iloc[0], origin, model["window"])
        past = decision_times.ge(start) & decision_times.lt(origin)
        # A close at the fold boundary ends the last pre-validation bar. No
        # OHLCV from any bar starting at or after the boundary may enter fit.
        train = past & labels.exit_time.le(origin) & labels.status.eq("closed")
        # A prediction only needs information at the signal, even at a fold or data boundary.
        test = decision_times.ge(origin) & decision_times.lt(fold["val_end"])
        target = labels.loc[train, target_column]
        entries = labels.loc[train, "entry_time"]
        info = {
            "fold": fold["fold_index"],
            "start": start,
            "origin": origin,
            "end": fold["val_end"],
            "fit_rows": int(train.sum()),
            "fit_entries": int(entries.nunique()),
            "fit_days": int(entries.dt.normalize().nunique()),
            "purged": int((past & ~train).sum()),
            "latest_exit_time": labels.loc[train, "exit_time"].max(),
            "candidates": int(test.sum()),
            "scored": 0,
        }
        if "exit_day" in labels:
            info["latest_exit"] = labels.loc[train, "exit_day"].max()
        records.append(info)
        if info["fit_entries"] < MIN_FIT_SAMPLES or not test.any():
            continue
        # Repeated signals mapping to the same opening share one unit of weight.
        weights = 1.0 / entries.groupby(entries).transform("size")
        estimator = XGBRegressor(**params)
        estimator.fit(
            data.loc[train, columns].to_numpy(), target.to_numpy() * 100, sample_weight=weights.to_numpy()
        )
        predictions.loc[data.loc[test, "date"]] = estimator.predict(data.loc[test, columns].to_numpy()) / 100
        info["scored"] = int(test.sum())
    return predictions, records


def _mean(series):
    return float(series.mean()) if series.notna().any() else None


def funding_costs(pool, side, frame, rates):
    """Sensitivity for BTC-USDT-SWAP periods with verified 8h settlements.

    Count only settlements strictly inside each holding period. Use the last
    closed 15m price as a proxy for each settlement mark.
    """
    closed = pool.loc[pool.status.eq("closed")]
    if closed.empty:
        return pd.Series(np.nan, index=pool.index)
    step = pd.Timedelta(hours=8)
    first = closed.entry_time.min().floor(step) + step
    last = closed.exit_time.max().ceil(step) - step
    if first > last:
        return pd.Series(0.0, index=closed.index).reindex(pool.index)
    times = pd.date_range(first, last, freq=step)
    actual = rates.loc[(rates.index >= times[0]) & (rates.index <= times[-1])]
    if not actual.index.as_unit("ns").equals(times.as_unit("ns")) or not np.isfinite(actual).all():
        raise ValueError("Incomplete or unexpected BTC funding settlements")
    prices = frame.set_index(frame.date + STEP).close.reindex(times)
    if not np.isfinite(prices).all():
        raise ValueError("Missing 15m close for funding settlement")
    cumulative = (actual * prices).cumsum().to_numpy()
    totals = np.r_[0.0, cumulative]
    start = times.searchsorted(closed.entry_time, side="right")
    stop = times.searchsorted(closed.exit_time, side="left")
    sign = 1 if side == "B" else -1
    return (sign * (totals[stop] - totals[start]) / closed.entry_price).reindex(pool.index)


def _draw_controls(opportunities, folds, draws, rng):
    """Sample eligible legs without replacement, then one uniform decision per leg.

    Preserve the number of *emitted* alerts, including open/unfilled ones. Do not
    choose the random time by conditioning on the future exit being observed.
    """
    codes, legs = pd.factorize(opportunities.leg, sort=False)
    used = np.zeros((draws, len(legs)), dtype=bool)
    sums = np.zeros(draws)
    counts = np.zeros(draws, dtype=int)
    for fold in folds:
        n = fold["alerts"]
        if not n:
            continue
        mask = opportunities.fold.eq(fold["fold"]).to_numpy()
        ids, starts, lengths = np.unique(codes[mask], return_index=True, return_counts=True)
        if n > len(ids) or (used[:, ids].sum(axis=1) > len(ids) - n).any():
            return None
        priorities = rng.random((draws, len(ids)))
        priorities[used[:, ids]] = np.inf
        chosen = np.argpartition(priorities, n - 1, axis=1)[:, :n]
        used[np.arange(draws)[:, None], ids[chosen]] = True
        # Candidates are chronological, so a trend leg is a contiguous slice within a fold.
        position = starts[chosen] + (rng.random(chosen.shape) * lengths[chosen]).astype(int)
        outcomes = opportunities.loc[mask, "exit_net_return"].to_numpy(dtype=float)[position]
        valid = np.isfinite(outcomes).sum(axis=1)
        total = np.nansum(outcomes, axis=1)
        sums += total
        counts += valid
        if (valid > 0).any():
            fold["random_mean"] = float(np.mean(total[valid > 0] / valid[valid > 0]))
    return sums[counts > 0] / counts[counts > 0]


def compare(opportunities, arm, *, draws, seed, tests, fold_ids=None):
    selected = opportunities.loc[opportunities[arm]]
    closed = selected.loc[selected.status.eq("closed")]
    net = closed.exit_net_return
    # Restrict entry/exit attribution to the very same signals in all three scenarios.
    paired = closed.dropna(subset=["signal_24h_net", "next_open_24h_net"])
    folds = []
    for index in fold_ids if fold_ids is not None else sorted(opportunities.fold.unique()):
        part = selected.loc[selected.fold.eq(index)]
        folds.append(
            dict(
                fold=int(index),
                alerts=len(part),
                closed=int(part.exit_net_return.count()),
                mean=_mean(part.exit_net_return),
                random_mean=None,
            )
        )
    result = {
        "alerts": len(selected),
        "closed": len(closed),
        "status_counts": selected.status.value_counts().to_dict(),
        "entry_days": int(closed.entry_time.dt.normalize().nunique()),
        "entry_count": int(closed.entry_time.nunique()),
        "wins": int(net.gt(0).sum()),
        "mean": _mean(net),
        "mean_after_extra_10bps": _mean(net - 0.001),
        "mean_without_best_three": _mean(net.sort_values(ascending=False).iloc[3:]),
        "median": float(net.median()) if len(net) else None,
        "active_folds": sum(f["closed"] > 0 for f in folds),
        "exit_reason_counts": closed.exit_reason.value_counts().to_dict(),
        "all_reason_counts": dict(Counter(reason for reasons in closed.exit_reasons for reason in reasons)),
        "paired": {
            "count": len(paired),
            "signal_24h": _mean(paired.signal_24h_net),
            "next_open_24h": _mean(paired.next_open_24h_net),
            "rule_exit": _mean(paired.exit_net_return),
            "entry_delta": _mean(paired.next_open_24h_net - paired.signal_24h_net),
            "exit_delta": _mean(paired.exit_net_return - paired.next_open_24h_net),
        },
        "folds": folds,
        "total_folds": len(folds),
        "positive_folds": sum(f["mean"] is not None and f["mean"] > 0 for f in folds),
        "positive_excess_folds": 0,
        "random_mean": None,
        "excess": None,
        "fraction_random_at_least_observed": None,
        "quarter_block_mean_interval_95": None,
        "valid_draws": 0,
        "research_screen_passed": False,
    }
    if "holding_hours" in closed:
        result["mean_holding_hours"] = _mean(closed.holding_hours)
        result["holding_hours_counts"] = {
            str(int(h)): int(n) for h, n in closed.holding_hours.value_counts().sort_index().items()
        }
    else:
        result["mean_holding_days"] = _mean(closed.holding_days)
    if not len(closed):
        result["control_status"] = "no_closed_alerts"
        return result
    rng = np.random.default_rng(seed)
    controls = _draw_controls(opportunities, folds, draws, rng)
    if controls is None or not len(controls):
        result["control_status"] = "no_valid_matches"
        return result
    counts = np.array([f["closed"] for f in folds])
    totals = np.array([(f["mean"] or 0) * f["closed"] for f in folds])
    block = rng.integers(0, len(folds), size=(draws, len(folds)))
    denominators = counts[block].sum(axis=1)
    valid = denominators > 0
    means = totals[block].sum(axis=1)[valid] / denominators[valid]
    interval = np.quantile(means, [0.025, 0.975]) if len(means) else None
    tail = (1 + int((controls >= result["mean"]).sum())) / (len(controls) + 1)
    positive_excess = sum(
        f["mean"] is not None and f["random_mean"] is not None and f["mean"] > f["random_mean"] for f in folds
    )
    required = math.ceil(len(folds) * 2 / 3)
    result.update(
        control_status="matched",
        valid_draws=len(controls),
        random_mean=float(controls.mean()),
        excess=result["mean"] - float(controls.mean()),
        fraction_random_at_least_observed=tail,
        positive_excess_folds=positive_excess,
        quarter_block_mean_interval_95=interval,
        research_screen_passed=bool(
            len(net) >= 30
            and result["mean"] > max(0, controls.mean())
            and min(positive_excess, result["positive_folds"]) >= required
            and interval is not None
            and interval[0] > 0
            and tail < 0.05 / tests
        ),
    )
    return result


def _opportunities(scores, market, side, threshold, forecast):
    rule = first_qualified(scores, side, pd.Series(True, index=scores.index))
    model = first_alerts(scores, side, threshold)
    expected = scores.date.map(forecast)
    regression = first_qualified(scores, side, expected.gt(0))
    mask = alert_eligibility(scores, side) & scores.random_opportunity
    if ((rule | model | regression) & ~mask).any():
        raise ValueError("Signals outside the frozen opportunity period")
    out = pd.DataFrame(
        {
            "date": scores.date,
            "decision_time": scores.date + STEP,
            "fold": scores.fold,
            "leg": scores[f"leg_{side}"],
            "signal_24h_net": scores[f"ret_{side}"],
            "probability_24h": scores[f"prob_{side}"],
            "predicted_exit_net_return": expected,
            "rule": rule,
            "model": model,
            "regression": regression,
        }
    ).loc[mask]
    return out.join(market.labels(out.date, side))


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _replay(analyzed, folds, settings, name, previous, cache, check_budget):
    """Reuse archived decisions when present. JSON-only reports can reconstruct them from the snapshot."""
    period = settings.get("opportunity_periods", {}).get(name, "4h")
    scores = _bounded(analyzed, folds, opportunity_period=period)
    if cache.is_file():
        archived = pd.read_feather(cache)
        # Arrow reads the original object-valued trend labels back as pandas strings.
        scores["trend"] = scores["trend"].astype(archived["trend"].dtype)
        for column in archived.columns.difference(["prob_B", "prob_S"]):
            if not scores[column].equals(archived[column]):
                raise ValueError(f"Frozen signal mismatch in {name}/{column}")
        scores[["prob_B", "prob_S"]] = archived[["prob_B", "prob_S"]]
    else:
        for side in SIDES:
            with tempfile.TemporaryDirectory(prefix="btc_select_exit_") as temp:
                probabilities, _, _ = _model_scores(
                    analyzed,
                    folds,
                    side=side,
                    model=previous["selection"]["models"][side]["model"],
                    settings=settings,
                    work=Path(temp),
                    check_budget=check_budget,
                )
            scores[f"prob_{side}"] = probabilities
    for side in SIDES:
        for arm in ("rule", "model"):
            old = previous["arms"][arm][side]
            if arm == "model" and old["threshold"] != previous["selection"]["models"][side]["threshold"]:
                raise ValueError(f"Conflicting frozen thresholds in {name}/{side}")
            decisions = (
                first_alerts(scores, side, old["threshold"])
                if arm == "model"
                else first_qualified(scores, side, pd.Series(True, index=scores.index))
            )
            values = scores.loc[decisions, f"ret_{side}"].dropna()
            if len(values) != old["count"] or (
                len(values) and not math.isclose(values.mean(), old["mean"], abs_tol=1e-12)
            ):
                raise ValueError(f"Cannot reproduce the frozen 24h reference for {name}/{side}/{arm}")
    return scores


def run(
    data_path: Path,
    output: Path,
    baselines: list[Path],
    policy: Policy | ExitPolicyProfiles,
    resources: dict,
    *,
    funding_path: Path | None = None,
):
    """Keep the original parameters, feature sets, windows and validation dates fixed."""
    started = time.monotonic()
    resources = validate_resources(resources)
    output.mkdir(parents=True, exist_ok=False)

    def check_budget():
        if time.monotonic() - started > resources["max_runtime_seconds"]:
            raise TimeoutError("Research runtime budget exceeded")
        if sum(p.stat().st_size for p in output.rglob("*") if p.is_file()) > resources["max_disk_bytes"]:
            raise OSError("Research disk budget exceeded")

    data_hash = _sha(data_path)
    frame = normalize_ohlcv_frame(pd.read_feather(data_path))
    default_policy = policy.default if isinstance(policy, ExitPolicyProfiles) else policy
    default_market = (
        HourlyExitMarket(frame, default_policy)
        if isinstance(default_policy, HourlyExitPolicy)
        else RuleExitMarket(frame, default_policy)
    )
    markets: dict[tuple[str, str], tuple[Policy, ExitMarket]] = {}

    def market_for(name: str, side: str):
        key = (name, side)
        if key not in markets:
            selected_policy = resolve_exit_policy(policy, name, side)
            market = (
                HourlyExitMarket(frame, selected_policy)
                if isinstance(selected_policy, HourlyExitPolicy)
                else RuleExitMarket(frame, selected_policy)
            )
            markets[key] = selected_policy, market
        return markets[key]

    source = output / "source" / "btc_select"
    source.mkdir(parents=True)
    for path in Path(__file__).parent.glob("*.py"):
        shutil.copy2(path, source)
    shutil.copy2(data_path, output / "input.feather")
    _write(source.parent / "rule-exit.json", serialize_exit_policy(policy))
    plan = {
        "version": default_market.version,
        "policy": serialize_exit_policy(policy),
        "round_trip_fee": default_market.fee,
        "resources": resources,
        "data_sha256": data_hash,
        "start": frame.date.iloc[0],
        "end": default_market.cutoff,
        "rows": len(frame),
        "source_sha256": {p.name: _sha(p) for p in sorted(source.glob("*.py"))},
        "packages": {
            p: importlib.metadata.version(p) for p in ("pandas", "numpy", "xgboost-cpu", "freqtrade")
        },
        "target": "exit_net_return",
        "regression_threshold_exclusive": 0,
        "return_unit": "fraction",
        "baselines": [],
        "arms": ARMS,
    }
    experiments = {}
    for path in baselines:
        report = json.loads(path.read_text(encoding="utf-8"))
        manifest = report["manifest"]
        if (
            report["status"] != "completed"
            or manifest["data_sha256"] != data_hash
            or manifest["label_version"] != LABEL_VERSION
            or manifest["round_trip_fee"] != default_market.fee
        ):
            raise ValueError("Expected a completed 24h reference on the same candles and fee")
        settings = manifest["settings"]
        settings["resources"] = resources
        folds = [
            {**f, "val_start": pd.Timestamp(f["val_start"]), "val_end": pd.Timestamp(f["val_end"])}
            for f in manifest["later_folds"]
        ]
        if plan["baselines"] and (folds != plan["folds"] or settings["symbol"] != plan["symbol"]):
            raise ValueError("Reference folds and symbols must agree")
        plan.update(folds=folds, symbol=settings["symbol"])
        plan["baselines"].append(
            {"report": path.name, "sha256": _sha(path), "strategies": list(report["results"])}
        )
        shutil.copy2(path, source.parent / f"baseline-{len(plan['baselines'])}.json")
        for name, previous in report["results"].items():
            if name not in BUILTIN_STRATEGIES:
                raise ValueError("Only built-in strategies can be replayed from reports")
            if name in experiments:
                raise ValueError(f"Duplicate strategy {name}")
            cache = path.parent / name / "diagnostic-scores.feather"
            experiments[name] = settings, previous, cache
    if not experiments:
        raise ValueError("No baseline strategies")
    rates = None
    if funding_path is not None:
        raw = pd.read_csv(funding_path, float_precision="round_trip")
        if plan["symbol"] != "BTC" or raw.empty or not raw.instrument_name.eq("BTC-USDT-SWAP").all():
            raise ValueError("Expected BTC-USDT-SWAP funding history")
        rates = raw.set_index(
            pd.to_datetime(raw.funding_time, unit="ms", utc=True).dt.as_unit("ns")
        ).funding_rate
        plan["funding_sensitivity"] = {
            "sha256": _sha(funding_path),
            "settlements": len(rates),
            "start": rates.index.min(),
            "end": rates.index.max(),
            "method": "8h settlements strictly inside holding interval, 15m close proxy for mark price",
        }
        shutil.copy2(funding_path, output / "funding.csv")
    plan["tests"] = len(experiments) * len(SIDES) * len(ARMS)
    _write(output / "plan.json", plan)
    results = {}
    for i, (name, (settings, previous, cache)) in enumerate(experiments.items()):
        check_budget()
        selection = previous["selection"]
        print(f"Replaying {name}", flush=True)
        analyzed = analyze(frame, settings["symbol"], name, use_czsc=False, params=selection["params"])
        scores = _replay(analyzed, plan["folds"], settings, name, previous, cache, check_budget)
        folder = output / name
        folder.mkdir()
        details = results[name] = {
            "params": selection["params"],
            "draws": settings["random_draws"],
            "seed": settings["seed"],
            "cached_scores_sha256": _sha(cache) if cache.is_file() else None,
            "sides": {},
        }
        for j, side in enumerate(SIDES):
            print(f"Fitting {name} {side} exit_net_return", flush=True)
            exit_policy, market = market_for(name, side)
            selected = selection["models"][side]
            forecast, records = regression_scores(
                analyzed,
                market,
                plan["folds"],
                side=side,
                selected=selected,
                settings=settings,
                check_budget=check_budget,
            )
            pool = _opportunities(scores, market, side, selected["threshold"], forecast)
            if rates is not None:
                pool["funding_cost"] = funding_costs(pool, side, frame, rates)
                pool["net_after_funding"] = pool.exit_net_return - pool.funding_cost
            pool.reset_index(drop=True).to_feather(folder / f"opportunities-{side}.feather")
            ledger = pool.loc[pool[list(ARMS)].any(axis=1)].copy()
            ledger["exit_reasons"] = ledger.exit_reasons.map(json.dumps)
            ledger.to_csv(folder / f"alerts-{side}.csv", index=False)
            arms = {}
            for arm in ARMS:
                check_budget()
                options = {
                    "draws": details["draws"],
                    "seed": settings["seed"] + i * 100 + j,
                    "tests": plan["tests"],
                    "fold_ids": [f["fold_index"] for f in plan["folds"]],
                }
                arms[arm] = compare(pool, arm, **options)
                if rates is not None:
                    adjusted = compare(pool.assign(exit_net_return=pool.net_after_funding), arm, **options)
                    arms[arm]["funding_sensitivity"] = {
                        key: adjusted[key]
                        for key in (
                            "mean",
                            "mean_after_extra_10bps",
                            "random_mean",
                            "excess",
                            "positive_folds",
                            "positive_excess_folds",
                            "fraction_random_at_least_observed",
                            "quarter_block_mean_interval_95",
                        )
                    }
            details["sides"][side] = {
                "exit_policy": serialize_exit_policy(exit_policy),
                "model": selected["model"],
                "probability_threshold": selected["threshold"],
                "fit": records,
                "arms": arms,
            }
        _write(folder / "result.json", details)
    check_budget()
    report = {
        "status": "completed",
        "plan": plan,
        "results": results,
        "limitations": [
            "Previously inspected history. Results are exploratory. No model activation.",
            "Each alert is independent for accounting, and holding periods can overlap. No portfolio compounding.",
            "Primary estimates omit funding, spread and slippage. Any funding sensitivity uses a mark-price proxy.",
            "Open marks are gross and unrealized. They do not contribute realized labels.",
            "Only signal times use complete validation folds. Exits can cross folds up to the data cutoff.",
        ],
    }
    _write(output / "results.json", report)
    check_budget()
    return report
