"""Offline crossing diagnostics, explicit funding gaps, and matched random controls."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .candles import STEP
from .isolated_exit import FOUR_HOURS, SETTLEMENT, IsolatedMarket
from .ma_cross_strategy import CROSSINGS, crossing_events
from .rule_exit_research import _draw_controls, regression_scores

NET = "exit_net_return"


class FundingCoverageMarket:
    """Never report or fit a return whose holding period crosses an unknown funding fee.

    The internal zero placeholder locates exposure to a missing settlement only.
    An outcome before that settlement is unaffected. Every outcome after it is
    discarded, including apparent liquidations, since collateral became unknown.
    The production simulator's strict complete-funding contract stays unchanged.
    """

    def __init__(self, frame, marks, rates, policy, risk):
        times = pd.DatetimeIndex(frame.date).as_unit("ns")
        cutoff = times[-1] + STEP
        expected = times[1:][times[1:].floor(SETTLEMENT) == times[1:]]
        if rates.index.has_duplicates or not rates.index.is_monotonic_increasing:
            raise ValueError("Funding settlements must be sorted and unique")
        actual = rates.loc[(rates.index > times[0]) & (rates.index < cutoff)]
        if not np.isfinite(actual).all():
            raise ValueError("Invalid funding settlement")
        # Historical OKX archives also contain delayed/off-grid timestamps.
        # Preserve them for provenance. Their exposure stays unknown, instead
        # of silently snapping an actual settlement onto the usual 8h clock.
        self.irregular = actual.loc[~actual.index.isin(expected)]
        actual = actual.loc[actual.index.isin(expected)]
        self.missing = expected.difference(actual.index)
        self.unknown_times = self.missing.union(self.irregular.index)
        self.market = IsolatedMarket(frame, marks, actual.reindex(expected, fill_value=0), policy, risk)
        self.cutoff = cutoff

    def labels(self, dates, side):
        labels = self.market.labels(dates, side)
        end = labels.exit_time.fillna(self.cutoff)
        left = self.unknown_times.searchsorted(labels.entry_time, side="right")
        right = self.unknown_times.searchsorted(end, side="left")
        unknown = right > left
        labels["unknown_settlements"] = np.maximum(0, right - left)
        # No hypothetical price, holding duration, exit reason or risk outcome
        # survives the point at which the actual collateral becomes unknown.
        for column in labels.columns:
            if column in ("entry_time", "entry_price", "unknown_settlements", "status"):
                continue
            if pd.api.types.is_datetime64_any_dtype(labels[column]):
                labels.loc[unknown, column] = pd.NaT
            elif pd.api.types.is_bool_dtype(labels[column]):
                labels[column] = labels[column].astype(object)
                labels.loc[unknown, column] = None
            else:
                labels.loc[unknown, column] = np.nan
        labels.loc[unknown, "status"] = "missing_funding"
        return labels


def calendar_folds(start, end):
    boundaries = pd.date_range(start, end, freq="QS").union(pd.DatetimeIndex([start, end])).sort_values()
    return [dict(fold_index=i, val_start=a, val_end=b) for i, (a, b) in enumerate(zip(boundaries[:-1], boundaries[1:], strict=True))]


def prepare_crossings(analyzed, crossing_ids):
    decision = analyzed.date + STEP
    bars = analyzed.loc[decision.eq(decision.dt.floor(FOUR_HOURS))].copy()
    features = [c for c in analyzed if c.startswith("%-")]
    finite = np.isfinite(bars[features].to_numpy(float)).all(axis=1)
    flags = {}
    for i in crossing_ids:
        name = CROSSINGS[i][0]
        spread = bars[f"%-spread_{name}_4h"]
        up, down = crossing_events(spread)
        flags[name] = {"B": up & finite, "S": down & finite}
    bars["phase"] = np.select(
        [bars["%-distance_ma200_4h"].gt(0) & bars["%-slope_ma200_4h"].gt(0),
         bars["%-distance_ma200_4h"].lt(0) & bars["%-slope_ma200_4h"].lt(0)],
        ["up", "down"], default="mixed",
    )
    return bars, flags, features, pd.Series(finite, index=bars.index)


def pooled_forecasts(analyzed, bars, flags, features, market, folds, side, cfg, check_budget):
    """Pool the declared crossing events, with each timestamp counted once.

    A single model per direction/exit/quarter uses the same feature definition
    for every entry arm. No rare MA pair receives a model fitted on fewer than
    the shared regressor's minimum number of distinct past entries.
    """
    events = pd.concat([value[side] for value in flags.values()], axis=1).any(axis=1)
    data = analyzed.copy()
    mask = pd.Series(False, index=data.index)
    mask.loc[bars.index] = events
    data["enter_long" if side == "B" else "enter_short"] = mask.astype(int)
    data[f"alert_eligible_{side}"] = mask
    settings = dict(
        feature_sets={"fixed": {"include": features}}, xgb_sets={"fixed": cfg["xgb"]},
        seed=cfg["seed"], resources=cfg["resources"],
    )
    selected = dict(model=dict(features="fixed", window=cfg["fit_window"], xgb="fixed"), features=features)
    return regression_scores(
        data, market, folds, side=side, selected=selected, settings=settings, check_budget=check_budget,
        decision_offset=STEP,
    )


def crossing_pool(bars, flags, finite, name, side, labels, folds, predictions):
    spread = bars[f"%-spread_{name}_4h"]
    eligible = spread.gt(0) if side == "B" else spread.lt(0)
    data = bars[["date", "phase"]].copy()
    data["leg"] = (~eligible).cumsum()
    age = (eligible.groupby(data.leg).cumsum() - 1) * 4
    data["age"] = pd.cut(age, [0, 24, 72, np.inf], right=False, labels=["0-24", "24-72", "72+"])
    data["fold"] = -1
    for fold in folds:
        # Attribute to the decision/entry boundary, not the previous 15m open.
        inside = (bars.date + STEP).between(fold["val_start"], fold["val_end"], inclusive="left")
        data.loc[inside, "fold"] = fold["fold_index"]
    data["rule"] = flags[name][side]
    data["predicted_return"] = bars.date.map(predictions)
    data["regression"] = data.rule & data.predicted_return.gt(0)
    pool = data.loc[eligible & finite & data.fold.ge(0)].join(labels)
    matched = pool.groupby(["fold", "leg", "phase", "age"], observed=True)[NET]
    pool["matched_count"] = matched.transform("size")
    # A missing outcome invalidates its matching set. Do not average only the
    # subset of random entries that happened to have an observable future.
    complete = matched.transform("count").eq(pool.matched_count)
    pool["matched_mean"] = matched.transform("mean").where(complete)
    # A second diagnostic matches the observable 4h regime, quarter and age
    # across all eligible legs. Weight each leg equally, then each time within
    # that leg. This does not impose unique-leg assignment on multiple draws.
    leg = pool.groupby(["fold", "phase", "age", "leg"], observed=True)[NET].agg(["mean", "count", "size"])
    leg["value"] = leg["mean"].where(leg["count"].eq(leg["size"]))
    regime = leg.groupby(level=[0, 1, 2], observed=True).value.agg(["mean", "count", "size"])
    regime["value"] = regime["mean"].where(regime["count"].eq(regime["size"]))
    keys = pd.MultiIndex.from_frame(pool[["fold", "phase", "age"]])
    pool["regime_mean"] = regime.value.reindex(keys).to_numpy()
    return pool


def _descriptive(selected):
    net = selected[NET]
    complete = bool(selected.status.eq("closed").all())
    return dict(
        alerts=len(selected), closed=int(net.count()), complete=complete,
        unknown_funding=int(selected.status.eq("missing_funding").sum()),
        right_censored=int(selected.status.eq("right_censored").sum()),
        liquidations=int(selected.liquidated.fillna(False).astype(bool).sum()),
        mean=net.mean() if complete else None, observed_mean=net.mean(), median=net.median(),
        wins=int(net.gt(0).sum()), mean_hours=selected.holding_hours.mean(),
        mean_ex_top3=net.sort_values(ascending=False).iloc[3:].mean() if complete else None,
        reasons=selected.exit_reason.value_counts().to_dict(),
    )


def _contrasts(selected):
    complete = bool(len(selected) and selected.status.eq("closed").all())
    result = {}
    for column, label in (("matched_mean", "timing_excess"), ("regime_mean", "regime_excess")):
        result[label] = (selected[NET] - selected[column]).mean() if complete and selected[column].notna().all() else None
    return result


def summarize(pool, arm, fold_ids, cfg):
    selected = pool.loc[pool[arm]]
    if selected.leg.duplicated().any():
        raise ValueError("Repeated crossing alert in a single eligible trend leg")
    out = _descriptive(selected)
    folds = []
    for index in fold_ids:
        part = selected.loc[selected.fold.eq(index)]
        matched = part[NET] - part.matched_mean
        folds.append(dict(
            fold=int(index), alerts=len(part), mean=part[NET].mean() if part.status.eq("closed").all() else None,
            matched_mean=part.matched_mean.mean() if part.matched_mean.notna().all() else None,
            timing_excess=matched.mean() if matched.notna().all() else None,
            regime_excess=_contrasts(part)["regime_excess"],
            liquidations=int(part.liquidated.fillna(False).astype(bool).sum()),
        ))
    out["folds"] = folds
    out["years"] = {str(year): {**_descriptive(part), **_contrasts(part)} for year, part in selected.groupby((selected.date + STEP).dt.year)}
    out["phases"] = {phase: dict(
        **_descriptive(part),
        **_contrasts(part),
    ) for phase, part in selected.groupby("phase")}
    out["pool_unknown"] = int(pool.status.ne("closed").sum())
    out.update(_contrasts(selected))
    if selected.empty:
        out["control_status"] = "no_alerts"
        return out
    if not selected.status.eq("closed").all() or not selected.matched_mean.notna().all():
        out["control_status"] = "incomplete_matched_followup"
        return out
    rng = np.random.default_rng(cfg["seed"])
    random = _draw_controls(pool, folds, cfg["random_draws"], rng) if pool.status.eq("closed").all() else None
    excess = selected[NET] - selected.matched_mean
    out.update(
        control_status="matched" if random is not None else "matched_only",
        same_leg=selected.matched_mean.mean(), timing_excess=excess.mean(),
        median_matched_times=selected.matched_count.median(), single_time=int(selected.matched_count.eq(1).sum()),
        positive_folds=sum(f["mean"] is not None and f["mean"] > 0 for f in folds),
        beats_same_leg=sum(f["timing_excess"] is not None and f["timing_excess"] > 0 for f in folds),
        positive_and_beats_same_leg=sum(f["mean"] is not None and f["mean"] > 0 and f["timing_excess"] is not None and f["timing_excess"] > 0 for f in folds),
        beats_regime=sum(f["regime_excess"] is not None and f["regime_excess"] > 0 for f in folds),
    )
    if random is not None:
        out.update(random_mean=random.mean(), excess=selected[NET].mean() - random.mean(),
                   tail=(1 + (random >= selected[NET].mean()).sum()) / (len(random) + 1))
    values = selected[["fold", NET]].assign(timing_excess=excess)
    columns = [NET, "timing_excess"]
    if selected.regime_mean.notna().all():
        values["regime_excess"] = selected[NET] - selected.regime_mean
        columns.append("regime_excess")
        out["regime_mean"] = selected.regime_mean.mean()
    totals = values.groupby("fold")[columns].sum().reindex(fold_ids, fill_value=0).to_numpy()
    counts = values.groupby("fold").size().reindex(fold_ids, fill_value=0).to_numpy()
    samples = rng.integers(len(fold_ids), size=(cfg["random_draws"], len(fold_ids)))
    sizes = counts[samples].sum(axis=1)
    draws = totals[samples[sizes > 0]].sum(axis=1) / sizes[sizes > 0, None]
    out["intervals"] = dict(zip(columns, np.quantile(draws, [.025, .975], axis=0).T, strict=True))
    return out
