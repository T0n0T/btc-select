"""Execution accounting shared by policy selection, ablations and matched controls."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .data import BAR

FEE = 0.0005
SLIPPAGE = 0.0002
COST = FEE + SLIPPAGE
STEPS_YEAR = 365 * 6


def open_returns(raw: pd.DataFrame, index: pd.DatetimeIndex) -> pd.Series:
    """The decision at t uses [t-4h,t). The new state earns open(t) to open(t+4h)."""
    if not len(index) or not (index[1:] - index[:-1] == BAR).all():
        raise ValueError("Expected consecutive 4h decisions")
    times = index.append(pd.DatetimeIndex([index[-1] + BAR]))
    prices = raw.set_index("date").open.reindex(times).to_numpy(float)
    if not np.isfinite(prices).all() or (prices <= 0).any():
        raise ValueError("Unavailable execution open")
    return pd.Series(prices[1:] / prices[:-1] - 1, index=index, name="market")


def turnover(states: np.ndarray) -> np.ndarray:
    """Closed path, starting FLAT. Final liquidation is a charge, not a new alert."""
    units = np.abs(np.diff(states, axis=-1, prepend=0))
    units[..., -1] += np.abs(states[..., -1])
    return units


def replay(market: pd.Series, states, *, cost=COST, funding: pd.Series | None = None) -> pd.DataFrame:
    """One uninterrupted path. Partition only after replaying all outer folds together."""
    if isinstance(states, pd.Series) and not states.index.equals(market.index):
        raise ValueError("Misaligned state timestamps")
    if not np.isfinite(cost) or cost < 0:
        raise ValueError("Invalid cost")
    s = np.asarray(states)
    if s.shape != market.shape or not len(s) or not np.isin(s, [-1, 0, 1]).all():
        raise ValueError("Expected one valid state per interval")
    if not np.isfinite(market).all() or not (market.index[1:] - market.index[:-1] == BAR).all():
        raise ValueError("Missing 4h interval")
    if funding is not None and (not funding.index.equals(market.index) or not np.isfinite(funding).all()):
        raise ValueError("Funding coverage does not match replay")
    s = s.astype(np.int8)
    prev = np.r_[0, s[:-1]]
    gross = s * market.to_numpy()
    units = turnover(s)
    rates = s * funding.to_numpy() if funding is not None else np.zeros(len(s))
    net = gross - cost * units - rates
    if (net <= -1).any():
        raise ValueError("Non-positive equity multiplier")
    return pd.DataFrame(
        {
            "market": market,
            "prev": prev,
            "state": s,
            "alert": s != prev,
            "units": units,
            "gross": gross,
            "cost": cost * units,
            "funding": rates,
            "net": net,
        },
        index=market.index,
    )


def alerts(path: pd.DataFrame) -> pd.DataFrame:
    """Simulated transitions only, including exits to FLAT but excluding terminal accounting."""
    changed = path.loc[path.alert, ["prev", "state"]]
    return changed.replace({-1: "DOWN", 0: "FLAT", 1: "UP"})


def growth(returns) -> float:
    return float(np.prod(1 + np.asarray(returns)) - 1)


def drawdown(returns) -> float:
    equity = np.r_[1.0, np.cumprod(1 + np.asarray(returns))]
    return float((equity / np.maximum.accumulate(equity) - 1).min())


def runs(states):
    starts = np.r_[0, np.flatnonzero(np.diff(states)) + 1]
    return starts, states[starts], np.diff(np.r_[starts, len(states)])


def episodes(path: pd.DataFrame) -> pd.DataFrame:
    """Allocate a reversal's closing fee to the old leg and residual growth to the new one.

    Multiplying the episode factors exactly reconstructs equity. Terminal closure is
    already included in the final interval. This decomposition is for the base path.
    """
    s = path.state.to_numpy()
    starts, signs, lengths = runs(s)
    closing = path.alert.to_numpy() & (path.prev.to_numpy() != 0)
    unit_fee = path.cost.to_numpy() / np.maximum(1, path.units.to_numpy())
    close_log = np.log1p(-unit_fee) * closing
    active_log = np.log1p(path.net.to_numpy()) - close_log
    leg = np.add.reduceat(active_log, starts) + np.r_[close_log[starts[1:]], 0.0]
    frame = pd.DataFrame(
        {
            "start": path.index[starts],
            "end": path.index[starts + lengths - 1] + BAR,
            "state": signs,
            "hours": lengths * 4,
            "net": np.expm1(leg),
            "terminal": starts + lengths == len(s),
        }
    )
    return frame.loc[frame.state != 0].reset_index(drop=True)


def quarters(index: pd.DatetimeIndex) -> np.ndarray:
    return index.tz_localize(None).to_period("Q").astype(str).to_numpy()


def paired_interval(delta, groups, *, seed=42, samples=4000):
    """Resample entire calendar quarters, retaining the original paired arithmetic differences."""
    codes, ids = np.unique(groups, return_inverse=True)
    sums = np.bincount(ids, weights=np.asarray(delta, float))
    sizes = np.bincount(ids)
    picks = np.random.default_rng(seed).integers(len(codes), size=(samples, len(codes)))
    means = sums[picks].sum(axis=1) / sizes[picks].sum(axis=1)
    return np.quantile(means, [0.025, 0.975]).tolist()


def shuffled_paths(states: np.ndarray, groups, count: int, seed: int) -> np.ndarray:
    """Shuffle lengths by direction within quarter. Anchor all cross-quarter runs in place."""
    starts, signs, lengths = runs(states)
    # A run spanning a boundary stays fixed. Each quarter's other runs form one contiguous slice.
    interior = groups[starts] == groups[starts + lengths - 1]
    # Keep the forced close on the same bar relative to the final entry fee.
    interior[-1] = False
    rng = np.random.default_rng(seed)
    times = np.tile(lengths, (count, 1))
    for q in np.unique(groups):
        for sign in (-1, 0, 1):
            mask = interior & (groups[starts] == q) & (signs == sign)
            if mask.sum() > 1:
                times[:, mask] = rng.permuted(times[:, mask], axis=1)
    return np.repeat(np.tile(signs, count), times.ravel()).reshape(count, -1)


def matched(path: pd.DataFrame, count=512, seed=42) -> dict:
    """E6 conditions on the observed direction sequence, exposure and duration distribution."""
    state = path.state.to_numpy()
    groups = quarters(path.index)
    controls = shuffled_paths(state, groups, count, seed)
    random_net = controls * path.market.to_numpy() - COST * turnover(controls)
    net = path.net.to_numpy()
    totals = (1 + random_net).prod(axis=1) - 1
    # Difference first so 512 identical controls cannot create a fake winning quarter.
    delta = (net - random_net).mean(axis=0)
    return {
        "draws": count,
        "changed_fraction": np.mean(controls != state),
        "mean_net": totals.mean(),
        "net_range95": np.quantile(totals, [0.025, 0.975]),
        "excess": (growth(net) - totals).mean(),
        "mean_excess_bp": delta.mean() * 1e4,
        "paired_ci95_bp": paired_interval(delta * 1e4, groups, seed=seed),
        "positive_quarters": sum(delta[groups == q].mean() > 1e-15 for q in np.unique(groups)),
        "quarter_mean_net": {
            q: ((1 + random_net[:, groups == q]).prod(axis=1) - 1).mean() for q in np.unique(groups)
        },
    }
