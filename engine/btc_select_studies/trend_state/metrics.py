"""Economic diagnostics. All partitions start from a single continuous net return ledger."""

from __future__ import annotations

import numpy as np

from .replay import STEPS_YEAR, drawdown, episodes, growth, matched, paired_interval, quarters, replay


def ratio(num, den):
    return float(num / den) if den > 0 else None


def path_metrics(path):
    net = path.net.to_numpy()
    years = len(net) / STEPS_YEAR
    annual = np.expm1(np.log1p(net).sum() / years)
    dd = drawdown(net)
    return {
        "steps": len(net),
        "gross": growth(path.gross),
        "net": growth(net),
        "annual": annual,
        "max_dd": dd,
        "sharpe": ratio(net.mean() * np.sqrt(STEPS_YEAR), net.std(ddof=1)) if len(net) > 1 else None,
        "sortino": ratio(net.mean() * np.sqrt(STEPS_YEAR), np.sqrt(np.mean(np.minimum(net, 0) ** 2))),
        "calmar": ratio(annual, -dd),
        "worst_step": net.min(),
        "expected_shortfall_5pct": np.sort(net)[: int(np.ceil(len(net) * 0.05))].mean(),
        "alerts": path.alert.sum(),
        "alerts_per_year": path.alert.sum() / years,
        "reversals": (path.prev * path.state == -1).sum(),
        "turnover": path.units.sum(),
        "flat": (path.state == 0).mean(),
    }


def leg_metrics(legs):
    gains, losses = legs.net[legs.net > 0], legs.net[legs.net < 0]
    return {
        "entries": len(legs),
        "wins": len(gains),
        "win_rate": ratio(len(gains), len(legs)),
        "mean_episode": legs.net.mean(),
        "worst_episode": legs.net.min(),
        "profit_factor": ratio(gains.sum(), -losses.sum()),
        "mean_hours": legs.hours.mean(),
        "median_hours": legs.hours.median(),
        "without_top3": growth(legs.net.drop(index=gains.nlargest(3).index)),
    }


def trend_metrics(path, atr_pct):
    """Ex-post proxy only. Non-overlapping seven-day moves of at least two initial 4h ATRs."""
    signs, captures, lags, coverage = [], [], [], []
    gross, market = path.gross.to_numpy(), path.market.to_numpy()
    state, scale = path.state.to_numpy(), atr_pct.to_numpy()
    for start in range(0, len(path) - 41, 42):
        window = slice(start, start + 42)
        move = growth(market[window])
        sign = int(np.sign(move)) if abs(move) >= 2 * scale[start] else 0
        if sign:
            captures.append(growth(gross[window]) / abs(move))
            aligned = np.flatnonzero(state[window] == sign)
            coverage.append(len(aligned) / 42)
            if signs and signs[-1] == -sign:
                lags.append(int(aligned[0] * 4) if len(aligned) else None)
        signs.append(sign)
    observed = [v for v in lags if v is not None]
    return {
        "strong_weeks": len(captures),
        "median_gross_capture": np.median(captures) if captures else None,
        "aligned_fraction": np.mean(coverage) if coverage else None,
        "opposing_weeks": len(lags),
        "missed_reversals": len(lags) - len(observed),
        "median_reversal_lag_hours_if_caught": np.median(observed) if observed else None,
    }


def breakdown(path):
    rows = {}
    for q, part in path.groupby(quarters(path.index)):
        market = growth(part.market)
        rows[q] = {
            "steps": len(part),
            "market": market,
            "regime": "up" if market > 0.10 else "down" if market < -0.10 else "range",
            "gross": growth(part.gross),
            "net": growth(part.net),
            "max_dd": drawdown(part.net),
            "alerts": part.alert.sum(),
            "turnover": part.units.sum(),
            "B_entries": (part.alert & (part.state == 1)).sum(),
            "S_entries": (part.alert & (part.state == -1)).sum(),
        }
    return rows


def funding_sensitivity(path, rates):
    if not len(rates):
        return None
    market = path.market.iloc[: len(rates)]
    state = path.state.to_numpy()[: len(rates)]
    charged = replay(market, state, funding=rates)
    return {
        "steps": len(market),
        "before": growth(replay(market, state).net),
        "after": growth(charged.net),
        "sum_paid": charged.funding.sum(),
        "after_dd": drawdown(charged.net),
    }


def decision_summary(path, atr_pct, rates, draws=512):
    legs = episodes(path)
    if not np.isclose(growth(legs.net), growth(path.net), rtol=1e-10, atol=1e-12):
        raise ArithmeticError("Episode and step returns disagree")
    stats = {
        **path_metrics(path),
        **leg_metrics(legs),
        "quarters": breakdown(path),
        "trend": trend_metrics(path, atr_pct),
        "matched": matched(path, draws),
        "double_cost": growth(path.gross - 2 * path.cost),
        "funding": funding_sensitivity(path, rates),
        "sides": {},
    }
    stats["positive_quarters"] = sum(v["net"] > 0 for v in stats["quarters"].values())
    stats["silent_quarters"] = [q for q, v in stats["quarters"].items() if not v["alerts"]]
    stats["without_best_quarter"] = growth(sorted(v["net"] for v in stats["quarters"].values())[:-1])
    for side, sign in (("B", 1), ("S", -1)):
        # Independent side-only portfolios split each reversal into one exit and one entry.
        # Their step *arithmetic* returns sum to the full path. Compound returns do not add.
        state = np.where(path.state == sign, sign, 0)
        sub = replay(path.market, state)
        sublegs = episodes(sub)
        stats["sides"][side] = {
            **path_metrics(sub),
            **leg_metrics(sublegs),
            "silent_quarters": [q for q, v in stats["quarters"].items() if not v[f"{side}_entries"]],
            "double_cost": growth(sub.gross - 2 * sub.cost),
            "funding": funding_sensitivity(sub, rates),
            "matched": matched(sub, draws),
            "quarters": breakdown(sub),
        }
    return stats, legs


def compare(paths):
    pairs = [
        ("E1", "E0"),
        ("E1", "E1_static"),
        ("E5_4h", "E5_cost_4h"),
        ("E5_4h", "E4_4h"),
        ("E5_4h", "E5H_4h"),
        ("E5_4h", "E1"),
    ]
    for key in paths:
        if key.startswith(("E2_", "E3_", "E4_", "E5_", "E5H_")) and "_static_" not in key:
            pairs.append((key, "E0"))
        if key.startswith(("E3_", "E5H_")) and "_static_" not in key:
            kind, horizon = key.split("_")
            direct = "E2" if kind == "E3" else "E4"
            pairs.extend((key, base) for base in ("E1", f"{direct}_{horizon}", f"{kind}_static_{horizon}"))
            if kind == "E5H":
                pairs.append((key, f"E3_{horizon}"))
    results = {}
    for name, base in pairs:
        if name not in paths or base not in paths:
            continue
        diff = (paths[name].net - paths[base].net) * 1e4
        q = quarters(diff.index)
        results[f"{name} - {base}"] = {
            "mean_bp": diff.mean(),
            "ci95_bp": paired_interval(diff, q),
            "positive_quarters": (diff.groupby(q).mean() > 0).sum(),
            "cumulative_difference": growth(paths[name].net) - growth(paths[base].net),
        }
    return results
