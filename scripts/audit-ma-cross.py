#!/usr/bin/env python3
"""Independently replay archived MA research with a chronological 15m accounting loop."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


def audit(folder):
    result = json.loads((folder / "results.json").read_text())
    files = list(map(Path, result["input_sha256"]))
    for path in files:
        with path.open("rb") as stream:
            assert hashlib.file_digest(stream, "sha256").hexdigest() == result["input_sha256"][str(path)]
    data_file = next(p for p in files if p.name == "input.feather")
    funding_file = next(p for p in files if p.suffix == ".csv")
    marks_file = next(p for p in files if p not in (data_file, funding_file))
    start, end = pd.Timestamp(result["data_start"]), pd.Timestamp(result["end_exclusive"])

    def load(path):
        frame = pd.read_feather(path)
        return frame.loc[frame.date.between(start, end, inclusive="left")].reset_index(drop=True)

    frame, marks = load(data_file), load(marks_file)
    assert frame.date.equals(marks.date)
    dates = pd.DatetimeIndex(frame.date).as_unit("ns")
    opens, closes = frame.open.to_numpy(), frame.close.to_numpy()
    mark_open, mark_low, mark_high = (marks[c].to_numpy() for c in ("open", "low", "high"))
    step = pd.Timedelta(minutes=15)
    fees = pd.read_csv(funding_file)
    fees = fees.loc[fees.instrument_name.eq("BTC-USDT-SWAP")]
    fees.index = pd.DatetimeIndex(pd.to_datetime(fees.funding_time, unit="ms", utc=True)).as_unit("ns")
    fees = fees.loc[(fees.index > start) & (fees.index < end)]
    expected_fees = pd.date_range(start, end, freq="8h", inclusive="neither").as_unit("ns")
    irregular = fees.index.difference(expected_fees)
    unknown = expected_fees.difference(fees.index).union(irregular)
    rates = fees.loc[fees.index.isin(expected_fees)].funding_rate.to_dict()
    times_ns = dates.asi8
    unknown_ns = unknown.asi8
    step_ns = step.value
    funding_cash = np.zeros(len(frame))
    for instant, rate in rates.items():
        position = dates.get_loc(instant)
        funding_cash[position] = rate * mark_open[position]
    four = frame.set_index("date").resample("4h").close.last()
    averages = {n: four.rolling(n).mean().to_numpy() for n in (48, 96, 144, 200)}
    risk = result["config"]["risk"]
    margin, fee, maintenance = 1 / risk["leverage"], risk["taker_fee"], risk["maintenance_rate"]
    cache, count, max_error = {}, 0, 0.

    def replay(signal, side, policy):
        entry_time = signal + step
        a = dates.get_loc(entry_time)
        entry, sign = opens[a], 1 if side == "B" else -1
        paid, best = 0., 0.
        unknown_after = unknown_ns.searchsorted(entry_time.value, side="right")
        first_unknown = unknown_ns[unknown_after] if unknown_after < len(unknown_ns) else end.value + step_ns
        for i in range(a, len(frame)):
            close_ns = times_ns[i] + step_ns
            if first_unknown < close_ns:
                return {"status": "missing_funding"}
            if i > a:
                paid += sign * funding_cash[i]
            line = (entry - sign * (entry * margin - paid)) / (1 - sign * (maintenance + fee))
            liquidated = mark_low[i] <= line if sign == 1 else mark_high[i] >= line
            if liquidated:
                return {"status": "closed", "exit_time": pd.Timestamp(close_ns, tz="UTC"), "exit_reason": "liquidation",
                        "liquidated": True, "exit_net_return": -margin - fee, "best_4h_return": best,
                        "funding_cost": paid / entry, "holding_hours": (i - a + 1) / 4}
            if (i + 1) % 16:
                continue
            best = max(best, sign * (closes[i] - entry) / entry)
            moving_average = averages[policy["ma"]][i // 16]
            reasons = []
            if sign * (closes[i] - moving_average) < 0:
                reasons.append("ma")
            if policy.get("stagnation_bars") == (i - a + 1) // 16:
                threshold = entry * policy["min_move_pct"] / 100
                if best * entry <= threshold + np.spacing(entry):
                    reasons.append("stagnation")
            if reasons:
                return {"status": "closed", "exit_time": pd.Timestamp(close_ns, tz="UTC"), "exit_reason": reasons[0],
                        "liquidated": False, "best_4h_return": best,
                        "exit_net_return": (sign * (closes[i] - entry) - fee * (entry + closes[i]) - paid) / entry,
                        "funding_cost": paid / entry, "holding_hours": (i - a + 1) / 4}
        return {"status": "right_censored"}

    for policy, values in result["config"]["policies"].items():
        assert values["period"] == "4h" and values["ma"] in averages
        for side in ("B", "S"):
            for definition in result["crossing_definitions"]:
                name = definition["name"]
                pool = pd.read_feather(folder / f"{policy}-{side}-{name}.feather")
                fast, slow = definition["fast"], definition["slow"]
                spread = (averages[fast] if fast else four.to_numpy()) - averages[slow]
                previous = np.r_[np.nan, spread[:-1]]
                crossing = (spread > 0) & (previous <= 0) if side == "B" else (spread < 0) & (previous >= 0)
                decision = four.index + pd.Timedelta(hours=4)
                inside = (decision >= pd.Timestamp(result["feature_ready"])) & (decision < pd.Timestamp(result["folds"][-1]["val_end"]))
                expected = pd.DatetimeIndex(decision[crossing & inside] - step)
                actual = pd.DatetimeIndex(pool.loc[pool.rule, "date"])
                assert actual.equals(expected), (policy, side, name, "crossing dates")
                assert not pool.loc[pool.rule, "leg"].duplicated().any()
                assert (pool.regression == (pool.rule & pool.predicted_return.gt(0))).all()
                for row in pool.itertuples():
                    key = policy, side, row.date
                    if key not in cache:
                        cache[key] = replay(row.date, side, values)
                    wanted = cache[key]
                    assert row.status == wanted["status"], (key, row.status, wanted)
                    if row.status == "closed":
                        for column, value in wanted.items():
                            observed = getattr(row, column)
                            if isinstance(value, (int, float)) and not isinstance(value, bool):
                                error = abs(observed - value)
                                max_error = max(max_error, error)
                                assert error < 1e-10, (key, column, observed, value)
                            else:
                                assert observed == value, (key, column, observed, value)
                    count += 1
                for arm, summary in result["results"][policy][side][name]["oos"].items():
                    selected = pool.loc[pool[arm] & pool.oos]
                    assert len(selected) == summary["alerts"]
                    if len(selected) and selected.status.eq("closed").all():
                        assert abs(selected.exit_net_return.mean() - summary["mean"]) < 1e-12
                        for column, field in (("matched_mean", "timing_excess"), ("regime_mean", "regime_excess")):
                            if summary.get(field) is not None:
                                assert abs((selected.exit_net_return - selected[column]).mean() - summary[field]) < 1e-12
    for sides in result["fits"].values():
        for fits in sides.values():
            for fit in fits:
                assert pd.Timestamp(fit["latest_exit_time"]) <= pd.Timestamp(fit["origin"])
                assert pd.Timestamp(fit["start"]) >= start
    return {"checked_pool_rows": count, "distinct_outcomes": len(cache), "max_numeric_error": max_error,
            "status": "passed", "risk": risk}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    report = audit(args.folder)
    (args.folder / "audit.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
