#!/usr/bin/env python3
"""Apply funding and isolated-margin stress to frozen nominal signals only."""

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "engine"))

from btc_select.nominal_stress import fixed_risk_account, stress_outcome
from btc_select.price_action_research import _write

SCENARIOS = {
    "funding_only": {},
    "isolated20_mmr004": {"leverage": 20, "maintenance": 0.004},
    "isolated20_mmr010": {"leverage": 20, "maintenance": 0.01},
    "isolated20_stop10bp": {"leverage": 20, "maintenance": 0.004, "stop_slippage": 0.001},
    "isolated20_stop_delay": {"leverage": 20, "maintenance": 0.004, "delay_stop": True},
}


def main(args):
    args.output.mkdir(parents=True, exist_ok=False)
    frame, marks = (pd.read_feather(args.inputs / file) for file in ("trades.feather", "marks.feather"))
    data = pd.read_csv(args.inputs / "funding.csv")
    data = data.loc[data.instrument_name.eq("BTC-USDT-SWAP")]
    rates = pd.Series(data.funding_rate.to_numpy(), index=pd.DatetimeIndex(pd.to_datetime(data.funding_time, unit="ms", utc=True)).as_unit("ns")).sort_index()
    trades = pd.read_csv(args.study / "trades.csv")
    for column in ("decision_time", "entry_time", "exit_time", "label_available_time"):
        if column in trades:
            trades[column] = pd.to_datetime(trades[column], utc=True)
    if "policy" not in trades and "exit_policy" in trades:
        trades["policy"] = trades.exit_policy
    # The primary arm was chosen before any new returns, with no ranking here.
    primary = "hard_stop_ma48"
    controls = [p for p in ("baseline_ma48", primary) if p in set(trades.policy)]
    if not controls or primary not in controls:
        raise ValueError("Frozen baseline and hard_stop_ma48 policy rows required")
    if "arm" in trades:
        trades = trades.loc[trades.arm.eq("rule")]
    if "oos" in trades:
        trades = trades.loc[trades.oos.eq(True)]
    elif "fold" in trades:
        trades = trades.loc[trades.fold.ge(0)]
    trades = trades.loc[trades.policy.isin(controls)].drop_duplicates(["policy", "side", "decision_time"])
    results = []
    for scenario, params in SCENARIOS.items():
        print(scenario, len(trades), flush=True)
        for original in trades.to_dict("records"):
            calculated = stress_outcome(original, frame, marks, rates, **params)
            results.append(dict(policy=original["policy"], side=original["side"], scenario=scenario,
                                decision_time=original["decision_time"], model_selected=bool(original.get("model_selected", original.get("regression", False))),
                                nominal_net=original["exit_net_return"], **calculated))
    result = pd.DataFrame(results)
    result.to_csv(args.output / "stress-trades.csv", index=False)
    summaries = []
    for (scenario, policy, side), group in result.groupby(["scenario", "policy", "side"]):
        for arm in ("rule", "regression"):
            subset = group if arm == "rule" else group.loc[group.model_selected]
            value = subset.net_after_funding
            complete = subset.status.eq("closed").all()
            summaries.append({"scenario": scenario, "policy": policy, "side": side, "arm": arm,
                                  "alerts": len(subset), "closed": int(value.notna().sum()), "statuses": subset.status.value_counts().to_dict(),
                                  "mean": value.mean() if complete else None, "observed_mean": value.mean(), "median": value.median(),
                                  "mean_change": (value - subset.nominal_net).mean() if complete else None,
                                  "mean_funding": subset.get("funding_cost", pd.Series(dtype=float)).mean(),
                                  "liquidations": int(subset.liquidated.sum()),
                                  "ambiguous_liquidation_stop": int(subset.get("ambiguous_liquidation_stop", pd.Series(dtype=float)).sum()),
                                  "worst": value.min(), "nominal_mean": subset.nominal_net.mean()})
    accounts = {}
    for arm in ("rule", "regression"):
        group = trades.loc[trades.policy.eq(primary)]
        if arm == "regression":
            group = group.loc[group.get("model_selected", group.get("regression", pd.Series(False, index=group.index))).eq(True)]
        account = fixed_risk_account(group)
        pd.DataFrame(account.pop("rows")).to_csv(args.output / f"account-{arm}.csv", index=False)
        accounts[arm] = account
    expected = pd.date_range((frame.date.iloc[0] + pd.Timedelta(minutes=15)).ceil("8h"), frame.date.iloc[-1] + pd.Timedelta(minutes=15), freq="8h", inclusive="left")
    _write(args.output / "stress-results.json", {
        "scope": "Separate diagnostics on identical frozen signals, no retraining, historical MMR tiers unverified",
        "scenarios": SCENARIOS, "summaries": summaries, "accounts": accounts,
        "funding_missing": list(expected.difference(rates.index)), "funding_irregular": list(rates.index.difference(expected)),
        "mark_extrema_priority": "Conservative liquidation-first for unobserved intrabar order",
        "funding_feature_usage": "None, realized funding only after entry, missing rates never assumed zero",
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("inputs", "study", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    main(parser.parse_args())
