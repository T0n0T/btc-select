#!/usr/bin/env python3
"""Add grouped risk distributions and paired quarterly model diagnostics."""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "engine"))

from btc_select.price_action_research import _write


def describe(frame):
    closed = frame.loc[frame.status.eq("closed")]
    net = closed.exit_net_return
    win, loss = net.loc[net > 1e-12], net.loc[net < -1e-12]
    complete = frame.status.eq("closed").all()
    quantiles = [0.0, 0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99, 1.0]
    distributions = {}
    for column in ("exit_net_return", "r_return", "mae_return", "mfe_return", "mae_r", "mfe_r", "holding_hours", "observed_holding_hours"):
        values = frame[column].dropna() if column in frame else pd.Series(dtype=float)
        distributions[column] = values.quantile(quantiles).to_dict() if len(values) else {}
    r = closed.r_return
    sorted_net = net.sort_values(ascending=False)
    return {"alerts": len(frame), "closed": len(closed), "complete": bool(complete), "settlement_ratio": len(closed) / len(frame) if len(frame) else None,
                "statuses": frame.status.value_counts().to_dict(), "mean": net.mean() if complete else None,
                "observed_mean": net.mean(), "median": net.median(), "average_win": win.mean(), "average_loss": loss.mean(),
                "payoff_ratio": win.mean() / abs(loss.mean()) if len(win) and len(loss) else None,
                "profit_factor": win.sum() / abs(loss.sum()) if len(loss) else None,
                "mean_r": r.mean(), "median_r": r.median(), "zero_after_costs": int(net.abs().le(1e-12).sum()),
                "r_bins": {"le_minus2": int(r.le(-2).sum()), "minus2_to_minus1": int((r.gt(-2) & r.le(-1)).sum()),
                            "minus1_to_zero": int((r.gt(-1) & r.lt(-1e-12)).sum()), "near_zero": int(r.abs().le(1e-12).sum()),
                            "zero_to1": int((r.gt(1e-12) & r.le(1)).sum()), "one_to3": int((r.gt(1) & r.le(3)).sum()), "over3": int(r.gt(3).sum())},
                "net_sum": net.sum(), "mean_ex_top3": sorted_net.iloc[3:].mean() if len(net) > 3 else None,
                "top3_share_positive": sorted_net.head(3).clip(lower=0).sum() / win.sum() if len(win) else None,
                "positive_r_over3": int(r.gt(3).sum()), "distributions": distributions,
                "reasons": frame.exit_reason.value_counts().to_dict(), "gap_stops": int(frame.gap_stop.sum()),
                "ambiguity_bars": int(frame.ambiguous_bars.sum()),
                "caveat": "Intrabar exit MAE/MFE use full exit candle as upper bounds, zero-cost-equivalent BE uses epsilon 1e-12"}


def bootstrap_comparison(rule, model, folds, *, seed=20261220, draws=10000):
    ids = [int(f["fold_index"]) for f in folds]
    rng = np.random.default_rng(seed)
    indices = rng.integers(len(ids), size=(draws, len(ids)))
    vectors = []
    for part in (rule, model):
        total = part.groupby("fold").exit_net_return.sum().reindex(ids, fill_value=0).to_numpy()
        count = part.groupby("fold").size().reindex(ids, fill_value=0).to_numpy()
        totals, counts = total[indices].sum(axis=1), count[indices].sum(axis=1)
        vectors.append(np.divide(totals, counts, out=np.full(draws, np.nan), where=counts > 0))
    valid = np.isfinite(vectors[0]) & np.isfinite(vectors[1])
    delta = vectors[1][valid] - vectors[0][valid]
    result = {"draws": draws, "effective_draws": int(valid.sum()), "method": "Paired resampling of all quarters, unequal alert counts, zero-alert quarters retained",
                  "mean_improvement": model.exit_net_return.mean() - rule.exit_net_return.mean(),
                  "interval_95": np.quantile(delta, [0.025, 0.975]) if len(delta) else None}
    if not rule.status.eq("closed").all() or not model.status.eq("closed").all():
        result.update(interval_95=None, mean_improvement=None, reason="Unsettled selected outcomes")
    return result


def analyze(args):
    import json

    result = json.loads((args.study / "results.json").read_text())
    trades = pd.read_csv(args.study / "trades.csv")
    trades["decision_time"] = pd.to_datetime(trades.decision_time, utc=True)
    trades["year"] = trades.decision_time.dt.year
    if "r_return" not in trades:
        trades["r_return"] = trades.r_multiple
    trades["quarter"] = trades.decision_time.dt.strftime("%Y") + "Q" + trades.decision_time.dt.quarter.astype(str)
    eligible = trades.loc[trades.in_validation]
    output = {"scope": "Exploratory, nominal, fees and simulated slippage included, funding excluded", "groups": {}, "model_increment": {}}
    for (policy, side), rows in eligible.groupby(["policy", "side"]):
        for arm in ("rule", "model") if policy == "hard_stop_ma48" else ("rule",):
            group = rows if arm == "rule" else rows.loc[rows.model_selected]
            summary = describe(group)
            summary["years"] = {str(k): describe(v) for k, v in group.groupby("year")}
            summary["quarters"] = {str(k): describe(v) for k, v in group.groupby("quarter")}
            summary["phases"] = {str(k): describe(v) for k, v in group.groupby("phase")}
            summary["leave_year_out"] = {str(year): describe(group.loc[group.year.ne(year)]) for year in sorted(eligible.year.unique())}
            output["groups"][f"{policy}:{side}:{arm}"] = summary
        if policy == "hard_stop_ma48":
            model = rows.loc[rows.model_selected]
            scorable_rule = rows.loc[rows.model_scorable]
            output["model_increment"][side] = {
                "all_rule_vs_model": bootstrap_comparison(rows, model, result["folds"]),
                "scorable_rule_vs_model": bootstrap_comparison(scorable_rule, model, result["folds"]),
                "rule_on_scorable": describe(scorable_rule), "model": describe(model),
            }
    output["initial_2022"] = {f"{p}:{s}": describe(v) for (p, s), v in trades.loc[trades.year.eq(2022)].groupby(["policy", "side"])}
    output["inventory"] = {"total_rows": len(trades), "statuses": trades.status.value_counts().to_dict(),
                               "unclosed": trades.loc[trades.status.ne("closed")].to_dict("records"),
                               "followup": trades.loc[trades.period.eq("followup")].to_dict("records")}
    _write(args.study / "extended-statistics.json", output)
    print(f"Saved {len(output['groups'])} groups and paired model comparisons")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", type=Path)
    analyze(parser.parse_args())
