#!/usr/bin/env python3
"""Run a predeclared, no-search derivative-factor diagnostic on frozen MA144 trades."""

from __future__ import annotations

import argparse
import hashlib
import html
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "engine"))

from btc_select.derivative_features import build_factor_table

LAG = pd.Timedelta(hours=1)
SEED = 20261221
DRAWS = 10_000


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def json_safe(value):
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    if isinstance(value, np.generic):
        return json_safe(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    if value is pd.NaT:
        return None
    return value


def wilson_interval(wins: int, count: int, z: float = 1.959963984540054):
    if count <= 0:
        return None
    proportion = wins / count
    denominator = 1 + z * z / count
    center = (proportion + z * z / (2 * count)) / denominator
    radius = z * math.sqrt(proportion * (1 - proportion) / count + z * z / (4 * count * count)) / denominator
    return [max(0.0, center - radius), min(1.0, center + radius)]


def load_source(path: Path, *, columns, quality_column=None):
    frame = pd.read_csv(path)
    result = pd.DataFrame({
        "observation_time": pd.to_datetime(frame["bar_end_utc"], utc=True),
        "available_time": pd.to_datetime(frame["bar_end_utc"], utc=True) + LAG,
    })
    for source, target in columns:
        result[target] = pd.to_numeric(frame[source], errors="raise")
    if quality_column:
        rel = pd.to_numeric(frame[quality_column], errors="coerce").abs()
        result["quality_status"] = np.where(rel.le(0.01), "ok", "volume_crosscheck_gt_1pct")
    return result.sort_values("observation_time", kind="stable").reset_index(drop=True)


def metrics(rows: pd.DataFrame) -> dict:
    net = pd.to_numeric(rows.exit_net_return, errors="coerce")
    r = pd.to_numeric(rows.r_return, errors="coerce")
    closed = rows.status.eq("closed") & net.notna()
    returns = net.loc[closed]
    wins, losses = returns[returns > 0], returns[returns < 0]
    random = pd.to_numeric(rows.loc[closed, "matched_random_mean"], errors="coerce")
    return {
        "signals": len(rows),
        "closed": int(closed.sum()),
        "settlement_ratio": float(closed.mean()) if len(rows) else None,
        "win_rate": float((returns > 0).mean()) if len(returns) else None,
        "win_rate_95_wilson": wilson_interval(int((returns > 0).sum()), len(returns)),
        "mean_net": float(returns.mean()) if len(returns) else None,
        "median_net": float(returns.median()) if len(returns) else None,
        "average_win": float(wins.mean()) if len(wins) else None,
        "average_loss_abs": float(abs(losses.mean())) if len(losses) else None,
        "payoff_ratio": float(wins.mean() / abs(losses.mean())) if len(wins) and len(losses) else None,
        "profit_factor": float(wins.sum() / abs(losses.sum())) if len(losses) else None,
        "mean_r": float(r.loc[closed].mean()) if closed.any() else None,
        "r_p05_p50_p95": [float(r.loc[closed].quantile(q)) for q in (0.05, 0.5, 0.95)] if closed.any() else None,
        "mean_mae": float(rows.loc[closed, "mae_return"].mean()) if closed.any() else None,
        "mean_mfe": float(rows.loc[closed, "mfe_return"].mean()) if closed.any() else None,
        "mean_holding_hours": float(rows.loc[closed, "holding_hours"].mean()) if closed.any() else None,
        "ex_best_three_mean": float(returns.sort_values(ascending=False).iloc[3:].mean()) if len(returns) > 3 else None,
        "matched_random_mean": float(random.mean()) if random.notna().all() and len(random) else None,
        "matched_random_excess": float(returns.mean() - random.mean()) if random.notna().all() and len(random) else None,
        "exit_reasons": rows.exit_reason.value_counts(dropna=False).to_dict(),
        "quarters": {
            str(q): {"signals": len(g), "closed": int(g.status.eq("closed").sum()),
                     "mean_net": float(g.exit_net_return.mean()) if g.exit_net_return.notna().any() else None}
            for q, g in rows.groupby("quarter", dropna=False)
        },
    }


def block_interval(rows: pd.DataFrame, seed: int, quarter_universe=None) -> dict:
    quarters = sorted(quarter_universe if quarter_universe is not None else rows.quarter.dropna().unique())
    if not quarters or not rows.status.eq("closed").all():
        return {"method": "10,000 paired calendar-quarter block draws; zero-alert quarters retained",
                "mean_95": None, "random_excess_95": None}
    grouped = []
    for quarter in quarters:
        part = rows.loc[rows.quarter.eq(quarter)]
        random = pd.to_numeric(part.matched_random_mean, errors="coerce")
        grouped.append((part.exit_net_return.sum() if len(part) else 0.0, len(part),
                        random.sum() if len(part) else 0.0, int(random.notna().sum())))
    values = np.asarray(grouped, dtype=float)
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(quarters), size=(DRAWS, len(quarters)))
    totals = values[indices, 0].sum(axis=1)
    counts = values[indices, 1].sum(axis=1)
    rand_totals = values[indices, 2].sum(axis=1)
    rand_counts = values[indices, 3].sum(axis=1)
    means = np.divide(totals, counts, out=np.full(DRAWS, np.nan), where=counts > 0)
    rand_means = np.divide(rand_totals, rand_counts, out=np.full(DRAWS, np.nan),
                           where=(rand_counts == counts) & (rand_counts > 0))
    excess = means - rand_means
    return {
        "method": "10,000 paired calendar-quarter block draws; zero-alert quarters retained",
        "quarters_in_scope": len(quarters),
        "zero_alert_quarters": len(quarters) - int(rows.quarter.nunique()),
        "mean_95": np.quantile(means[np.isfinite(means)], [0.025, 0.975]).tolist(),
        "random_excess_95": np.quantile(excess[np.isfinite(excess)], [0.025, 0.975]).tolist(),
        "draws_with_random_match": int(np.isfinite(excess).sum()),
    }


def factor_groups(rows: pd.DataFrame, column: str) -> list[dict]:
    usable = rows.loc[pd.to_numeric(rows[column], errors="coerce").notna()].copy()
    if len(usable) < 3:
        return []
    if usable[column].nunique() <= 2:
        usable["group_id"] = usable[column].astype(str)
        labels = {value: f"state={value}" for value in usable.group_id.unique()}
    else:
        usable["group_id"] = pd.qcut(usable[column], q=3, labels=False, duplicates="drop").astype("Int64").astype(str)
        labels = {str(value): f"T{int(value) + 1}" for value in usable.group_id.dropna().unique()}
    result = []
    for bucket, part in usable.groupby("group_id", dropna=True, sort=True):
        result.append({
            "label": labels[str(bucket)], "factor_min": float(part[column].min()),
            "factor_max": float(part[column].max()), "metrics": metrics(part),
            "block_interval": block_interval(part, SEED + sum(map(ord, str(bucket) + column)), rows.quarter.unique()),
        })
    return result


def make_chart(groups: dict) -> str:
    factor_labels = {
        "oi_change_24h_daily": "日级 OI 24h 变化",
        "oi_percentile_30d_daily": "日级 OI 30d 分位",
        "oi_change_4h": "4h OI 4h 变化",
        "oi_change_24h_4h": "4h OI 24h 变化",
        "oi_percentile_30d_4h": "4h OI 30d 分位",
        "taker_imbalance_4h": "主动量失衡 4h",
        "taker_imbalance_24h": "主动量失衡 24h",
        "taker_cvd_change_btc_4h": "主动量净额 4h",
        "taker_cvd_change_btc_24h": "主动量净额 24h",
        "price_taker_disagreement_24h": "价格与主动量方向分歧",
        "ohlcv_vol_compression_24h_vs_30d": "24h / 30d 波动比",
        "ohlcv_efficiency_24h": "价格效率 24h",
        "ohlcv_close_location_4h": "4h 收盘位置",
    }
    rows = []
    for side in ("B", "S"):
        for factor, data in groups.get(side, {}).items():
            points = data.get("tertiles", [])
            if points:
                rows.append((side, factor_labels.get(factor, factor), points))

    width = 900
    row_height = 29
    top = 60
    height = top + row_height * len(rows) + 10
    axis_x = 400
    half_width = 130
    max_abs = max((abs(group["metrics"]["mean_net"] or 0.0)
                   for _, _, points in rows for group in points), default=0.005)
    axis_limit = max(max_abs, 0.005)
    scale = half_width / axis_limit
    axis_bottom = top + row_height * len(rows)
    colors = ("#3678c8", "#e49b36", "#3a9b72")
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" role="img" aria-label="方向、因子分组的平均净收益点图">',
        '<style>text{font:11px system-ui,sans-serif;fill:#243044}.muted{fill:#68778b}.axis{stroke:#9aa9ba}.grid{stroke:#e4e9ef}.divider{stroke:#d3dbe5}</style>',
        '<text x="20" y="22" font-weight="700">方向 · 因子</text>',
        '<text x="280" y="22" class="muted" text-anchor="middle">负均值</text>',
        '<text x="400" y="22" class="muted" text-anchor="middle">0%</text>',
        '<text x="520" y="22" class="muted" text-anchor="middle">正均值</text>',
        '<text x="555" y="22" font-weight="700">各组平均净收益百分比</text>',
        f'<line class="axis" x1="{axis_x}" x2="{axis_x}" y1="34" y2="{axis_bottom}"/>',
        f'<line class="grid" x1="{axis_x-half_width}" x2="{axis_x-half_width}" y1="34" y2="{axis_bottom}"/>',
        f'<line class="grid" x1="{axis_x+half_width}" x2="{axis_x+half_width}" y1="34" y2="{axis_bottom}"/>',
    ]
    previous_side = None
    for i, (side, factor, points) in enumerate(rows):
        y = top + i * row_height
        if previous_side is not None and side != previous_side:
            parts.append(f'<line class="divider" x1="12" x2="888" y1="{y-5}" y2="{y-5}"/>')
        previous_side = side
        parts.append(f'<text x="20" y="{y+4}"><tspan font-weight="700">{side}</tspan><tspan> · {html.escape(factor)}</tspan></text>')
        summaries = []
        y_offsets = (0, -4, 4)
        for j, group in enumerate(points):
            m = group["metrics"]
            mean = m["mean_net"] or 0.0
            label = group["label"].replace("state=", "状态 ")
            x = axis_x + mean * scale
            cy = y + y_offsets[min(j, 2)]
            title = (f'{label}, n={m["signals"]}, 胜率={100*m["win_rate"]:.1f}%, '
                     f'PF={m["profit_factor"] if m["profit_factor"] is not None else "n/a"}, 平均净收益={100*mean:+.2f}%')
            parts.append(f'<circle cx="{x:.1f}" cy="{cy:.1f}" r="3.8" fill="{colors[min(j, 2)]}"><title>{html.escape(title)}</title></circle>')
            summaries.append(f'{html.escape(label)} {100*mean:+.2f}%')
        parts.append(f'<text x="555" y="{y+4}">{" · ".join(summaries)}</text>')
    parts.append("</svg>")
    legend = "".join(
        f'<span><i style="background:{color}"></i>{label}</span>'
        for color, label in zip(colors, ("第1组", "第2组", "第3组"), strict=True)
    )
    return """<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>OKX 衍生品因子诊断</title><style>body{font:14px system-ui,sans-serif;color:#172033;margin:20px}h1{font-size:22px}p{color:#526174;max-width:860px;line-height:1.55}.legend{display:flex;gap:16px;margin:8px 0 12px;color:#526174}.legend span{display:flex;align-items:center;gap:5px}.legend i{display:inline-block;width:9px;height:9px;border-radius:50%}.panel{overflow-x:auto}svg{display:block;width:100%;height:auto}</style>
<h1>衍生品因子固定分组诊断</h1><p>点表示该组平均净收益，悬停可查看样本数、胜率和盈亏因子。因子只在自身可用样本内按方向分组。该历史统计未校正多重比较，不构成过滤规则验收。收益扣手续费与模拟滑点，未扣资金费。</p><div class="legend">""" + legend + "</div><div class=\"panel\">" + "".join(parts) + "</div></html>"


def run(args):
    if args.output.exists():
        raise FileExistsError(f"Refusing to overwrite existing output {args.output}")
    args.output.mkdir(parents=True)
    inputs = {"market": args.market, "opportunities": args.opportunities,
              "oi_daily": args.oi_daily, "oi_4h": args.oi_4h, "taker_4h": args.taker_4h}
    market = pd.read_feather(args.market)
    daily = load_source(args.oi_daily, columns=(("oi_btc", "oi_btc"),))
    oi4 = load_source(args.oi_4h, columns=(("oi_btc", "oi_btc"),))
    taker4 = load_source(args.taker_4h,
                         columns=(("buy_vol_btc", "taker_buy_btc"), ("sell_vol_btc", "taker_sell_btc")),
                         quality_column="vol_rel_diff")

    daily_features = build_factor_table(market, oi=daily, oi_interval="1D", oi_max_age="30h",
                                        percentile_min_observations=20)
    high_features = build_factor_table(market, oi=oi4, taker=taker4, oi_interval="4h",
                                       taker_interval="4h", oi_max_age="8h", taker_max_age="8h",
                                       percentile_min_observations=135)
    factor = daily_features[["decision_time", "ohlcv_vol_compression_24h_vs_30d",
                             "ohlcv_efficiency_24h", "ohlcv_close_location_4h",
                             "oi_btc", "oi_status", "oi_observation_time", "oi_available_time",
                             "oi_age_hours", "oi_change_24h", "oi_percentile_30d"]].merge(
        high_features[["decision_time", "oi_change_4h", "oi_change_24h", "oi_percentile_30d",
                       "oi_status", "oi_observation_time", "oi_available_time", "oi_age_hours",
                       "taker_imbalance_4h", "taker_imbalance_24h", "taker_cvd_change_btc_4h",
                       "taker_cvd_change_btc_24h", "price_taker_disagreement_24h",
                       "taker_status", "taker_4h_status", "taker_24h_status"]],
        on="decision_time", how="left", validate="one_to_one", suffixes=("_daily", "_4h"))

    opportunities = pd.read_csv(args.opportunities, low_memory=False)
    candidates = opportunities.loc[
        opportunities.policy.eq("hard_stop_ma48") & opportunities.is_rule.astype(bool)
        & opportunities.is_validation_candidate.astype(bool) & opportunities.period.eq("validation")
    ].copy()
    candidates["decision_time"] = pd.to_datetime(candidates.decision_time, utc=True)
    candidates["quarter"] = candidates.decision_time.dt.strftime("%Y") + "Q" + candidates.decision_time.dt.quarter.astype(str)
    factor["decision_time"] = pd.to_datetime(factor.decision_time, utc=True)
    merged = candidates.merge(factor, on="decision_time", how="left", validate="many_to_one", suffixes=("", "_factor"))
    report = {
        "study": "MA144 hard_stop_ma48 derivative-factor diagnostic",
        "status": "exploratory; retrospective data not historical point-in-time verified",
        "frozen_candidate_policy": "price_ma144 and hard_stop_ma48, same candidate decisions and actual exits as the existing rule baseline",
        "costs": "two-sided 5bp taker fee and 2bp adverse simulated slippage included; funding excluded",
        "availability_assumption": "Retrospective observations are assumed available one hour after bucket close. This is an explicit sensitivity assumption, not verified historical publication time.",
        "factor_tertiles": "Direction-specific tertiles within each factor's nonmissing candidate subset, descriptive only, no threshold or model search.",
        "candidate_inventory": {}, "source_coverage": {}, "groups": {}, "cases": [],
        "model": {"trained": False, "reason": "Contract-level 4h data begins in 2026-04, and the available MA144 candidates are too few for an extra model. Daily OI is retrospective and its publication time is unverified."},
        "inputs": {key: {"path": str(path), "sha256": sha256(path), "bytes": path.stat().st_size}
                   for key, path in inputs.items()},
    }
    factor_names = ("oi_change_24h_daily", "oi_percentile_30d_daily", "oi_change_4h",
                    "oi_change_24h_4h", "oi_percentile_30d_4h",
                    "taker_imbalance_4h", "taker_imbalance_24h",
                    "taker_cvd_change_btc_4h", "taker_cvd_change_btc_24h",
                    "price_taker_disagreement_24h", "ohlcv_vol_compression_24h_vs_30d",
                    "ohlcv_efficiency_24h", "ohlcv_close_location_4h")
    for side, rows in merged.groupby("side", sort=True):
        report["candidate_inventory"][side] = {
            "validation_candidates": len(rows),
            "available_daily_oi_24h": int(rows.oi_change_24h_daily.notna().sum()),
            "available_daily_oi_30d_percentile": int(rows.oi_percentile_30d_daily.notna().sum()),
            "available_4h_oi_change_4h": int(rows.oi_change_4h.notna().sum()),
            "available_4h_oi_change_24h": int(rows.oi_change_24h_4h.notna().sum()),
            "available_4h_taker_imbalance_24h": int(rows.taker_imbalance_24h.notna().sum()),
        }
        report["groups"][side] = {
            "all_validation_rule_candidates": {
                "metrics": metrics(rows),
                "block_interval": block_interval(rows, SEED + (0 if side == "B" else 1), candidates.quarter.unique()),
            }
        }
        for name in factor_names:
            groups = factor_groups(rows, name)
            if groups:
                finite = rows.loc[pd.to_numeric(rows[name], errors="coerce").notna()]
                report["groups"][side][name] = {
                    "available_support": metrics(finite), "tertiles": groups,
                    "spearman_rho": float(finite[name].corr(finite.exit_net_return, method="spearman")) if len(finite) >= 3 else None,
                    "interpretation": "Exploratory conditional association only. Tertile boundaries are descriptive and are not deployed thresholds.",
                }
        cases = rows.loc[rows.oi_change_4h.notna() | rows.taker_imbalance_24h.notna()].sort_values("decision_time")
        for _, row in cases.iterrows():
            report["cases"].append({
                "side": side, "decision_time": row.decision_time, "status": row.status,
                "exit_reason": row.exit_reason, "net_return": row.exit_net_return, "r_return": row.r_return,
                "oi_change_4h": row.oi_change_4h, "oi_change_24h": row.oi_change_24h_4h,
                "taker_imbalance_4h": row.taker_imbalance_4h,
                "taker_imbalance_24h": row.taker_imbalance_24h,
                "price_taker_disagreement_24h": row.price_taker_disagreement_24h,
            })
    report["source_coverage"] = {
        "oi_daily": {"rows": len(daily), "start": daily.observation_time.min(), "end": daily.observation_time.max()},
        "oi_4h": {"rows": len(oi4), "start": oi4.observation_time.min(), "end": oi4.observation_time.max()},
        "taker_4h": {"rows": len(taker4), "start": taker4.observation_time.min(), "end": taker4.observation_time.max(),
                     "crosscheck_gt_1pct_rows": int(taker4.quality_status.ne("ok").sum()),
                     "those_buckets_excluded_from_flow_windows": True},
        "note": "OKX public REST lacks historical published_at. These values were retrieved on 2026-12-21.",
    }
    merged.to_csv(args.output / "candidate-factors.csv", index=False, float_format="%.10g")
    pd.DataFrame(report["cases"]).to_csv(args.output / "contract-4h-case-catalog.csv", index=False, float_format="%.10g")
    (args.output / "statistics.json").write_text(json.dumps(json_safe(report), ensure_ascii=False, indent=2, default=str, allow_nan=False) + "\n", encoding="utf-8")
    (args.output / "chart.html").write_text(make_chart(report["groups"]), encoding="utf-8")
    manifest = {
        "schema_version": "1.0", "generated_utc": pd.Timestamp.now(tz="UTC"),
        "script_sha256": sha256(Path(__file__)),
        "feature_module_sha256": sha256(ROOT / "engine/btc_select/derivative_features.py"),
        "test_sha256": sha256(ROOT / "engine/tests/test_derivative_features.py"),
        "outputs": {p.name: {"bytes": p.stat().st_size, "sha256": sha256(p)}
                    for p in sorted(args.output.iterdir()) if p.is_file()},
    }
    (args.output / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
    print(f"Wrote factor diagnostic to {args.output}")
    print(json.dumps(report["candidate_inventory"], ensure_ascii=False, indent=2, default=str))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--market", type=Path, required=True)
    parser.add_argument("--opportunities", type=Path, required=True)
    parser.add_argument("--oi-daily", type=Path, required=True)
    parser.add_argument("--oi-4h", type=Path, required=True)
    parser.add_argument("--taker-4h", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
