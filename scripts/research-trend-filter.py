"""Screen causal MACD/B2 events as TrendState filters without retraining models."""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd

ENGINE = Path(__file__).resolve().parents[1] / "engine"
sys.path.insert(0, str(ENGINE))
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

from btc_select.ml.validation import to_json_safe  # noqa: E402
from btc_select_studies.trend_state.data import isolated, load_research, sha256  # noqa: E402
from btc_select_studies.trend_state.event_filters import (  # noqa: E402
    b2_events,
    directional_events,
    gate_long_entries,
    gate_long_exits,
    gate_short_entries,
    macd_events,
)
from btc_select_studies.trend_state.features import features, labels  # noqa: E402
from btc_select_studies.trend_state.replay import (  # noqa: E402
    drawdown,
    growth,
    open_returns,
    quarters,
    replay,
)
from btc_select_studies.trend_state.replay import matched  # noqa: E402
from btc_select_studies.trend_state.validation import outer_index  # noqa: E402


EVENTS = (
    "macd_reversal_long",
    "b2",
    "b2_or_macd",
    "b2_sell",
    "macd_yang_long",
    "macd_sell_short",
)
BASE_POLICIES = ("E0", "E3_24h", "E5H_24h", "E3_48h", "E5H_48h")
DIRECTION_SIGN = {"macd_sell_short": -1}


def write_json(path: Path, value) -> None:
    path.write_text(
        json.dumps(to_json_safe(value), indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8"
    )


def valid_metrics(
    mask: pd.Series, y24: pd.DataFrame, y48: pd.DataFrame, next_open: pd.Series, direction: int = 1
) -> dict:
    chosen = mask.astype(bool)
    if not chosen.any():
        return {"n": 0}

    def one(target: pd.DataFrame) -> dict:
        rows = target.loc[chosen & target["return"].notna()]
        returns = rows["return"] * direction
        return {
            "n": len(rows),
            "mean_return": returns.mean(),
            "median_return": returns.median(),
            "positive_rate": (returns > 0).mean(),
            "up_rate": (rows["class"] == 2).mean(),
            "flat_rate": (rows["class"] == 1).mean(),
            "down_rate": (rows["class"] == 0).mean(),
        }

    selected_next = next_open.loc[chosen] * direction
    q = quarters(selected_next.index)
    means = selected_next.groupby(q).mean()
    return {
        "n": int(chosen.sum()),
        "direction": "short" if direction < 0 else "long",
        "event_rate": float(chosen.mean()),
        "next_open_mean": selected_next.mean(),
        "next_open_positive_rate": (selected_next > 0).mean(),
        "next_open_quarter_mean": means.to_dict(),
        "next_open_positive_quarters": int((means > 0).sum()),
        "return_24h": one(y24),
        "return_48h": one(y48),
    }


def matched_event(mask: pd.Series, returns: pd.Series, *, seed: int = 42, samples: int = 4000) -> dict:
    """Select the same number of rows per quarter as a conditional random baseline.

    The observed event mean weights quarters by their event counts. The random
    control must use those same counts. Weighting random quarter means by the
    number of available market bars would answer a different question and can
    materially bias sparse event comparisons.
    """
    mask = mask.astype(bool)
    groups = quarters(returns.index)
    rng = np.random.default_rng(seed)
    by_quarter = []
    observed = []
    for quarter in np.unique(groups):
        qmask = groups == quarter
        finite = np.isfinite(returns.to_numpy(float))
        available = np.flatnonzero(qmask)
        available = available[finite[available]]
        selected = np.flatnonzero(qmask & mask.to_numpy() & finite)
        if not len(selected):
            continue
        observed.extend(returns.iloc[selected].to_numpy(float))
        draws = np.empty(samples)
        for i in range(samples):
            draws[i] = returns.iloc[rng.choice(available, size=len(selected), replace=False)].mean()
        by_quarter.append((quarter, draws))
    if not observed:
        return {"samples": samples, "n": 0}
    random_means = np.array([draws for _, draws in by_quarter], dtype=float)
    random_means = np.average(
        random_means,
        axis=0,
        weights=[int((groups == q).astype(bool).dot(mask.to_numpy())) for q, _ in by_quarter],
    )
    observed_mean = float(np.mean(observed))
    return {
        "samples": samples,
        "n": len(observed),
        "observed_mean": observed_mean,
        "random_mean": float(random_means.mean()),
        "excess_bp": float((observed_mean - random_means.mean()) * 1e4),
        "excess_ci95_bp": [float(x) for x in np.quantile((observed_mean - random_means) * 1e4, [0.025, 0.975])],
    }


def path_stats(path: pd.DataFrame) -> dict:
    random = matched(path, count=4000, seed=42)
    return {
        "gross": growth(path.gross),
        "net": growth(path.net),
        "max_dd": drawdown(path.net),
        "alerts": int(path.alert.sum()),
        "long_entries": int((path.alert & path.state.eq(1)).sum()),
        "short_entries": int((path.alert & path.state.eq(-1)).sum()),
        "flat_fraction": float(path.state.eq(0).mean()),
        "turnover": float(path.units.sum()),
        "random_net": random["mean_net"],
        "random_net_range95": random["net_range95"],
        "random_excess": random["excess"],
        "mean_excess_bp": random["mean_excess_bp"],
        "paired_ci95_bp": random["paired_ci95_bp"],
    }


def fmt_pct(value) -> str:
    return "n/a" if value is None else f"{float(value):+.2%}"


def fmt_bp(value) -> str:
    return "n/a" if value is None else f"{float(value):+.1f}"


def write_report(path: Path, manifest: dict, summary: dict, gates: dict, baseline_run: Path | None) -> None:
    lines = [
        "# TrendState 4H 事件筛选诊断",
        "",
        "**研究性质：离线探索性筛选，不读取封存区间，不训练新模型，不接入桌面。**",
        "",
        "## 范围和口径",
        "",
        f"- 合约：`{manifest['symbol']}`，决策时点 `{manifest['decision_start']}` 至 `{manifest['decision_end_exclusive']}`，共 `{manifest['steps']}` 根连续 4h 区间。",
        f"- 研究数据封存边界：`{manifest['input']['sealed_start']}`。输入 SHA-256：`{manifest['input']['sha256']}`。",
        "- 执行：下一根 4h 开盘，1x 名义仓位，单边手续费 0.05% 加逆向滑点 0.02%，切换成本 0.07%，不含资金费。",
        "- 事件条件只使用决策时已收盘的 4h 数据。事件收益诊断允许 24h/48h 标签重叠，事件数不能视为独立样本。",
        "- MACD 事件复用 `engine/btc_select/strategies/macd_deep_reversal.py`。B2 和卖出事件复用 `examples/indicators/crypto-adapted-b2-signals.json` 默认值。",
        "- 方向组合为 `macd_reversal_long AND yang_engulf` 做多，以及 `macd_hist_down_context AND b2_sell` 做空。单独 B2 做多不作为后续候选。",
        f"- 基线状态文件：`{baseline_run or '未提供'}`。事件门控只改入场或退出，不重训、不重新选择阈值。",
        "",
        "## 事件条件收益和匹配随机基准",
        "",
        "|事件|方向|样本|占比|下一开盘均值|24h 方向收益均值|48h 方向收益均值|24h 匹配超额 bp|95% 区间 bp|",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, item in summary.items():
        metrics = item["metrics"]
        r24 = metrics.get("return_24h", {})
        r48 = metrics.get("return_48h", {})
        match = item["matched_return_24h"]
        ci = match.get("excess_ci95_bp", [None, None])
        lines.append(
            f"|{name}|{metrics.get('direction', 'long')}|{metrics.get('n', 0)}|{fmt_pct(metrics.get('event_rate'))}|"
            f"{fmt_pct(metrics.get('next_open_mean'))}|{fmt_pct(r24.get('mean_return'))}|"
            f"{fmt_pct(r48.get('mean_return'))}|{fmt_bp(match.get('excess_bp'))}|"
            f"[{fmt_bp(ci[0])}, {fmt_bp(ci[1])}]|"
        )
    lines += [
        "",
        "事件条件的均值可以为正，但所有 95% 区间都跨零。下一开盘均值是执行相关诊断，不能用收盘标签均值替代。",
        "",
        "## 状态门控回放",
        "",
        "`entry_gate` 要求新的 UP 入场必须有事件。已有 UP 保持不变，DOWN 在未确认的 UP 反转处先回到 FLAT。`b2_sell_exit` 只把已有 UP 平为 FLAT，不打开空头。每个路径的随机基准匹配方向、季度内持有段长度和换手结构。",
        "",
        "|基础策略|门控|费后净值|随机净值均值|相对随机 bp|95% 区间 bp|最大回撤|提醒|UP 入场|DOWN 入场|空仓占比|",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for policy, variants in gates.items():
        for variant, result in variants.items():
            if variant == "base":
                label = "base"
            elif variant == "b2_sell_exit":
                label = "b2_sell_exit"
            elif variant.endswith("_entry_gate"):
                label = variant
            else:
                label = f"{variant}_entry_gate"
            ci = result.get("paired_ci95_bp", [None, None])
            lines.append(
                f"|{policy}|{label}|{fmt_pct(result.get('net'))}|{fmt_pct(result.get('random_net'))}|"
                f"{fmt_bp(result.get('mean_excess_bp'))}|[{fmt_bp(ci[0])}, {fmt_bp(ci[1])}]|"
                f"{fmt_pct(result.get('max_dd'))}|{result.get('alerts', 0)}|{result.get('long_entries', 0)}|"
                f"{result.get('short_entries', 0)}|{fmt_pct(result.get('flat_fraction'))}|"
            )
    lines += [
        "",
        "## 结论",
        "",
        "1. MACD 深反转、阳包阴和卖出事件都很稀疏。条件均值即使略偏正，也必须以匹配随机基准和方向独立结果解释。",
        "2. 单独 B2 做多沿用既有否定性复盘，不作为后续候选。当前报告只把它保留为历史对照，并额外检查 MACD 与阳包阴的方向组合。",
        "3. 做多组合和做空组合分别门控，避免把一个方向的事件误用于另一个方向。当前做多组合样本少且均值偏弱。做空门控的净值改善主要来自减少原模型空头入场，不能等同于做空事件已经被验证。",
        "4. 只有方向组合在共同滚动折、随机基准、去极端收益和多空分拆中都稳定时，才考虑将其作为采样变量。下一步不再优化 B2 单独参数。",
        "",
        "## 复现",
        "",
        "```bash",
        "engine/.venv/bin/python scripts/research-trend-filter.py \\",
        "  --input /home/Tiger/.local/share/btc-select-research/claude-deepseek-skill-practice-20261222/stage1/input \\",
        "  --symbol BTC-USDT-SWAP \\",
        "  --baseline-run research/trendstate-final-repeat-20261223 \\",
        "  --output docs/research/trendfilter-4h-20261223",
        "```",
        "",
        "脚本会拒绝覆盖已有输出目录。研究目录位于 `docs/research/`，仅本地归档，不随仓库分发。",
    ]
    (path / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def run(args: argparse.Namespace) -> None:
    output = isolated(args.output)
    if output.exists():
        raise FileExistsError(f"Refusing to replace existing output: {output}")
    raw, input_meta = load_research(isolated(args.input))
    x = features(raw, input_meta["sealed_start"])
    index = outer_index(x, input_meta["sealed_start"])
    y24, y48 = labels(raw, x, 24).loc[index], labels(raw, x, 48).loc[index]
    next_open = open_returns(raw, index)
    b2 = b2_events(raw, index)
    macd = macd_events(raw, args.symbol, index)
    directional = directional_events(raw, args.symbol, index)
    events = pd.DataFrame(index=index)
    events["macd_reversal_long"] = macd["macd_reversal_long"]
    events["macd_down_context"] = macd["macd_down_context"]
    events["b2"] = b2["b2"]
    events["b2_raw"] = b2["raw_b2"]
    events["b2_sell"] = b2["b2_sell"]
    events["b2_or_macd"] = events.b2 | events.macd_reversal_long
    events["return_24h"] = y24["return"]
    events["return_48h"] = y48["return"]
    events["next_open"] = next_open
    events["class_24h"] = y24["class"]
    events["class_48h"] = y48["class"]
    events["macd_yang_long"] = directional["macd_yang_long"]
    events["macd_sell_short"] = directional["macd_sell_short"]

    summary = {}
    for event in EVENTS:
        direction = DIRECTION_SIGN.get(event, 1)
        signed_24 = y24["return"] * direction
        signed_48 = y48["return"] * direction
        summary[event] = {
            "condition": event,
            "metrics": valid_metrics(events[event], y24, y48, next_open, direction),
            "matched_next_open": matched_event(events[event], next_open),
            "matched_return_24h": matched_event(events[event], signed_24),
            "matched_return_48h": matched_event(events[event], signed_48),
        }

    gates = {}
    baseline = None
    if args.baseline_run:
        baseline = pd.read_csv(Path(args.baseline_run) / "states.csv", index_col=0, parse_dates=True)
        baseline.index = pd.DatetimeIndex(baseline.index)
        if not baseline.index.equals(index):
            raise ValueError("Baseline states do not use the current outer decision index")
        for policy in BASE_POLICIES:
            if policy not in baseline:
                continue
            base = baseline[policy].astype("int8")
            gates[policy] = {"base": path_stats(replay(next_open, base))}
            for event in ("macd_reversal_long", "b2", "b2_or_macd"):
                gated = gate_long_entries(base, events[event])
                gates[policy][event] = path_stats(replay(next_open, gated))
            gates[policy]["b2_sell_exit"] = path_stats(replay(next_open, gate_long_exits(base, events["b2_sell"])))
            long_gated = gate_long_entries(base, events["macd_yang_long"])
            short_gated = gate_short_entries(base, events["macd_sell_short"])
            both_gated = gate_short_entries(long_gated, events["macd_sell_short"])
            gates[policy]["macd_yang_long_entry_gate"] = path_stats(replay(next_open, long_gated))
            gates[policy]["macd_sell_short_entry_gate"] = path_stats(replay(next_open, short_gated))
            gates[policy]["macd_directional_both_entry_gate"] = path_stats(replay(next_open, both_gated))

    output.mkdir(parents=True)
    manifest = {
        "symbol": args.symbol,
        "scope": "research_only_event_screen",
        "input": input_meta,
        "decision_start": index[0],
        "decision_end_exclusive": index[-1] + pd.Timedelta(hours=4),
        "steps": len(index),
        "events": EVENTS,
        "b2_formula": "crypto-adapted-b2-signals.json defaults",
        "macd_source": "engine/btc_select/strategies/macd_deep_reversal.py",
        "directional_combinations": {
            "long": "macd_reversal_long AND yang_engulf",
            "short": "macd_hist_down_context AND b2_sell",
        },
        "fee_slippage": 0.0007,
        "seed": 42,
        "python": platform.python_version(),
        "packages": {p: version(p) for p in ("numpy", "pandas", "ta-lib", "freqtrade")},
        "source_hashes": {
            "research-trend-filter.py": sha256(Path(__file__).resolve()),
            "event_filters.py": sha256(Path(__file__).resolve().parents[1] / "engine/btc_select_studies/trend_state/event_filters.py"),
            "macd_deep_reversal.py": sha256(Path(__file__).resolve().parents[1] / "engine/btc_select/strategies/macd_deep_reversal.py"),
            "b2_json": sha256(Path(__file__).resolve().parents[1] / "examples/indicators/crypto-adapted-b2-signals.json"),
            "input": input_meta["sha256"],
        },
    }
    write_json(output / "manifest.json", manifest)
    events.to_csv(output / "events.csv")
    write_json(output / "event_summary.json", summary)
    write_json(output / "gate_summary.json", gates)
    write_report(output, manifest, summary, gates, args.baseline_run)
    write_json(output / "checksums.json", {p.name: sha256(p) for p in sorted(output.iterdir())})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--symbol", required=True)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--baseline-run", type=Path)
    run(parser.parse_args())
