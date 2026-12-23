"""Compare causal TrendState training-row sampling schemes on the 24h model."""

from __future__ import annotations

import argparse
import json
import os
import sys
from importlib.metadata import version
from pathlib import Path

import pandas as pd

ENGINE = Path(__file__).resolve().parents[1] / "engine"
sys.path.insert(0, str(ENGINE))
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

from btc_select.ml.validation import to_json_safe  # noqa: E402
from btc_select_studies.trend_state import data, features, metrics, replay, validation  # noqa: E402
from btc_select_studies.trend_state.event_filters import b2_events, macd_events  # noqa: E402
from btc_select_studies.trend_state.sampling import MODES, causal_event_frame  # noqa: E402


POLICIES = ("E2_24h", "E3_24h", "E4_24h", "E5H_24h")


def write_json(path: Path, value) -> None:
    path.write_text(
        json.dumps(to_json_safe(value), indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8"
    )


def source_hashes() -> dict[str, str]:
    root = Path(__file__).resolve().parents[1]
    files = [
        Path(__file__).resolve(),
        root / "engine/btc_select_studies/trend_state/data.py",
        root / "engine/btc_select_studies/trend_state/event_filters.py",
        root / "engine/btc_select_studies/trend_state/features.py",
        root / "engine/btc_select_studies/trend_state/metrics.py",
        root / "engine/btc_select_studies/trend_state/policy.py",
        root / "engine/btc_select_studies/trend_state/replay.py",
        root / "engine/btc_select_studies/trend_state/sampling.py",
        root / "engine/btc_select_studies/trend_state/training.py",
        root / "engine/btc_select_studies/trend_state/validation.py",
        root / "engine/btc_select_studies/trend_state/prediction_metrics.py",
        root / "engine/btc_select/strategies/macd_deep_reversal.py",
        root / "examples/indicators/crypto-adapted-b2-signals.json",
    ]
    return {path.relative_to(root).as_posix(): data.sha256(path) for path in sorted(files)}


def pct(value) -> str:
    return "n/a" if value is None else f"{float(value):+.2%}"


def number(value) -> str:
    return "n/a" if value is None else f"{float(value):+.4f}"


def fold_sampling_summary(folds: list[dict], policy: str) -> dict:
    rows = []
    for fold in folds:
        for item in fold["models"][24]["fits"]:
            rows.append(item["sampling"])
    if not rows:
        return {"fits": 0}
    return {
        "fits": len(rows),
        "full_rows": int(sum(row["full_rows"] for row in rows)),
        "selected_rows": int(sum(row["selected_rows"] for row in rows)),
        "mean_selected_fraction": float(
            sum(row["selected_rows"] for row in rows) / sum(row["full_rows"] for row in rows)
        ),
        "event_rows": int(sum(row["event_rows"] for row in rows)),
        "mode": rows[0]["mode"],
        "policy": policy,
    }


def write_report(path: Path, manifest: dict, summaries: dict, event_counts: dict[str, int]) -> None:
    lines = [
        "# TrendState 4H 训练样本采样消融",
        "",
        "**研究性质：离线探索性消融，不读取封存区间，不修改桌面训练流程。**",
        "",
        "## 研究设计",
        "",
        f"- 合约：`{manifest['symbol']}`，外层决策区间共 `{manifest['steps']}` 根连续 4h 区间，封存边界 `{manifest['input']['sealed_start']}`。",
        "- 只比较 24h 三分类模型和固定决策层。所有方案使用相同 53 个因果特征、ATR 归一化标签、浅层 XGBoost 参数、温度校准、滚动折、阈值选择和下一根开盘回放。",
        "- 只有拟合样本被稀疏化。校准样本、外层预测时点和实际收益结算保持全量。标签最终结算时间仍需早于拟合或校准边界。",
        f"- S0 全量。S1 每 6 根取一根。S2 使用与 S1 等量的固定种子随机样本。S3 优先 CUSUM 事件并补齐到 S1 样本数。S4 优先 `{manifest['structure_source']}` 结构事件并补齐到 S1 样本数。S5 保留全量并将结构或 CUSUM 事件权重设为 4。",
        f"- 结构事件数：`{event_counts.get('structure', 0)}`，CUSUM 事件数：`{event_counts.get('cusum', 0)}`，并集：`{event_counts.get('structure_or_cusum', 0)}`。",
        "- 所有采样事件只由当前及过去的价格、ATR、MACD/B2 条件计算。事件样本不被当作独立观测。",
        "",
        "## 结果",
        "",
        "|采样|策略|费后净值|随机超额 bp|95% 区间 bp|多头|空头|去前三盈利段|盈利季度|最大回撤|提醒|24h Log Loss|24h Rank IC|训练样本占比|",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for mode, item in summaries.items():
        prediction = item["prediction"]
        for policy, result in item["policies"].items():
            cls = prediction["classification"]
            score = prediction["class_score"]
            sampling = item["sampling"][policy]
            match = result["matched"]
            ci = match["paired_ci95_bp"]
            lines.append(
                f"|{mode}|{policy}|{pct(result.get('net'))}|{number(match.get('mean_excess_bp'))}|"
                f"[{number(ci[0])}, {number(ci[1])}]|{pct(result['sides']['B'].get('net'))}|"
                f"{pct(result['sides']['S'].get('net'))}|{pct(result.get('without_top3'))}|"
                f"{result.get('positive_quarters', 0)}/9|{pct(result.get('max_dd'))}|{result.get('alerts', 0)}|"
                f"{number(cls.get('p', {}).get('log_loss'))}|{number(score.get('rank_ic'))}|"
                f"{pct(sampling.get('mean_selected_fraction'))}|"
            )
    lines += [
        "",
        "## 判读规则",
        "",
        "- 先看 S1 与 S2 是否同向。若二者相近，说明变化更可能来自减少样本量，而不是时间间隔本身。",
        "- 再看 S3/S4 是否同时改善预测排序和费后状态回放。事件样本占比和各类别覆盖必须一起报告。",
        "- S5 只在固定事件权重下作为单一对照，不搜索权重。若只改善一个季度或依赖少数行情，不进入下一阶段。",
        "- 任何方案都不能只凭累计收益选择。需要同时检查 Log Loss、Brier、Rank IC、最大回撤、多空方向、空仓季度和匹配随机基准。",
        "- 本次输出中若某个采样方案出现正累计收益，仍必须查看随机超额区间和去前三盈利段结果。该消融包含六个预先约定的方案，不能把最高值当作无偏估计。",
        "",
        "## 复现",
        "",
        "```bash",
        "engine/.venv/bin/python scripts/research-trend-sampling.py \\",
        "  --input /home/Tiger/.local/share/btc-select-research/claude-deepseek-skill-practice-20261222/stage1/input \\",
        "  --symbol BTC-USDT-SWAP \\",
        f"  --structure-source {manifest['structure_source']} \\",
        "  --output docs/research/trendsampling-4h-20261223",
        "```",
        "",
        "本报告只使用研究期数据，输出目录位于 `docs/research/`，不会登记或启用模型。",
    ]
    (path / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def run(args: argparse.Namespace) -> None:
    output = data.isolated(args.output)
    if output.exists():
        raise FileExistsError(f"Refusing to replace existing output: {output}")
    if not args.symbol.endswith("-USDT-SWAP"):
        raise ValueError("Expected a single OKX USDT swap symbol")
    raw, input_meta = data.load_research(data.isolated(args.input))
    boundary = input_meta["sealed_start"]
    x = features.features(raw, boundary)
    index = validation.outer_index(x, boundary)
    market = replay.open_returns(raw, index)

    b2 = b2_events(raw, x.index)
    macd = macd_events(raw, args.symbol, x.index)
    directional = pd.DataFrame(
        {
            "macd_yang_long": macd["macd_reversal_long"] & b2["yang_engulf"],
            "macd_sell_short": macd["macd_hist_down_context"] & b2["b2_sell"],
        },
        index=x.index,
    )
    if args.structure_source == "macd":
        structure = macd["macd_reversal_long"]
    elif args.structure_source == "b2":
        structure = b2["b2"]
    elif args.structure_source == "directional":
        structure = directional.any(axis=1)
    else:
        structure = b2["b2"] | macd["macd_reversal_long"]
    events = causal_event_frame(x, structure)
    event_counts = {name: int(events.loc[index, name].sum()) for name in events.columns}
    event_counts.update({name: int(directional.loc[index, name].sum()) for name in directional.columns})

    manifest = {
        "symbol": args.symbol,
        "scope": "research_only_sampling_ablation",
        "input": input_meta,
        "decision_start": index[0],
        "decision_end_exclusive": index[-1] + pd.Timedelta(hours=4),
        "steps": len(index),
        "horizons": [24],
        "modes": MODES,
        "policies": POLICIES,
        "structure_source": args.structure_source,
        "seed": 42,
        "event_weight": 4.0,
        "packages": {name: version(name) for name in ("numpy", "pandas", "ta-lib", "xgboost-cpu", "freqtrade")},
        "source_hashes": source_hashes(),
    }

    summaries = {}
    all_folds = {}
    output.mkdir(parents=True)
    events.loc[index].to_csv(output / "events.csv")
    for mode in MODES:
        states, forecasts, folds = validation.walk_forward(
            raw,
            x,
            boundary,
            horizons=(24,),
            sampling_mode=mode,
            sampling_events=events,
            sampling_seed=42,
        )
        all_folds[mode] = folds
        prediction = forecasts[24]
        prediction.to_csv(output / f"forecast-{mode}.csv")
        prediction_stats = __import__(
            "btc_select_studies.trend_state.prediction_metrics", fromlist=["prediction_summary"]
        ).prediction_summary(prediction, market, 24)
        policies, policy_states = {}, {}
        for policy in POLICIES:
            state = states[policy]
            path = replay.replay(market, state)
            result, _ = metrics.decision_summary(
                path, x.loc[index, "%-atr_pct_4h"], pd.Series(dtype=float), draws=512
            )
            policies[policy] = result
            policy_states[policy] = state
        sampling = {policy: fold_sampling_summary(folds, policy) for policy in POLICIES}
        summaries[mode] = {
            "prediction": prediction_stats,
            "policies": policies,
            "sampling": sampling,
        }
        pd.DataFrame(policy_states, index=index).to_csv(output / f"states-{mode}.csv")
        print(f"{mode}: E3={policies['E3_24h']['net']:+.2%}, E5H={policies['E5H_24h']['net']:+.2%}", flush=True)

    write_json(output / "manifest.json", manifest)
    write_json(output / "event_counts.json", event_counts)
    write_json(output / "summary.json", summaries)
    write_json(output / "folds.json", all_folds)
    write_report(output, manifest, summaries, event_counts)
    write_json(output / "checksums.json", {p.name: data.sha256(p) for p in sorted(output.iterdir())})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--symbol", required=True)
    parser.add_argument("--structure-source", choices=("union", "macd", "b2", "directional"), default="union")
    parser.add_argument("--output", required=True, type=Path)
    run(parser.parse_args())
