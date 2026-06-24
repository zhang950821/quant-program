from __future__ import annotations

import json
import random
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .backtest import CostConfig, StrategyConfig, backtest_gate, summarize_fast
from .config import project_path
from .data import load_pair_klines
from .features import build_pair_features
from .formula import FEATURES, FeatureNode, Node, UnaryNode, random_formula
from .miner import evaluate_formula, sort_formula_results


def run_walk_forward(config: dict[str, Any], config_file: Path) -> tuple[pd.DataFrame, dict[str, Any], Path]:
    base_dir = config_file.parent.parent
    run_cfg = config.get("run", {})
    data_cfg = config["data"]
    feature_cfg = config.get("features", {})
    strategy_cfg = config.get("strategy", {})
    costs_cfg = config.get("costs", {})
    mining_cfg = dict(config.get("mining", {}))
    wf_cfg = config.get("walk_forward", {})
    improvement_cfg = dict(config.get("improvements", {}))

    pair = load_pair_klines(
        kline_dir=project_path(data_cfg["kline_dir"], base_dir),
        leg1=str(data_cfg["leg1"]),
        leg2=str(data_cfg["leg2"]),
        interval=str(data_cfg.get("interval", "15m")),
        start=data_cfg.get("start"),
        end=data_cfg.get("end"),
    )
    frame = build_pair_features(pair, feature_cfg)
    strategy = StrategyConfig(
        initial_capital=float(strategy_cfg.get("initial_capital", 10000.0)),
        gross_notional=float(strategy_cfg.get("gross_notional", 3000.0)),
        entry_z=float(strategy_cfg.get("entry_z", 2.0)),
        exit_z=float(strategy_cfg.get("exit_z", 0.3)),
        stop_z=float(strategy_cfg.get("stop_z", 3.5)),
        max_holding_bars=int(strategy_cfg.get("max_holding_bars", 96)),
        min_zero_cross_count=optional_float(strategy_cfg.get("min_zero_cross_count")),
        max_abs_trend_gap=optional_float(strategy_cfg.get("max_abs_trend_gap")),
        max_beta_drift=optional_float(strategy_cfg.get("max_beta_drift")),
        max_spread_vol=optional_float(strategy_cfg.get("max_spread_vol")),
    )
    costs = CostConfig(
        taker_fee_bps=float(costs_cfg.get("taker_fee_bps", 4.0)),
        slippage_bps=float(costs_cfg.get("slippage_bps", 2.0)),
        slippage_stress_bps_per_leg=float(costs_cfg.get("slippage_stress_bps_per_leg", 0.0)),
        bid_ask_spread_bps=float(costs_cfg.get("bid_ask_spread_bps", 2.0)),
    )

    folds = monthly_folds(frame, wf_cfg)
    rows: list[dict[str, Any]] = []
    all_equity: list[pd.DataFrame] = []
    all_trades: list[pd.DataFrame] = []
    cumulative_offset = 0.0
    rng = random.Random(int(mining_cfg.get("seed", 7)))
    for fold_id, (test_start, test_end) in enumerate(folds, start=1):
        historical = frame.loc[: test_start - pd.Timedelta(nanoseconds=1)]
        test = frame.loc[test_start:test_end - pd.Timedelta(nanoseconds=1)]
        if historical.empty or test.empty:
            continue
        train, validation = split_history(historical, float(mining_cfg.get("validation_ratio", 0.25)))
        if len(train) < int(wf_cfg.get("min_train_bars", 800)) or len(validation) < int(wf_cfg.get("min_validation_bars", 200)):
            continue

        candidates = candidate_nodes(rng, mining_cfg)
        result_rows = []
        node_by_expr: dict[str, Node] = {}
        for node in candidates:
            result = evaluate_formula(
                node=node,
                train=train,
                validation=validation,
                test=test,
                strategy=strategy,
                costs=costs,
                gate_quantiles=gate_quantiles(mining_cfg),
                min_train_trades=int(strategy_cfg.get("min_train_trades", 8)),
                score_config=dict(mining_cfg.get("score", {})),
            )
            if result is not None:
                node_by_expr[result.formula] = node
                result_rows.append(result.to_row())
        result_frame = pd.DataFrame(result_rows)
        baseline_metrics, _baseline_equity, _baseline_trades = backtest_gate(
            test,
            strategy=strategy,
            costs=costs,
            collect_details=False,
        )
        if result_frame.empty:
            row = base_fold_row(fold_id, test_start, test_end, train, validation, test, baseline_metrics)
            row["status"] = "no_valid_formula"
            row.update(prefixed_metrics("test", flat_metrics(strategy.initial_capital, len(test))))
            row["test_gross_notional"] = 0.0
            rows.append(row)
            add_flat_fold_equity(all_equity, test, fold_id, strategy.initial_capital, cumulative_offset)
            continue
        ranked = sort_formula_results(result_frame, mining_cfg).reset_index(drop=True)
        best = ranked.iloc[0].to_dict()
        best_node = node_by_expr[str(best["formula"])]
        validation_metrics = {
            "total_return": float(best.get("validation_total_return", 0.0)),
            "sharpe": float(best.get("validation_sharpe", 0.0)),
            "max_drawdown": float(best.get("validation_max_drawdown", 0.0)),
            "closed_trades": int(best.get("validation_closed_trades", 0)),
        }
        if validation_gate_blocks(validation_metrics, improvement_cfg.get("validation_gate")):
            test_metrics = flat_metrics(strategy.initial_capital, len(test))
            rows.append(
                {
                    **base_fold_row(fold_id, test_start, test_end, train, validation, test, baseline_metrics),
                    "status": "validation_gate_block",
                    "formula": best["formula"],
                    "complexity": int(best.get("complexity", 0)),
                    "gate_quantile": float(best["gate_quantile"]),
                    "threshold": float(best["threshold"]),
                    "validation_fitness": float(best["validation_fitness"]),
                    "validation_return": validation_metrics["total_return"],
                    "validation_sharpe": validation_metrics["sharpe"],
                    "validation_max_drawdown": validation_metrics["max_drawdown"],
                    "validation_trades": validation_metrics["closed_trades"],
                    "test_gross_notional": 0.0,
                    **prefixed_metrics("test", test_metrics),
                }
            )
            add_flat_fold_equity(all_equity, test, fold_id, strategy.initial_capital, cumulative_offset)
            continue
        test_strategy = strategy_for_fold(strategy, validation_metrics, improvement_cfg.get("dynamic_gross"))
        alpha_score = best_node.evaluate(test).replace([np.inf, -np.inf], np.nan)
        test_metrics, test_equity, test_trades = backtest_gate(
            test,
            strategy=test_strategy,
            costs=costs,
            alpha_score=alpha_score,
            alpha_threshold=float(best["threshold"]),
            collect_details=True,
        )
        rows.append(
            {
                **base_fold_row(fold_id, test_start, test_end, train, validation, test, baseline_metrics),
                "status": "ok",
                "formula": best["formula"],
                "complexity": int(best.get("complexity", 0)),
                "gate_quantile": float(best["gate_quantile"]),
                "threshold": float(best["threshold"]),
                "validation_fitness": float(best["validation_fitness"]),
                "validation_return": float(best.get("validation_total_return", 0.0)),
                "validation_sharpe": float(best.get("validation_sharpe", 0.0)),
                "validation_max_drawdown": float(best.get("validation_max_drawdown", 0.0)),
                "validation_trades": int(best.get("validation_closed_trades", 0)),
                "test_gross_notional": float(test_strategy.gross_notional),
                **prefixed_metrics("test", test_metrics),
            }
        )
        if not test_equity.empty:
            fold_equity = test_equity.copy()
            fold_equity["fold_id"] = fold_id
            fold_delta = fold_equity["equity"].astype(float) - test_strategy.initial_capital
            fold_equity["combined_equity"] = test_strategy.initial_capital + cumulative_offset + fold_delta
            cumulative_offset = float(fold_equity["combined_equity"].iloc[-1] - test_strategy.initial_capital)
            all_equity.append(fold_equity)
        if not test_trades.empty:
            fold_trades = test_trades.copy()
            fold_trades["fold_id"] = fold_id
            fold_trades["gross_notional"] = float(test_strategy.gross_notional)
            all_trades.append(fold_trades)

    fold_frame = pd.DataFrame(rows)
    equity = pd.concat(all_equity, ignore_index=True) if all_equity else pd.DataFrame()
    trades = pd.concat(all_trades, ignore_index=True) if all_trades else pd.DataFrame()
    aggregate = aggregate_metrics(fold_frame, equity, trades, strategy.initial_capital)
    output_dir = project_path(run_cfg.get("output_dir", "outputs"), base_dir) / str(run_cfg.get("run_id", "walk_forward"))
    write_walk_forward_outputs(output_dir, fold_frame, aggregate, equity, trades, config)
    return fold_frame, aggregate, output_dir


def monthly_folds(frame: pd.DataFrame, wf_cfg: dict[str, Any]) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    first = pd.Timestamp(wf_cfg.get("first_test_month")).tz_convert("UTC") if wf_cfg.get("first_test_month") else None
    if first is None:
        first = (frame.index.min() + pd.DateOffset(months=6)).replace(day=1, hour=0, minute=0, second=0, microsecond=0)
    last = pd.Timestamp(wf_cfg.get("last_test_month")).tz_convert("UTC") if wf_cfg.get("last_test_month") else frame.index.max()
    starts = pd.date_range(first, last, freq="MS", tz="UTC")
    folds = []
    for start in starts:
        end = start + pd.DateOffset(months=1)
        if start > frame.index.max():
            break
        folds.append((pd.Timestamp(start), pd.Timestamp(min(end, frame.index.max() + pd.Timedelta(nanoseconds=1)))))
    return folds


def split_history(history: pd.DataFrame, validation_ratio: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    validation_bars = max(1, int(len(history) * validation_ratio))
    split = max(1, len(history) - validation_bars)
    return history.iloc[:split].copy(), history.iloc[split:].copy()


def optional_float(value: Any) -> float | None:
    if value is None:
        return None
    return float(value)


def flat_metrics(initial_capital: float, bars: int) -> dict[str, Any]:
    return summarize_fast(initial_capital, [initial_capital] * max(int(bars), 1), [])


def add_flat_fold_equity(
    all_equity: list[pd.DataFrame],
    test: pd.DataFrame,
    fold_id: int,
    initial_capital: float,
    cumulative_offset: float,
) -> None:
    if test.empty:
        return
    equity = pd.DataFrame(
        {
            "timestamp": test.index,
            "equity": initial_capital,
            "realized_pnl": 0.0,
            "unrealized_pnl": 0.0,
            "position": 0,
            "fold_id": fold_id,
            "combined_equity": initial_capital + cumulative_offset,
        }
    )
    all_equity.append(equity)


def validation_gate_blocks(metrics: dict[str, Any], config: Any) -> bool:
    if not config or not bool(config.get("enabled", True)):
        return False
    if metrics["total_return"] < float(config.get("min_return", -1.0)):
        return True
    if metrics["sharpe"] < float(config.get("min_sharpe", -10.0)):
        return True
    if abs(metrics["max_drawdown"]) > float(config.get("max_drawdown", 1.0)):
        return True
    if metrics["closed_trades"] < int(config.get("min_trades", 0)):
        return True
    return False


def strategy_for_fold(
    base_strategy: StrategyConfig,
    validation_metrics: dict[str, Any],
    config: Any,
) -> StrategyConfig:
    if not config or not bool(config.get("enabled", False)):
        return base_strategy

    normal_gross = float(config.get("normal_gross_notional", base_strategy.gross_notional))
    strong_gross = float(config.get("strong_gross_notional", normal_gross))
    weak_gross = float(config.get("weak_gross_notional", normal_gross))
    ret = float(validation_metrics.get("total_return", 0.0))
    sharpe = float(validation_metrics.get("sharpe", 0.0))
    drawdown = abs(float(validation_metrics.get("max_drawdown", 0.0)))

    if (
        ret >= float(config.get("strong_min_return", 0.02))
        and sharpe >= float(config.get("strong_min_sharpe", 0.8))
        and drawdown <= float(config.get("strong_max_drawdown", 0.04))
    ):
        return replace(base_strategy, gross_notional=strong_gross)
    if (
        ret < float(config.get("weak_max_return", 0.005))
        or sharpe < float(config.get("weak_min_sharpe", 0.25))
        or drawdown > float(config.get("weak_max_drawdown", 0.055))
    ):
        return replace(base_strategy, gross_notional=weak_gross)
    return replace(base_strategy, gross_notional=normal_gross)


def gate_quantiles(config: dict[str, Any]) -> list[float]:
    if "gate_quantiles" in config:
        return [float(value) for value in config["gate_quantiles"]]
    return [float(config.get("gate_quantile", 0.55))]


def candidate_nodes(rng: random.Random, config: dict[str, Any]) -> list[Node]:
    nodes: list[Node] = []
    for expr in config.get("fixed_formulas", []):
        nodes.append(parse_simple_formula(str(expr)))
    if bool(config.get("include_simple_candidates", True)):
        for feature in FEATURES:
            base = FeatureNode(feature)
            nodes.append(base)
            nodes.append(UnaryNode("NEG", base))
            nodes.append(UnaryNode("ABS", base))
            nodes.append(UnaryNode("TANH", base))
        nodes.append(UnaryNode("NEG", FeatureNode("f_abs_z")))
    formulas = int(config.get("formulas", 60))
    max_depth = int(config.get("max_depth", 3))
    seen = {node.to_expr() for node in nodes}
    attempts = 0
    while len(nodes) < formulas and attempts < formulas * 6:
        attempts += 1
        node = random_formula(rng, max_depth)
        expr = node.to_expr()
        if expr in seen:
            continue
        seen.add(expr)
        nodes.append(node)
    return nodes[:formulas]


def parse_simple_formula(expr: str) -> Node:
    expr = expr.strip()
    if expr in FEATURES:
        return FeatureNode(expr)
    if expr.startswith("NEG(") and expr.endswith(")"):
        inner = expr[4:-1].strip()
        if inner in FEATURES:
            return UnaryNode("NEG", FeatureNode(inner))
    if expr.startswith("ABS(") and expr.endswith(")"):
        inner = expr[4:-1].strip()
        if inner in FEATURES:
            return UnaryNode("ABS", FeatureNode(inner))
    if expr.startswith("TANH(") and expr.endswith(")"):
        inner = expr[5:-1].strip()
        if inner in FEATURES:
            return UnaryNode("TANH", FeatureNode(inner))
    raise ValueError(f"Unsupported fixed formula: {expr}")


def base_fold_row(
    fold_id: int,
    test_start: pd.Timestamp,
    test_end: pd.Timestamp,
    train: pd.DataFrame,
    validation: pd.DataFrame,
    test: pd.DataFrame,
    baseline_metrics: dict[str, Any],
) -> dict[str, Any]:
    return {
        "fold_id": fold_id,
        "test_start": test_start,
        "test_end": test_end,
        "train_rows": int(len(train)),
        "validation_rows": int(len(validation)),
        "test_rows": int(len(test)),
        **prefixed_metrics("baseline", baseline_metrics),
    }


def prefixed_metrics(prefix: str, metrics: dict[str, Any]) -> dict[str, Any]:
    keys = [
        "total_pnl",
        "total_return",
        "sharpe",
        "max_drawdown",
        "closed_trades",
        "win_rate",
        "profit_factor",
        "cost_drag",
        "stop_rate",
    ]
    return {f"{prefix}_{key}": metrics.get(key, 0.0) for key in keys}


def aggregate_metrics(
    folds: pd.DataFrame,
    equity: pd.DataFrame,
    trades: pd.DataFrame,
    initial_capital: float,
) -> dict[str, Any]:
    if folds.empty:
        return {"folds": 0}
    baseline_return = float(folds.get("baseline_total_return", pd.Series(dtype=float)).sum())
    test_return_sum = float(folds.get("test_total_return", pd.Series(dtype=float)).sum())
    if not equity.empty and "combined_equity" in equity.columns:
        curve = equity["combined_equity"].astype(float).to_list()
        combined = summarize_fast(initial_capital, curve, trades.to_dict("records") if not trades.empty else [])
    else:
        combined = {
            "total_return": test_return_sum,
            "sharpe": 0.0,
            "max_drawdown": 0.0,
            "closed_trades": int(folds.get("test_closed_trades", pd.Series(dtype=float)).sum()),
        }
    return {
        "folds": int(len(folds)),
        "positive_fold_rate": float((folds["test_total_return"].astype(float) > 0).mean()) if "test_total_return" in folds else 0.0,
        "baseline_positive_fold_rate": float((folds["baseline_total_return"].astype(float) > 0).mean())
        if "baseline_total_return" in folds
        else 0.0,
        "sum_test_return": test_return_sum,
        "sum_baseline_return": baseline_return,
        "combined": combined,
    }


def write_walk_forward_outputs(
    output_dir: Path,
    folds: pd.DataFrame,
    aggregate: dict[str, Any],
    equity: pd.DataFrame,
    trades: pd.DataFrame,
    config: dict[str, Any],
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    folds.to_csv(output_dir / "folds.csv", index=False)
    equity.to_csv(output_dir / "equity_curve.csv", index=False)
    trades.to_csv(output_dir / "trades.csv", index=False)
    with (output_dir / "aggregate.json").open("w", encoding="utf-8") as f:
        json.dump(aggregate, f, indent=2, default=str)
    with (output_dir / "config_snapshot.json").open("w", encoding="utf-8") as f:
        json.dump(config, f, indent=2, default=str)
    write_report(output_dir, folds, aggregate)


def write_report(output_dir: Path, folds: pd.DataFrame, aggregate: dict[str, Any]) -> None:
    lines = ["# Anchored Walk-Forward Report", ""]
    lines.append("## Aggregate")
    lines.append("")
    lines.append("```json")
    lines.append(json.dumps(aggregate, indent=2, default=str))
    lines.append("```")
    lines.append("")
    lines.append("## Folds")
    lines.append("")
    if folds.empty:
        lines.append("No folds.")
    else:
        cols = [
            "fold_id",
            "test_start",
            "test_end",
            "status",
            "formula",
            "threshold",
            "validation_return",
            "validation_sharpe",
            "test_gross_notional",
            "test_total_return",
            "test_sharpe",
            "test_max_drawdown",
            "test_closed_trades",
            "baseline_total_return",
            "baseline_sharpe",
            "baseline_max_drawdown",
            "baseline_closed_trades",
        ]
        available = [col for col in cols if col in folds.columns]
        lines.extend(markdown_table(folds[available]))
    (output_dir / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def markdown_table(frame: pd.DataFrame) -> list[str]:
    if frame.empty:
        return ["No rows."]
    text = frame.copy()
    for col in text.columns:
        if pd.api.types.is_float_dtype(text[col]):
            text[col] = text[col].map(lambda value: f"{float(value):.6g}")
        else:
            text[col] = text[col].astype(str)
    header = "| " + " | ".join(text.columns) + " |"
    sep = "| " + " | ".join(["---"] * len(text.columns)) + " |"
    rows = ["| " + " | ".join(str(row[col]) for col in text.columns) + " |" for _, row in text.iterrows()]
    return [header, sep, *rows]
