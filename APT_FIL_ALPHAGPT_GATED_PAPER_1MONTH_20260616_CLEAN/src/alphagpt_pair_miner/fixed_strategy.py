from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .backtest import CostConfig, StrategyConfig, backtest_gate
from .config import project_path
from .data import load_pair_klines
from .features import build_pair_features
from .formula import formula_complexity_penalty
from .miner import eligible_entry_mask, score_metrics, split_train_validation_test
from .walk_forward import markdown_table, optional_float, parse_simple_formula


def run_fixed_strategy(config: dict[str, Any], config_file: Path) -> tuple[pd.DataFrame, dict[str, Any], Path]:
    base_dir = config_file.parent.parent
    run_cfg = config.get("run", {})
    data_cfg = config["data"]
    feature_cfg = config.get("features", {})
    strategy_cfg = config.get("strategy", {})
    costs_cfg = config.get("costs", {})
    fixed_cfg = dict(config.get("fixed_strategy", {}))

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
    candidates, selected = evaluate_fixed_formula(
        frame=frame,
        strategy=strategy,
        costs=costs,
        config=fixed_cfg,
    )
    selected_details = selected["details"]
    selected_summary = {key: value for key, value in selected.items() if key != "details"}
    output_dir = project_path(run_cfg.get("output_dir", "outputs"), base_dir) / str(
        run_cfg.get("run_id", "fixed_strategy")
    )
    write_fixed_strategy_outputs(output_dir, candidates, selected_summary, selected_details, config)
    return candidates, selected_summary, output_dir


def evaluate_fixed_formula(
    frame: pd.DataFrame,
    strategy: StrategyConfig,
    costs: CostConfig,
    config: dict[str, Any],
) -> tuple[pd.DataFrame, dict[str, Any]]:
    formula = str(config.get("formula", "NEG(f_abs_z)"))
    node = parse_simple_formula(formula)
    train, validation, test = split_train_validation_test(
        frame,
        float(config.get("train_ratio", 0.50)),
        float(config.get("validation_ratio", 0.25)),
    )
    split_frames = {"train": train, "validation": validation, "test": test}
    scores = {
        name: node.evaluate(split_frame).replace([np.inf, -np.inf], np.nan)
        for name, split_frame in split_frames.items()
    }
    threshold_rows = threshold_candidates(
        train=train,
        train_score=scores["train"],
        strategy=strategy,
        config=config,
    )
    if not threshold_rows:
        raise RuntimeError("No threshold candidates were available for the fixed formula.")

    min_trades = int(config.get("min_train_trades", 8))
    score_config = dict(config.get("score", {}))
    penalty = formula_complexity_penalty(node)
    rows: list[dict[str, Any]] = []
    selected_details: dict[str, Any] | None = None
    for threshold_row in threshold_rows:
        row: dict[str, Any] = {
            "formula": formula,
            "complexity": node.size(),
            **threshold_row,
        }
        details: dict[str, Any] = {}
        for split_name, split_frame in split_frames.items():
            metrics, equity, trades = backtest_gate(
                split_frame,
                strategy=strategy,
                costs=costs,
                alpha_score=scores[split_name],
                alpha_threshold=float(threshold_row["threshold"]),
                collect_details=True,
            )
            row.update(prefixed_metrics(split_name, metrics))
            details[split_name] = {"metrics": metrics, "equity": equity, "trades": trades}
        validation_fitness = score_metrics(
            details["validation"]["metrics"],
            min_trades,
            penalty,
            score_config,
        )
        row["validation_fitness"] = float(validation_fitness)
        rows.append(row)

    candidates = pd.DataFrame(rows).sort_values(
        ["validation_fitness", "validation_total_return", "validation_sharpe"],
        ascending=[False, False, False],
    )
    best = candidates.iloc[0].to_dict()
    threshold = float(best["threshold"])
    baseline: dict[str, Any] = {}
    details = {}
    for split_name, split_frame in split_frames.items():
        base_metrics, base_equity, base_trades = backtest_gate(
            split_frame,
            strategy=strategy,
            costs=costs,
            collect_details=True,
        )
        selected_metrics, selected_equity, selected_trades = backtest_gate(
            split_frame,
            strategy=strategy,
            costs=costs,
            alpha_score=scores[split_name],
            alpha_threshold=threshold,
            collect_details=True,
        )
        baseline[split_name] = base_metrics
        details[split_name] = {
            "baseline_metrics": base_metrics,
            "baseline_equity": base_equity,
            "baseline_trades": base_trades,
            "metrics": selected_metrics,
            "equity": selected_equity,
            "trades": selected_trades,
        }
    selected = {
        "formula": formula,
        "complexity": int(best["complexity"]),
        "gate_quantile": best.get("gate_quantile"),
        "threshold": threshold,
        "validation_fitness": float(best["validation_fitness"]),
        "train_rows": int(len(train)),
        "validation_rows": int(len(validation)),
        "test_rows": int(len(test)),
        "baseline": baseline,
        "selected": {split_name: details[split_name]["metrics"] for split_name in details},
        "details": details,
    }
    return candidates, selected


def threshold_candidates(
    train: pd.DataFrame,
    train_score: pd.Series,
    strategy: StrategyConfig,
    config: dict[str, Any],
) -> list[dict[str, Any]]:
    if config.get("threshold") is not None:
        return [{"gate_quantile": None, "threshold": float(config["threshold"])}]
    quantiles = config.get("gate_quantiles", [0.50, 0.65, 0.80])
    entry_mask = eligible_entry_mask(train, strategy.entry_z, strategy)
    candidate_scores = train_score[entry_mask].dropna()
    if candidate_scores.empty or candidate_scores.std(ddof=0) < 1e-9:
        return []
    return [
        {
            "gate_quantile": float(quantile),
            "threshold": float(candidate_scores.quantile(float(quantile))),
        }
        for quantile in quantiles
    ]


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


def write_fixed_strategy_outputs(
    output_dir: Path,
    candidates: pd.DataFrame,
    selected: dict[str, Any],
    details: dict[str, Any],
    config: dict[str, Any],
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    candidates.to_csv(output_dir / "threshold_candidates.csv", index=False)
    with (output_dir / "selected_metrics.json").open("w", encoding="utf-8") as f:
        json.dump(selected, f, indent=2, default=str)
    with (output_dir / "config_snapshot.json").open("w", encoding="utf-8") as f:
        json.dump(config, f, indent=2, default=str)
    for split_name, split_details in details.items():
        split_details["equity"].to_csv(output_dir / f"{split_name}_equity.csv", index=False)
        split_details["trades"].to_csv(output_dir / f"{split_name}_trades.csv", index=False)
        split_details["baseline_equity"].to_csv(output_dir / f"{split_name}_baseline_equity.csv", index=False)
        split_details["baseline_trades"].to_csv(output_dir / f"{split_name}_baseline_trades.csv", index=False)
    write_fixed_strategy_report(output_dir, candidates, selected)


def write_fixed_strategy_report(output_dir: Path, candidates: pd.DataFrame, selected: dict[str, Any]) -> None:
    lines = ["# Fixed AlphaGPT Pair Strategy Report", ""]
    lines.append("## Selected")
    lines.append("")
    lines.append("```json")
    lines.append(json.dumps(selected, indent=2, default=str))
    lines.append("```")
    lines.append("")
    lines.append("## Threshold Candidates")
    lines.append("")
    cols = [
        "formula",
        "gate_quantile",
        "threshold",
        "validation_fitness",
        "validation_total_return",
        "validation_sharpe",
        "validation_max_drawdown",
        "validation_closed_trades",
        "test_total_return",
        "test_sharpe",
        "test_max_drawdown",
        "test_closed_trades",
    ]
    available = [col for col in cols if col in candidates.columns]
    lines.extend(markdown_table(candidates[available]))
    (output_dir / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
