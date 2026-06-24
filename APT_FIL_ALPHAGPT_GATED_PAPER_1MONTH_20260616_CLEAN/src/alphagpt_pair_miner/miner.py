from __future__ import annotations

from dataclasses import dataclass
import json
import random
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .backtest import CostConfig, StrategyConfig, backtest_gate
from .formula import Node, formula_complexity_penalty, random_formula


@dataclass(frozen=True)
class FormulaResult:
    formula: str
    complexity: int
    gate_quantile: float
    threshold: float
    train_fitness: float
    validation_fitness: float
    train_metrics: dict[str, Any]
    validation_metrics: dict[str, Any]
    test_metrics: dict[str, Any]

    def to_row(self) -> dict[str, Any]:
        row: dict[str, Any] = {
            "formula": self.formula,
            "complexity": self.complexity,
            "gate_quantile": self.gate_quantile,
            "threshold": self.threshold,
            "train_fitness": self.train_fitness,
            "validation_fitness": self.validation_fitness,
        }
        for prefix, metrics in [
            ("train", self.train_metrics),
            ("validation", self.validation_metrics),
            ("test", self.test_metrics),
        ]:
            for key, value in metrics.items():
                if isinstance(value, (int, float, str, bool)) or value is None:
                    row[f"{prefix}_{key}"] = value
        return row


def split_train_validation_test(
    frame: pd.DataFrame,
    train_ratio: float,
    validation_ratio: float,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    n = len(frame)
    train_end = int(n * float(train_ratio))
    validation_end = train_end + int(n * float(validation_ratio))
    train_end = min(max(train_end, 10), n - 20)
    validation_end = min(max(validation_end, train_end + 10), n - 10)
    return (
        frame.iloc[:train_end].copy(),
        frame.iloc[train_end:validation_end].copy(),
        frame.iloc[validation_end:].copy(),
    )


def eligible_entry_mask(
    frame: pd.DataFrame,
    entry_z: float,
    strategy: StrategyConfig | None = None,
) -> pd.Series:
    mask = frame["z"].abs() >= float(entry_z)
    if strategy is None:
        return mask
    if strategy.min_zero_cross_count is not None:
        mask &= frame["zero_cross_count"] >= float(strategy.min_zero_cross_count)
    if strategy.max_abs_trend_gap is not None:
        mask &= frame["trend_gap"].abs() <= float(strategy.max_abs_trend_gap)
    if strategy.max_beta_drift is not None:
        mask &= frame["beta_drift"] <= float(strategy.max_beta_drift)
    if strategy.max_spread_vol is not None:
        mask &= frame["spread_vol"] <= float(strategy.max_spread_vol)
    return mask.fillna(False)


def score_metrics(
    metrics: dict[str, Any],
    min_trades: int,
    complexity_penalty: float = 0.0,
    score_config: dict[str, Any] | None = None,
) -> float:
    cfg = score_config or {}
    trades = int(metrics.get("closed_trades", 0) or 0)
    if trades < min_trades:
        return -1000.0 + trades
    min_return = float(cfg.get("min_return", -1.0))
    min_sharpe = float(cfg.get("min_sharpe", -10.0))
    max_drawdown = float(cfg.get("max_drawdown", 1.0))
    total_return = float(metrics.get("total_return", 0.0) or 0.0)
    sharpe = float(metrics.get("sharpe", 0.0) or 0.0)
    drawdown = abs(float(metrics.get("max_drawdown", 0.0) or 0.0))
    if total_return < min_return or sharpe < min_sharpe or drawdown > max_drawdown:
        return -500.0 + total_return * 100.0 + sharpe - drawdown * 10.0
    return_pct = 100.0 * float(metrics.get("total_return", 0.0) or 0.0)
    dd_pct = 100.0 * abs(float(metrics.get("max_drawdown", 0.0) or 0.0))
    stop_rate = float(metrics.get("stop_rate", 0.0) or 0.0)
    cost_drag = min(float(metrics.get("cost_drag", 0.0) or 0.0), 5.0)
    return (
        float(cfg.get("return_weight", 1.0)) * return_pct
        + float(cfg.get("sharpe_weight", 2.0)) * sharpe
        - float(cfg.get("maxdd_weight", 0.35)) * dd_pct
        - float(cfg.get("stop_weight", 1.0)) * stop_rate
        - float(cfg.get("cost_weight", 0.20)) * cost_drag
        - complexity_penalty
    )


def evaluate_formula(
    node: Node,
    train: pd.DataFrame,
    validation: pd.DataFrame,
    test: pd.DataFrame,
    strategy: StrategyConfig,
    costs: CostConfig,
    gate_quantiles: list[float],
    min_train_trades: int,
    score_config: dict[str, Any] | None = None,
) -> FormulaResult | None:
    try:
        train_score = node.evaluate(train).replace([np.inf, -np.inf], np.nan)
        validation_score = node.evaluate(validation).replace([np.inf, -np.inf], np.nan)
        test_score = node.evaluate(test).replace([np.inf, -np.inf], np.nan)
    except Exception:
        return None
    entry_mask = eligible_entry_mask(train, strategy.entry_z, strategy)
    candidate_scores = train_score[entry_mask].dropna()
    if candidate_scores.empty or candidate_scores.std(ddof=0) < 1e-9:
        return None
    penalty = formula_complexity_penalty(node)
    best: tuple[float, float, float, dict[str, Any], dict[str, Any]] | None = None
    for gate_quantile in gate_quantiles:
        threshold = float(candidate_scores.quantile(float(gate_quantile)))
        train_metrics, _train_equity, _train_trades = backtest_gate(
            train,
            strategy,
            costs,
            train_score,
            threshold,
            collect_details=False,
        )
        validation_metrics, _validation_equity, _validation_trades = backtest_gate(
            validation,
            strategy,
            costs,
            validation_score,
            threshold,
            collect_details=False,
        )
        validation_fitness = score_metrics(validation_metrics, min_train_trades, penalty, score_config)
        if best is None or validation_fitness > best[0]:
            train_fitness = score_metrics(train_metrics, min_train_trades, penalty, score_config)
            best = (validation_fitness, float(gate_quantile), threshold, train_metrics, validation_metrics)
    if best is None:
        return None
    validation_fitness, gate_quantile, threshold, train_metrics, validation_metrics = best
    test_metrics, _test_equity, _test_trades = backtest_gate(
        test,
        strategy,
        costs,
        test_score,
        threshold,
        collect_details=False,
    )
    train_fitness = score_metrics(train_metrics, min_train_trades, penalty, score_config)
    return FormulaResult(
        formula=node.to_expr(),
        complexity=node.size(),
        gate_quantile=gate_quantile,
        threshold=threshold,
        train_fitness=train_fitness,
        validation_fitness=validation_fitness,
        train_metrics=train_metrics,
        validation_metrics=validation_metrics,
        test_metrics=test_metrics,
    )


def mine_formulas(
    frame: pd.DataFrame,
    strategy: StrategyConfig,
    costs: CostConfig,
    config: dict[str, Any],
) -> tuple[pd.DataFrame, dict[str, Any], pd.DataFrame, pd.DataFrame]:
    train, validation, test = split_train_validation_test(
        frame,
        float(config.get("train_ratio", 0.5)),
        float(config.get("validation_ratio", 0.25)),
    )
    formulas = int(config.get("formulas", 400))
    max_depth = int(config.get("max_depth", 3))
    if "gate_quantiles" in config:
        gate_quantiles = [float(value) for value in config["gate_quantiles"]]
    else:
        gate_quantiles = [float(config.get("gate_quantile", 0.55))]
    top_n = int(config.get("top_n", 25))
    seed = int(config.get("seed", 7))
    min_train_trades = int(config.get("min_train_trades", 6))
    score_config = dict(config.get("score", {}))

    baseline_train_metrics, _baseline_train_equity, _baseline_train_trades = backtest_gate(
        train,
        strategy,
        costs,
        collect_details=False,
    )
    baseline_validation_metrics, _baseline_validation_equity, _baseline_validation_trades = backtest_gate(
        validation,
        strategy,
        costs,
        collect_details=False,
    )
    baseline_test_metrics, baseline_test_equity, baseline_test_trades = backtest_gate(test, strategy, costs)
    baseline = {
        "train": baseline_train_metrics,
        "validation": baseline_validation_metrics,
        "test": baseline_test_metrics,
        "train_rows": int(len(train)),
        "validation_rows": int(len(validation)),
        "test_rows": int(len(test)),
    }

    rng = random.Random(seed)
    results: list[FormulaResult] = []
    seen: set[str] = set()
    attempts = 0
    max_attempts = formulas * 5
    while len(results) < formulas and attempts < max_attempts:
        attempts += 1
        node = random_formula(rng, max_depth)
        expr = node.to_expr()
        if expr in seen:
            continue
        seen.add(expr)
        result = evaluate_formula(
            node=node,
            train=train,
            validation=validation,
            test=test,
            strategy=strategy,
            costs=costs,
            gate_quantiles=gate_quantiles,
            min_train_trades=min_train_trades,
            score_config=score_config,
        )
        if result is not None:
            results.append(result)

    rows = [item.to_row() for item in results]
    result_frame = pd.DataFrame(rows)
    if not result_frame.empty:
        result_frame = sort_formula_results(result_frame, config).head(top_n).reset_index(drop=True)
    return result_frame, baseline, baseline_test_equity, baseline_test_trades


def sort_formula_results(results: pd.DataFrame, config: dict[str, Any]) -> pd.DataFrame:
    selection_cfg = dict(config.get("selection", {}))
    if not bool(selection_cfg.get("prefer_simple_within_fitness", False)):
        return results.sort_values("validation_fitness", ascending=False)
    tolerance = float(selection_cfg.get("simplicity_fitness_tolerance", 0.0))
    best_fitness = float(results["validation_fitness"].max())
    out = results.copy()
    out["_fitness_band_rank"] = np.where(out["validation_fitness"] >= best_fitness - tolerance, 0, 1)
    out = out.sort_values(
        ["_fitness_band_rank", "complexity", "validation_fitness"],
        ascending=[True, True, False],
    )
    return out.drop(columns=["_fitness_band_rank"])


def write_outputs(
    output_dir: str | Path,
    results: pd.DataFrame,
    baseline: dict[str, Any],
    baseline_equity: pd.DataFrame,
    baseline_trades: pd.DataFrame,
) -> None:
    target = Path(output_dir)
    target.mkdir(parents=True, exist_ok=True)
    results.to_csv(target / "mining_results.csv", index=False)
    baseline_equity.to_csv(target / "baseline_test_equity.csv", index=False)
    baseline_trades.to_csv(target / "baseline_test_trades.csv", index=False)
    with (target / "baseline_metrics.json").open("w", encoding="utf-8") as f:
        json.dump(baseline, f, indent=2, default=str)
    write_report(target, results, baseline)


def write_report(target: Path, results: pd.DataFrame, baseline: dict[str, Any]) -> None:
    lines = ["# AlphaGPT Pair Miner Report", ""]
    lines.append("## Baseline")
    lines.append("")
    lines.append("```json")
    lines.append(json.dumps(baseline["test"], indent=2, default=str))
    lines.append("```")
    lines.append("")
    lines.append("## Top Formulas")
    lines.append("")
    if results.empty:
        lines.append("No valid formulas found.")
    else:
        cols = [
            "formula",
            "complexity",
            "gate_quantile",
            "threshold",
            "train_fitness",
            "validation_fitness",
            "train_total_return",
            "train_sharpe",
            "train_closed_trades",
            "validation_total_return",
            "validation_sharpe",
            "validation_closed_trades",
            "test_total_return",
            "test_sharpe",
            "test_max_drawdown",
            "test_closed_trades",
            "test_stop_rate",
        ]
        available = [col for col in cols if col in results.columns]
        lines.extend(markdown_table(results[available]))
    (target / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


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
    rows = [
        "| " + " | ".join(str(row[col]) for col in text.columns) + " |"
        for _, row in text.iterrows()
    ]
    return [header, sep, *rows]
