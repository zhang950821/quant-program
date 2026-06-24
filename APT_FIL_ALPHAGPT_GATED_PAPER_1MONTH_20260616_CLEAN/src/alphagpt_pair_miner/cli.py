from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd

from .backtest import CostConfig, StrategyConfig
from .config import load_config, project_path
from .data import load_pair_klines
from .features import build_pair_features
from .fixed_strategy import run_fixed_strategy
from .miner import mine_formulas, write_outputs
from .paper import run_paper
from .pair_screen import run_pair_screen
from .walk_forward import run_walk_forward


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="alphagpt-pair-miner")
    sub = parser.add_subparsers(dest="command", required=True)
    mine = sub.add_parser("mine", help="mine symbolic pair-spread formulas")
    mine.add_argument("--config", required=True, help="path to YAML config")
    screen = sub.add_parser("screen-pairs", help="pre-screen pair candidates and write a mining config")
    screen.add_argument("--config", required=True, help="path to YAML config")
    screen.add_argument("--output-csv", help="where to write pair ranking CSV")
    screen.add_argument("--output-config", help="where to write generated mining YAML")
    screen.add_argument("--top-n", type=int, help="number of ranked pairs to include in generated mining YAML")
    walk = sub.add_parser("walk-forward", help="run anchored walk-forward symbolic gate diagnostics")
    walk.add_argument("--config", required=True, help="path to YAML config")
    fixed = sub.add_parser("fixed-strategy", help="evaluate a fixed AlphaGPT-style pair formula")
    fixed.add_argument("--config", required=True, help="path to YAML config")
    paper = sub.add_parser("paper", help="run AlphaGPT-style paper trading simulation")
    paper.add_argument("--config", required=True, help="path to YAML config")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "mine":
        return run_mine(args.config)
    if args.command == "screen-pairs":
        return run_screen_pairs(args.config, args.output_csv, args.output_config, args.top_n)
    if args.command == "walk-forward":
        return run_walk_forward_cli(args.config)
    if args.command == "fixed-strategy":
        return run_fixed_strategy_cli(args.config)
    if args.command == "paper":
        return run_paper_cli(args.config)
    raise ValueError(args.command)


def run_fixed_strategy_cli(config_path: str) -> int:
    config_file = Path(config_path).resolve()
    config = load_config(config_file)
    candidates, selected, output_dir = run_fixed_strategy(config, config_file)
    print(f"Wrote fixed strategy outputs to {output_dir}")
    print(f"Selected formula: {selected['formula']}")
    print(f"Selected threshold: {float(selected['threshold']):.6g}")
    test = selected["selected"]["test"]
    baseline = selected["baseline"]["test"]
    print(
        "Test: "
        f"return={float(test.get('total_return', 0.0)):.4f}, "
        f"sharpe={float(test.get('sharpe', 0.0)):.4f}, "
        f"maxDD={float(test.get('max_drawdown', 0.0)):.4f}, "
        f"trades={int(test.get('closed_trades', 0))}"
    )
    print(
        "Baseline test: "
        f"return={float(baseline.get('total_return', 0.0)):.4f}, "
        f"sharpe={float(baseline.get('sharpe', 0.0)):.4f}, "
        f"maxDD={float(baseline.get('max_drawdown', 0.0)):.4f}, "
        f"trades={int(baseline.get('closed_trades', 0))}"
    )
    cols = [
        "formula",
        "gate_quantile",
        "threshold",
        "validation_total_return",
        "validation_sharpe",
        "test_total_return",
        "test_sharpe",
        "test_max_drawdown",
        "test_closed_trades",
    ]
    print("\n".join(markdown_table(candidates[[col for col in cols if col in candidates.columns]])))
    return 0


def run_paper_cli(config_path: str) -> int:
    config_file = Path(config_path).resolve()
    config = load_config(config_file)
    summary, output_dir = run_paper(config, config_file)
    metrics = summary["metrics"]
    state = summary["state"]
    signal = summary["latest_signal"]
    print(f"Wrote paper outputs to {output_dir}")
    print(
        "Paper metrics: "
        f"return={float(metrics.get('total_return', 0.0)):.4f}, "
        f"sharpe={float(metrics.get('sharpe', 0.0)):.4f}, "
        f"maxDD={float(metrics.get('max_drawdown', 0.0)):.4f}, "
        f"trades={int(metrics.get('closed_trades', 0))}"
    )
    print(
        "Current state: "
        f"{state['side']}, equity={float(state.get('equity', 0.0)):.2f}, "
        f"unrealized={float(state.get('unrealized_pnl', 0.0)):.2f}"
    )
    print(
        "Latest signal: "
        f"{signal.get('action')} / {signal.get('reason')} "
        f"z={float(signal.get('z', 0.0)):.4f} "
        f"alpha={float(signal.get('alpha_score', 0.0)):.4f}"
    )
    return 0


def run_walk_forward_cli(config_path: str) -> int:
    config_file = Path(config_path).resolve()
    config = load_config(config_file)
    folds, aggregate, output_dir = run_walk_forward(config, config_file)
    print(f"Wrote walk-forward outputs to {output_dir}")
    if folds.empty:
        print("No walk-forward folds were evaluated.")
    else:
        cols = [
            "fold_id",
            "test_start",
            "formula",
            "test_total_return",
            "test_sharpe",
            "test_max_drawdown",
            "test_closed_trades",
            "baseline_total_return",
            "baseline_sharpe",
        ]
        print("\n".join(markdown_table(folds[[col for col in cols if col in folds.columns]])))
    print(json.dumps(aggregate, indent=2, default=str))
    return 0


def run_screen_pairs(
    config_path: str,
    output_csv: str | None,
    output_config: str | None,
    top_n: int | None,
) -> int:
    config_file = Path(config_path).resolve()
    config = load_config(config_file)
    ranked, csv_path, generated_config = run_pair_screen(
        config=config,
        config_file=config_file,
        output_csv=Path(output_csv) if output_csv else None,
        output_config=Path(output_config) if output_config else None,
        top_n=top_n,
    )
    print(f"Wrote pair screen ranking to {csv_path}")
    print(f"Wrote generated mining config to {generated_config}")
    if ranked.empty:
        print("No pairs passed the screen.")
        return 0
    cols = [
        "pair_id",
        "screen_score",
        "return_corr",
        "half_life_bars",
        "beta_cv",
        "zero_crosses",
        "selection_return",
        "selection_sharpe",
        "selection_max_drawdown",
        "selection_trades",
    ]
    print("\n".join(markdown_table(ranked[[col for col in cols if col in ranked.columns]].head(12))))
    return 0


def run_mine(config_path: str) -> int:
    config_file = Path(config_path).resolve()
    config = load_config(config_file)
    base_dir = config_file.parent.parent
    data_cfg = config["data"]
    run_cfg = config.get("run", {})

    pair_specs = list(iter_pair_specs(data_cfg))
    if len(pair_specs) > 1:
        return run_multi_pair(config, config_file, pair_specs)

    output_dir, results, _baseline = run_one_pair(config, config_file, pair_specs[0], run_cfg.get("run_id", "default"))
    print_summary(output_dir, results)
    return 0


def run_multi_pair(config: dict[str, Any], config_file: Path, pair_specs: list[dict[str, str]]) -> int:
    base_dir = config_file.parent.parent
    run_cfg = config.get("run", {})
    out_root = project_path(run_cfg.get("output_dir", "outputs"), base_dir) / str(run_cfg.get("run_id", "multi_pair"))
    out_root.mkdir(parents=True, exist_ok=True)
    aggregate_rows: list[dict[str, Any]] = []
    for spec in pair_specs:
        pair_id = f"{spec['leg1']}_{spec['leg2']}"
        output_dir, results, baseline = run_one_pair(config, config_file, spec, f"{run_cfg.get('run_id', 'multi_pair')}/{pair_id}")
        row: dict[str, Any] = {
            "pair_id": pair_id,
            "leg1": spec["leg1"],
            "leg2": spec["leg2"],
            "output_dir": str(output_dir),
            "baseline_test_return": baseline["test"].get("total_return", 0.0),
            "baseline_test_sharpe": baseline["test"].get("sharpe", 0.0),
            "baseline_test_max_drawdown": baseline["test"].get("max_drawdown", 0.0),
            "baseline_test_closed_trades": baseline["test"].get("closed_trades", 0),
        }
        if results.empty:
            row["status"] = "no_valid_formula"
        else:
            best = results.iloc[0].to_dict()
            row.update(
                {
                    "status": "ok",
                    "formula": best.get("formula", ""),
                    "gate_quantile": best.get("gate_quantile", ""),
                    "validation_fitness": best.get("validation_fitness", 0.0),
                    "validation_total_return": best.get("validation_total_return", 0.0),
                    "validation_sharpe": best.get("validation_sharpe", 0.0),
                    "validation_max_drawdown": best.get("validation_max_drawdown", 0.0),
                    "validation_closed_trades": best.get("validation_closed_trades", 0),
                    "test_total_return": best.get("test_total_return", 0.0),
                    "test_sharpe": best.get("test_sharpe", 0.0),
                    "test_max_drawdown": best.get("test_max_drawdown", 0.0),
                    "test_closed_trades": best.get("test_closed_trades", 0),
                    "test_win_rate": best.get("test_win_rate", 0.0),
                    "test_stop_rate": best.get("test_stop_rate", 0.0),
                }
            )
        aggregate_rows.append(row)
        print_summary(output_dir, results, prefix=pair_id)
    aggregate = pd.DataFrame(aggregate_rows)
    if not aggregate.empty and "test_sharpe" in aggregate:
        aggregate = aggregate.sort_values(
            ["test_total_return", "test_sharpe", "test_max_drawdown"],
            ascending=[False, False, False],
        )
    aggregate.to_csv(out_root / "aggregate_results.csv", index=False)
    write_aggregate_report(out_root, aggregate)
    print(f"Wrote aggregate outputs to {out_root}")
    return 0


def run_one_pair(
    config: dict[str, Any],
    config_file: Path,
    pair_spec: dict[str, str],
    run_id: str,
) -> tuple[Path, pd.DataFrame, dict[str, Any]]:
    base_dir = config_file.parent.parent
    data_cfg = dict(config["data"])
    data_cfg.update(pair_spec)
    run_cfg = config.get("run", {})
    feature_cfg = config.get("features", {})
    strategy_cfg = dict(config.get("strategy", {}))
    costs_cfg = dict(config.get("costs", {}))
    mining_cfg = dict(config.get("mining", {}))

    kline_dir = project_path(data_cfg["kline_dir"], base_dir)
    pair = load_pair_klines(
        kline_dir=kline_dir,
        leg1=str(data_cfg["leg1"]),
        leg2=str(data_cfg["leg2"]),
        interval=str(data_cfg.get("interval", "15m")),
        start=data_cfg.get("start"),
        end=data_cfg.get("end"),
    )
    features = build_pair_features(pair, feature_cfg)
    strategy = StrategyConfig(
        initial_capital=float(strategy_cfg.get("initial_capital", 10000.0)),
        gross_notional=float(strategy_cfg.get("gross_notional", 3000.0)),
        entry_z=float(strategy_cfg.get("entry_z", 2.0)),
        exit_z=float(strategy_cfg.get("exit_z", 0.3)),
        stop_z=float(strategy_cfg.get("stop_z", 3.5)),
        max_holding_bars=int(strategy_cfg.get("max_holding_bars", 96)),
    )
    mining_cfg["min_train_trades"] = int(strategy_cfg.get("min_train_trades", 6))
    costs = CostConfig(
        taker_fee_bps=float(costs_cfg.get("taker_fee_bps", 4.0)),
        slippage_bps=float(costs_cfg.get("slippage_bps", 2.0)),
        slippage_stress_bps_per_leg=float(costs_cfg.get("slippage_stress_bps_per_leg", 0.0)),
        bid_ask_spread_bps=float(costs_cfg.get("bid_ask_spread_bps", 2.0)),
    )

    results, baseline, baseline_equity, baseline_trades = mine_formulas(
        frame=features,
        strategy=strategy,
        costs=costs,
        config=mining_cfg,
    )
    out_root = project_path(run_cfg.get("output_dir", "outputs"), base_dir)
    output_dir = out_root / str(run_id)
    write_outputs(output_dir, results, baseline, baseline_equity, baseline_trades)
    return output_dir, results, baseline


def iter_pair_specs(data_cfg: dict[str, Any]) -> list[dict[str, str]]:
    if "pairs" not in data_cfg:
        return [{"leg1": str(data_cfg["leg1"]), "leg2": str(data_cfg["leg2"])}]
    out = []
    for item in data_cfg["pairs"]:
        if isinstance(item, dict):
            out.append({"leg1": str(item["leg1"]), "leg2": str(item["leg2"])})
        elif isinstance(item, (list, tuple)) and len(item) == 2:
            out.append({"leg1": str(item[0]), "leg2": str(item[1])})
        else:
            raise ValueError(f"Invalid pair spec: {item!r}")
    if not out:
        raise ValueError("data.pairs is empty")
    return out


def print_summary(output_dir: Path, results: pd.DataFrame, prefix: str | None = None) -> None:
    label = f"{prefix}: " if prefix else ""
    print(f"{label}Wrote outputs to {output_dir}")
    if results.empty:
        print(f"{label}No valid formulas found.")
    else:
        best = results.iloc[0]
        print(f"{label}Best formula: {best['formula']}")
        print(f"{label}Validation fitness: {best['validation_fitness']:.4f}")
        print(f"{label}Test return: {best.get('test_total_return', 0.0):.4f}")
        print(f"{label}Test sharpe: {best.get('test_sharpe', 0.0):.4f}")
        print(f"{label}Test maxDD: {best.get('test_max_drawdown', 0.0):.4f}")
        print(f"{label}Test trades: {best.get('test_closed_trades', 0)}")


def write_aggregate_report(output_dir: Path, aggregate: pd.DataFrame) -> None:
    lines = ["# Multi Pair AlphaGPT Miner Report", ""]
    if aggregate.empty:
        lines.append("No rows.")
    else:
        cols = [
            "pair_id",
            "status",
            "formula",
            "validation_total_return",
            "validation_sharpe",
            "validation_max_drawdown",
            "test_total_return",
            "test_sharpe",
            "test_max_drawdown",
            "test_closed_trades",
            "baseline_test_return",
            "baseline_test_sharpe",
            "baseline_test_max_drawdown",
        ]
        available = [col for col in cols if col in aggregate.columns]
        lines.extend(markdown_table(aggregate[available]))
        lines.append("")
        lines.append("```json")
        lines.append(json.dumps({"rows": len(aggregate)}, indent=2))
        lines.append("```")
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
    rows = [
        "| " + " | ".join(str(row[col]) for col in text.columns) + " |"
        for _, row in text.iterrows()
    ]
    return [header, sep, *rows]


if __name__ == "__main__":
    raise SystemExit(main())
