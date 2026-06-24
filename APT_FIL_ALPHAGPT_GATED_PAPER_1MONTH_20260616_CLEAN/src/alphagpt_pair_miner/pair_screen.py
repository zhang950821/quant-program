from __future__ import annotations

from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from .backtest import CostConfig, StrategyConfig, backtest_gate
from .config import project_path
from .data import PairKlines, load_pair_klines, load_symbol_klines
from .features import build_pair_features


def list_available_symbols(kline_dir: Path, interval: str) -> list[str]:
    return sorted(path.name for path in kline_dir.iterdir() if (path / f"{interval}.csv").exists())


def load_close_matrix(
    kline_dir: Path,
    symbols: list[str],
    interval: str,
    start: str | None,
    end: str | None,
) -> pd.DataFrame:
    closes: list[pd.Series] = []
    for symbol in symbols:
        frame = load_symbol_klines(kline_dir, symbol, interval)
        series = frame["close"].rename(symbol)
        closes.append(series)
    matrix = pd.concat(closes, axis=1).sort_index()
    if start:
        matrix = matrix.loc[pd.Timestamp(start).tz_convert("UTC") :]
    if end:
        matrix = matrix.loc[: pd.Timestamp(end).tz_convert("UTC")]
    return matrix.dropna(how="any")


def ols_beta_intercept(y: pd.Series, x: pd.Series) -> tuple[float, float]:
    x_arr = x.to_numpy(dtype=float)
    y_arr = y.to_numpy(dtype=float)
    var_x = float(np.var(x_arr))
    if var_x <= 1e-12:
        return np.nan, np.nan
    beta = float(np.cov(x_arr, y_arr, ddof=0)[0, 1] / var_x)
    intercept = float(y_arr.mean() - beta * x_arr.mean())
    return beta, intercept


def estimate_half_life(spread: pd.Series) -> tuple[float, float]:
    centered = spread - spread.mean()
    lag = centered.shift(1).dropna()
    delta = centered.diff().dropna()
    lag, delta = lag.align(delta, join="inner")
    if len(lag) < 30 or float(lag.var()) <= 1e-12:
        return np.inf, 0.0
    x = lag.to_numpy(dtype=float)
    y = delta.to_numpy(dtype=float)
    x_centered = x - x.mean()
    y_centered = y - y.mean()
    denom = float(np.dot(x_centered, x_centered))
    if denom <= 1e-12:
        return np.inf, 0.0
    slope = float(np.dot(x_centered, y_centered) / denom)
    residual = y_centered - slope * x_centered
    dof = max(len(x) - 2, 1)
    stderr = float(np.sqrt(np.dot(residual, residual) / dof / denom))
    t_stat = slope / stderr if stderr > 1e-12 else 0.0
    if slope >= -1e-12:
        return np.inf, t_stat
    return float(-np.log(2.0) / slope), float(t_stat)


def beta_cv_by_chunks(y: pd.Series, x: pd.Series, chunks: int) -> float:
    betas: list[float] = []
    for idx in np.array_split(np.arange(len(y)), chunks):
        if len(idx) < 30:
            continue
        beta, _intercept = ols_beta_intercept(y.iloc[idx], x.iloc[idx])
        if np.isfinite(beta):
            betas.append(float(beta))
    if len(betas) < 2:
        return np.inf
    mean_abs = abs(float(np.mean(betas)))
    if mean_abs <= 1e-12:
        return np.inf
    return float(np.std(betas) / mean_abs)


def zero_crosses(series: pd.Series) -> int:
    signs = np.sign(series.fillna(0.0).to_numpy(dtype=float))
    return int(np.sum(signs[1:] * signs[:-1] < 0))


def preliminary_pair_rows(matrix: pd.DataFrame, config: dict[str, Any]) -> pd.DataFrame:
    screen_cfg = config.get("screen", {})
    min_points = int(screen_cfg.get("min_points", 2000))
    selection_ratio = float(screen_cfg.get("selection_ratio", 0.75))
    min_correlation = float(screen_cfg.get("min_correlation", 0.55))
    min_half_life = float(screen_cfg.get("min_half_life", 2.0))
    max_half_life = float(screen_cfg.get("max_half_life", 192.0))
    max_beta_cv = float(screen_cfg.get("max_beta_cv", 1.5))
    min_crosses = int(screen_cfg.get("min_zero_crosses", 8))
    beta_chunks = int(screen_cfg.get("beta_chunks", 4))
    target_half_life = float(screen_cfg.get("target_half_life", 48.0))

    rows: list[dict[str, Any]] = []
    cutoff = max(1, int(len(matrix) * selection_ratio))
    selection = matrix.iloc[:cutoff]
    logs = np.log(selection.astype(float))
    returns = logs.diff()

    for leg1, leg2 in combinations(logs.columns, 2):
        y = logs[leg1].dropna()
        x = logs[leg2].dropna()
        y, x = y.align(x, join="inner")
        if len(y) < min_points:
            continue
        ret_corr = float(returns[leg1].corr(returns[leg2]))
        if not np.isfinite(ret_corr) or ret_corr < min_correlation:
            continue
        beta, intercept = ols_beta_intercept(y, x)
        if not np.isfinite(beta) or not np.isfinite(intercept) or abs(beta) <= 1e-8:
            continue
        spread = y - (intercept + beta * x)
        half_life, ecm_t = estimate_half_life(spread)
        if not np.isfinite(half_life) or half_life < min_half_life or half_life > max_half_life:
            continue
        beta_cv = beta_cv_by_chunks(y, x, beta_chunks)
        if not np.isfinite(beta_cv) or beta_cv > max_beta_cv:
            continue
        crosses = zero_crosses(spread - spread.mean())
        if crosses < min_crosses:
            continue
        half_life_score = 1.0 / (1.0 + abs(np.log(max(half_life, 1e-9) / target_half_life)))
        ecm_score = min(max(-ecm_t, 0.0) / 4.0, 2.0)
        cross_score = min(crosses / max(min_crosses, 1), 3.0)
        beta_penalty = min(beta_cv, 2.0)
        preliminary_score = 2.0 * ret_corr + half_life_score + ecm_score + 0.5 * cross_score - beta_penalty
        rows.append(
            {
                "pair_id": f"{leg1}_{leg2}",
                "leg1": leg1,
                "leg2": leg2,
                "return_corr": ret_corr,
                "beta": beta,
                "half_life_bars": half_life,
                "ecm_t_stat": ecm_t,
                "beta_cv": beta_cv,
                "zero_crosses": crosses,
                "preliminary_score": preliminary_score,
            }
        )

    frame = pd.DataFrame(rows)
    if frame.empty:
        return frame
    return frame.sort_values("preliminary_score", ascending=False).reset_index(drop=True)


def add_selection_backtests(
    rows: pd.DataFrame,
    config: dict[str, Any],
    base_dir: Path,
) -> pd.DataFrame:
    if rows.empty:
        return rows
    data_cfg = config["data"]
    screen_cfg = config.get("screen", {})
    feature_cfg = config.get("features", {})
    strategy_cfg = config.get("strategy", {})
    costs_cfg = config.get("costs", {})
    selection_ratio = float(screen_cfg.get("selection_ratio", 0.75))
    preselect_n = int(screen_cfg.get("preselect_n", 60))

    kline_dir = project_path(data_cfg["kline_dir"], base_dir)
    strategy = StrategyConfig(
        initial_capital=float(strategy_cfg.get("initial_capital", 10000.0)),
        gross_notional=float(strategy_cfg.get("gross_notional", 3000.0)),
        entry_z=float(strategy_cfg.get("entry_z", 2.0)),
        exit_z=float(strategy_cfg.get("exit_z", 0.3)),
        stop_z=float(strategy_cfg.get("stop_z", 3.5)),
        max_holding_bars=int(strategy_cfg.get("max_holding_bars", 96)),
    )
    costs = CostConfig(
        taker_fee_bps=float(costs_cfg.get("taker_fee_bps", 4.0)),
        slippage_bps=float(costs_cfg.get("slippage_bps", 2.0)),
        slippage_stress_bps_per_leg=float(costs_cfg.get("slippage_stress_bps_per_leg", 0.0)),
        bid_ask_spread_bps=float(costs_cfg.get("bid_ask_spread_bps", 2.0)),
    )

    enriched: list[dict[str, Any]] = []
    for row in rows.head(preselect_n).to_dict("records"):
        pair = load_pair_klines(
            kline_dir=kline_dir,
            leg1=str(row["leg1"]),
            leg2=str(row["leg2"]),
            interval=str(data_cfg.get("interval", "15m")),
            start=data_cfg.get("start"),
            end=data_cfg.get("end"),
        )
        features = build_pair_features(PairKlines(pair.leg1, pair.leg2, pair.frame), feature_cfg)
        cutoff = max(1, int(len(features) * selection_ratio))
        metrics, _equity, _trades = backtest_gate(
            features.iloc[:cutoff],
            strategy=strategy,
            costs=costs,
            collect_details=False,
        )
        row.update(
            {
                "selection_return": metrics.get("total_return", 0.0),
                "selection_sharpe": metrics.get("sharpe", 0.0),
                "selection_max_drawdown": metrics.get("max_drawdown", 0.0),
                "selection_trades": metrics.get("closed_trades", 0),
                "selection_win_rate": metrics.get("win_rate", 0.0),
                "selection_stop_rate": metrics.get("stop_rate", 0.0),
            }
        )
        row["screen_score"] = (
            float(row["preliminary_score"])
            + 1.25 * float(np.clip(row["selection_sharpe"], -3.0, 3.0))
            + 60.0 * float(row["selection_return"])
            + 10.0 * float(row["selection_max_drawdown"])
            - 0.5 * float(row["selection_stop_rate"])
        )
        enriched.append(row)

    out = pd.DataFrame(enriched)
    if out.empty:
        return out
    return out.sort_values("screen_score", ascending=False).reset_index(drop=True)


def write_mining_config(config: dict[str, Any], ranked: pd.DataFrame, output_config: Path, top_n: int) -> None:
    selected = ranked.head(top_n)
    out_config = dict(config)
    out_config["data"] = dict(config["data"])
    out_config["data"].pop("leg1", None)
    out_config["data"].pop("leg2", None)
    out_config["data"]["pairs"] = [[row["leg1"], row["leg2"]] for _, row in selected.iterrows()]
    out_config["run"] = dict(config.get("run", {}))
    default_run_id = f"{out_config['run'].get('run_id', 'screen')}_auto"
    out_config["run"]["run_id"] = str(out_config["run"].get("auto_run_id", default_run_id))
    output_config.parent.mkdir(parents=True, exist_ok=True)
    output_config.write_text(yaml.safe_dump(out_config, sort_keys=False), encoding="utf-8")


def run_pair_screen(
    config: dict[str, Any],
    config_file: Path,
    output_csv: Path | None,
    output_config: Path | None,
    top_n: int | None,
) -> tuple[pd.DataFrame, Path, Path]:
    base_dir = config_file.parent.parent
    data_cfg = config["data"]
    screen_cfg = config.get("screen", {})
    interval = str(data_cfg.get("interval", "15m"))
    kline_dir = project_path(data_cfg["kline_dir"], base_dir)
    symbols = [str(item) for item in screen_cfg.get("symbols", [])]
    if not symbols:
        symbols = list_available_symbols(kline_dir, interval)

    matrix = load_close_matrix(
        kline_dir=kline_dir,
        symbols=symbols,
        interval=interval,
        start=data_cfg.get("start"),
        end=data_cfg.get("end"),
    )
    preliminary = preliminary_pair_rows(matrix, config)
    ranked = add_selection_backtests(preliminary, config, base_dir)
    if top_n is None:
        top_n = int(screen_cfg.get("top_n", 12))

    run_cfg = config.get("run", {})
    out_root = project_path(run_cfg.get("output_dir", "outputs"), base_dir) / str(run_cfg.get("run_id", "screen"))
    out_root.mkdir(parents=True, exist_ok=True)
    if output_csv is None:
        output_csv = out_root / "pair_screen.csv"
    if output_config is None:
        output_config = config_file.parent / f"{run_cfg.get('run_id', 'screen')}_auto_pairs.yaml"
    output_csv = output_csv.resolve()
    output_config = output_config.resolve()
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    ranked.to_csv(output_csv, index=False)
    write_mining_config(config, ranked, output_config, top_n=top_n)
    return ranked, output_csv, output_config
