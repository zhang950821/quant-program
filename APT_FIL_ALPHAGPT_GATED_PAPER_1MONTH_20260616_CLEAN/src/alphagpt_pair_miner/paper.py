from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any
from urllib.parse import urlencode
from urllib.request import urlopen

import numpy as np
import pandas as pd

from .backtest import CostConfig, StrategyConfig, backtest_gate, entry_filters_pass, summarize_fast
from .config import project_path
from .data import load_pair_klines, load_symbol_klines
from .features import build_pair_features
from .miner import score_metrics
from .walk_forward import optional_float, parse_simple_formula, split_history, validation_gate_blocks


BINANCE_FAPI_URL = "https://fapi.binance.com"


def run_paper(config: dict[str, Any], config_file: Path) -> tuple[dict[str, Any], Path]:
    base_dir = config_file.parent.parent
    run_cfg = config.get("run", {})
    data_cfg = config["data"]
    feature_cfg = config.get("features", {})
    strategy_cfg = config.get("strategy", {})
    costs_cfg = config.get("costs", {})
    fixed_cfg = config.get("fixed_strategy", {})
    paper_cfg = config.get("paper", {})

    kline_dir = project_path(data_cfg["kline_dir"], base_dir)
    leg1 = str(data_cfg["leg1"])
    leg2 = str(data_cfg["leg2"])
    interval = str(data_cfg.get("interval", "15m"))
    download_cfg = paper_cfg.get("download", {})
    if bool(download_cfg.get("enabled", True)):
        bootstrap_days = int(download_cfg.get("bootstrap_days", 120))
        update_symbol_klines(kline_dir, leg1, interval, bootstrap_days=bootstrap_days)
        update_symbol_klines(kline_dir, leg2, interval, bootstrap_days=bootstrap_days)

    pair = load_pair_klines(
        kline_dir=kline_dir,
        leg1=leg1,
        leg2=leg2,
        interval=interval,
        start=data_cfg.get("start"),
        end=data_cfg.get("end"),
    )
    frame = build_pair_features(pair, feature_cfg)
    paper_start = pd.Timestamp(paper_cfg["start"]).tz_convert("UTC")
    paper_frame = frame.loc[paper_start:].copy()
    if len(paper_frame) < 2:
        raise RuntimeError(f"Not enough paper bars after {paper_start}.")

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
    formula = str(fixed_cfg.get("formula", "NEG(f_abs_z)"))
    node = parse_simple_formula(formula)
    alpha_score = node.evaluate(frame).replace([np.inf, -np.inf], np.nan).reindex(paper_frame.index)
    threshold = float(fixed_cfg["threshold"])
    monthly_gate_cfg = dict(paper_cfg.get("monthly_gate", {}))
    if bool(monthly_gate_cfg.get("enabled", False)):
        result = simulate_monthly_gated_paper(
            frame=frame,
            paper_frame=paper_frame,
            strategy=strategy,
            costs=costs,
            node=node,
            fallback_threshold=threshold,
            config=monthly_gate_cfg,
            leg1=leg1,
            leg2=leg2,
        )
    else:
        result = simulate_paper(
            paper_frame,
            strategy=strategy,
            costs=costs,
            alpha_score=alpha_score,
            alpha_threshold=threshold,
            leg1=leg1,
            leg2=leg2,
        )
    summary = {
        "formula": formula,
        "threshold": threshold,
        "paper_start": str(paper_frame.index.min()),
        "paper_end": str(paper_frame.index.max()),
        "bars": int(len(paper_frame)),
        "metrics": result["metrics"],
        "state": result["state"],
        "latest_signal": result["latest_signal"],
        "monthly_gate": result.get("monthly_gate", {}),
    }
    output_dir = project_path(run_cfg.get("output_dir", "outputs"), base_dir) / str(
        run_cfg.get("run_id", "paper")
    )
    write_paper_outputs(output_dir, summary, result, config)
    return summary, output_dir


def update_symbol_klines(kline_dir: Path, symbol: str, interval: str, bootstrap_days: int = 120) -> Path:
    path = Path(kline_dir) / symbol.upper() / f"{interval}.csv"
    existing = load_symbol_klines(kline_dir, symbol, interval) if path.exists() else pd.DataFrame()
    start = None
    desired_start = pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=int(bootstrap_days)) if bootstrap_days > 0 else None
    if not existing.empty:
        earliest = pd.Timestamp(existing.index.min()).tz_convert("UTC")
        if desired_start is not None and earliest > desired_start + interval_delta(interval):
            start = desired_start
        else:
            start = pd.Timestamp(existing.index.max()).tz_convert("UTC") + interval_delta(interval)
    elif bootstrap_days > 0:
        start = desired_start
    downloaded = download_closed_klines(symbol, interval, start=start)
    if downloaded.empty:
        return path
    out = downloaded if existing.empty else pd.concat([existing.reset_index(), downloaded], ignore_index=True)
    out["timestamp"] = pd.to_datetime(out["timestamp"], utc=True)
    if "close_time" in out:
        out["close_time"] = pd.to_datetime(out["close_time"], utc=True)
    out = out.sort_values("timestamp").drop_duplicates("timestamp", keep="last")
    path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(path, index=False)
    return path


def download_closed_klines(
    symbol: str,
    interval: str,
    start: pd.Timestamp | None = None,
    limit: int = 1500,
) -> pd.DataFrame:
    interval_ms = int(interval_delta(interval).total_seconds() * 1000)
    now = pd.Timestamp.now(tz="UTC")
    end_ms = int(now.timestamp() * 1000)
    start_ms = int(start.timestamp() * 1000) if start is not None else None
    frames: list[pd.DataFrame] = []
    cursor = start_ms
    while True:
        params: dict[str, Any] = {"symbol": symbol.upper(), "interval": interval, "limit": min(limit, 1500)}
        if cursor is not None:
            params["startTime"] = cursor
        raw = request_json("/fapi/v1/klines", params)
        frame = klines_to_frame(symbol, raw)
        if frame.empty:
            break
        frame = frame[pd.to_datetime(frame["close_time"], utc=True) <= now]
        if frame.empty:
            break
        frames.append(frame)
        last_ms = int(pd.Timestamp(frame["timestamp"].iloc[-1]).timestamp() * 1000)
        next_cursor = last_ms + interval_ms
        if len(frame) < min(limit, 1500) or next_cursor <= (cursor or 0) or next_cursor >= end_ms:
            break
        cursor = next_cursor
        time.sleep(0.05)
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True).sort_values("timestamp").drop_duplicates("timestamp", keep="last")


def request_json(path: str, params: dict[str, Any]) -> Any:
    url = f"{BINANCE_FAPI_URL}{path}?{urlencode(params)}"
    with urlopen(url, timeout=20) as response:
        return json.loads(response.read().decode("utf-8"))


def klines_to_frame(symbol: str, raw: list[list[Any]]) -> pd.DataFrame:
    if not raw:
        return pd.DataFrame()
    frame = pd.DataFrame(
        raw,
        columns=[
            "timestamp",
            "open",
            "high",
            "low",
            "close",
            "volume",
            "close_time",
            "quote_volume",
            "trades",
            "taker_buy_base",
            "taker_buy_quote",
            "ignore",
        ],
    ).drop(columns=["ignore"])
    frame["timestamp"] = pd.to_datetime(frame["timestamp"], unit="ms", utc=True)
    frame["close_time"] = pd.to_datetime(frame["close_time"], unit="ms", utc=True)
    frame["symbol"] = symbol.upper()
    numeric_cols = ["open", "high", "low", "close", "volume", "quote_volume", "taker_buy_base", "taker_buy_quote"]
    frame[numeric_cols] = frame[numeric_cols].astype(float)
    frame["trades"] = frame["trades"].astype(int)
    return frame[
        [
            "timestamp",
            "symbol",
            "open",
            "high",
            "low",
            "close",
            "volume",
            "close_time",
            "quote_volume",
            "trades",
            "taker_buy_base",
            "taker_buy_quote",
        ]
    ]


def simulate_paper(
    frame: pd.DataFrame,
    strategy: StrategyConfig,
    costs: CostConfig,
    alpha_score: pd.Series,
    alpha_threshold: float | pd.Series,
    leg1: str,
    leg2: str,
    allow_entry: pd.Series | None = None,
) -> dict[str, Any]:
    data = frame.copy()
    data["alpha_score"] = alpha_score.reindex(data.index)
    if isinstance(alpha_threshold, pd.Series):
        data["alpha_threshold"] = alpha_threshold.reindex(data.index).ffill().fillna(-np.inf)
    else:
        data["alpha_threshold"] = float(alpha_threshold)
    if allow_entry is None:
        data["allow_entry"] = True
    else:
        data["allow_entry"] = allow_entry.reindex(data.index).fillna(False).astype(bool)
    position = 0
    q1 = 0.0
    q2 = 0.0
    entry_idx = -1
    entry_price1 = 0.0
    entry_price2 = 0.0
    entry_z = 0.0
    entry_alpha = 0.0
    entry_timestamp: pd.Timestamp | None = None
    realized = 0.0
    trades: list[dict[str, Any]] = []
    equity_rows: list[dict[str, Any]] = []
    equity_values: list[float] = []
    timestamps = data.index
    open1 = data["open1"].to_numpy(dtype=float)
    open2 = data["open2"].to_numpy(dtype=float)
    close1 = data["close1"].to_numpy(dtype=float)
    close2 = data["close2"].to_numpy(dtype=float)
    beta_arr = data["beta"].to_numpy(dtype=float)
    z_arr = data["z"].to_numpy(dtype=float)
    alpha_arr = data["alpha_score"].to_numpy(dtype=float)
    alpha_arr = np.where(np.isfinite(alpha_arr), alpha_arr, -np.inf)
    threshold_arr = data["alpha_threshold"].to_numpy(dtype=float)
    threshold_arr = np.where(np.isfinite(threshold_arr), threshold_arr, np.inf)
    allow_arr = data["allow_entry"].to_numpy(dtype=bool)

    for i in range(0, len(data) - 1):
        timestamp = pd.Timestamp(timestamps[i])
        z = float(z_arr[i])
        alpha_value = float(alpha_arr[i])
        threshold_value = float(threshold_arr[i])

        if position != 0:
            exit_reason = exit_reason_for_position(position, z, i - entry_idx, strategy)
            if exit_reason:
                exit_price1 = float(open1[i + 1])
                exit_price2 = float(open2[i + 1])
                price_pnl = q1 * (exit_price1 - entry_price1) + q2 * (exit_price2 - entry_price2)
                exit_notional = abs(q1 * exit_price1) + abs(q2 * exit_price2)
                entry_notional = abs(q1 * entry_price1) + abs(q2 * entry_price2)
                cost = (entry_notional + exit_notional) * costs.one_way_bps / 10000.0
                net_pnl = price_pnl - cost
                realized += net_pnl
                trades.append(
                    {
                        "entry_timestamp": entry_timestamp,
                        "exit_timestamp": timestamps[i + 1],
                        "side": "long_spread" if position > 0 else "short_spread",
                        "entry_z": entry_z,
                        "exit_z": z,
                        "entry_alpha": entry_alpha,
                        "holding_bars": i - entry_idx,
                        "price_pnl": price_pnl,
                        "cost": cost,
                        "net_pnl": net_pnl,
                        "exit_reason": exit_reason,
                    }
                )
                position = 0
                q1 = 0.0
                q2 = 0.0
                entry_timestamp = None

        if (
            position == 0
            and abs(z) >= strategy.entry_z
            and alpha_value >= threshold_value
            and bool(allow_arr[i])
            and entry_filters_pass(data, i, strategy)
        ):
            beta = float(beta_arr[i])
            if np.isfinite(beta) and abs(beta) > 1e-8:
                position = -1 if z > 0 else 1
                beta_abs = max(abs(beta), 1e-8)
                leg1_notional = strategy.gross_notional / (1.0 + beta_abs)
                leg2_notional = strategy.gross_notional - leg1_notional
                entry_price1 = float(open1[i + 1])
                entry_price2 = float(open2[i + 1])
                q1 = position * leg1_notional / entry_price1
                q2 = -position * np.sign(beta) * leg2_notional / entry_price2
                entry_idx = i
                entry_z = z
                entry_alpha = alpha_value
                entry_timestamp = pd.Timestamp(timestamps[i + 1])

        unrealized = 0.0
        if position != 0:
            unrealized = q1 * (float(close1[i]) - entry_price1) + q2 * (float(close2[i]) - entry_price2)
        equity_value = strategy.initial_capital + realized + unrealized
        equity_values.append(equity_value)
        equity_rows.append(
            {
                "timestamp": timestamp,
                "equity": equity_value,
                "realized_pnl": realized,
                "unrealized_pnl": unrealized,
                "position": position,
            }
        )

    latest_signal = pending_signal(
        data.iloc[-1],
        position=position,
        entry_idx=entry_idx,
        current_idx=len(data) - 1,
        strategy=strategy,
        alpha_threshold=float(data["alpha_threshold"].iloc[-1]),
        allow_entry=bool(data["allow_entry"].iloc[-1]),
    )
    last_close1 = float(close1[-1])
    last_close2 = float(close2[-1])
    unrealized = 0.0
    if position != 0:
        unrealized = q1 * (last_close1 - entry_price1) + q2 * (last_close2 - entry_price2)
    state = {
        "position": int(position),
        "side": "flat" if position == 0 else ("long_spread" if position > 0 else "short_spread"),
        "quantity": {leg1: float(q1), leg2: float(q2)},
        "entry_timestamp": str(entry_timestamp) if entry_timestamp is not None else None,
        "entry_price": {leg1: float(entry_price1), leg2: float(entry_price2)} if position != 0 else {},
        "entry_z": float(entry_z) if position != 0 else None,
        "entry_alpha": float(entry_alpha) if position != 0 else None,
        "realized_pnl": float(realized),
        "unrealized_pnl": float(unrealized),
        "equity": float(strategy.initial_capital + realized + unrealized),
    }
    metrics = summarize_fast(strategy.initial_capital, equity_values, trades)
    return {
        "metrics": metrics,
        "equity": pd.DataFrame(equity_rows),
        "trades": pd.DataFrame(trades),
        "state": state,
        "latest_signal": latest_signal,
    }


def simulate_monthly_gated_paper(
    frame: pd.DataFrame,
    paper_frame: pd.DataFrame,
    strategy: StrategyConfig,
    costs: CostConfig,
    node: Any,
    fallback_threshold: float,
    config: dict[str, Any],
    leg1: str,
    leg2: str,
) -> dict[str, Any]:
    full_alpha = node.evaluate(frame).replace([np.inf, -np.inf], np.nan)
    threshold_series = pd.Series(float(fallback_threshold), index=paper_frame.index)
    allow_entry = pd.Series(False, index=paper_frame.index)
    rows: list[dict[str, Any]] = []
    gate_quantiles = [float(value) for value in config.get("gate_quantiles", [0.50, 0.65, 0.80])]
    validation_ratio = float(config.get("validation_ratio", 0.25))
    min_train_bars = int(config.get("min_train_bars", 8000))
    min_validation_bars = int(config.get("min_validation_bars", 1500))
    min_trades = int(config.get("min_trades", 10))
    score_config = dict(config.get("score", {}))
    validation_gate = dict(config.get("validation_gate", {}))

    first_month = paper_frame.index.min().replace(day=1, hour=0, minute=0, second=0, microsecond=0)
    last_month = paper_frame.index.max().replace(day=1, hour=0, minute=0, second=0, microsecond=0)
    for month_start in pd.date_range(first_month, last_month, freq="MS", tz="UTC"):
        month_end = month_start + pd.DateOffset(months=1)
        month_mask = (paper_frame.index >= month_start) & (paper_frame.index < month_end)
        if not bool(month_mask.any()):
            continue
        historical = frame.loc[: month_start - pd.Timedelta(nanoseconds=1)]
        row: dict[str, Any] = {
            "month_start": str(month_start),
            "month_end": str(month_end),
            "threshold": float(fallback_threshold),
            "allow_entry": False,
            "status": "blocked",
        }
        if historical.empty:
            row["status"] = "no_history"
            rows.append(row)
            continue
        train, validation = split_history(historical, validation_ratio)
        row["train_rows"] = int(len(train))
        row["validation_rows"] = int(len(validation))
        if len(train) < min_train_bars or len(validation) < min_validation_bars:
            row["status"] = "insufficient_history"
            rows.append(row)
            continue

        train_score = full_alpha.reindex(train.index)
        validation_score = full_alpha.reindex(validation.index)
        candidate_scores = train_score[train["z"].abs() >= strategy.entry_z].dropna()
        if candidate_scores.empty:
            row["status"] = "no_candidate_scores"
            rows.append(row)
            continue

        best: tuple[float, float, float, dict[str, Any]] | None = None
        for quantile in gate_quantiles:
            threshold = float(candidate_scores.quantile(quantile))
            validation_metrics, _validation_equity, _validation_trades = backtest_gate(
                validation,
                strategy=strategy,
                costs=costs,
                alpha_score=validation_score,
                alpha_threshold=threshold,
                collect_details=False,
            )
            fitness = score_metrics(validation_metrics, min_trades, 0.0, score_config)
            if best is None or fitness > best[0]:
                best = (float(fitness), float(quantile), threshold, validation_metrics)
        if best is None:
            row["status"] = "no_valid_threshold"
            rows.append(row)
            continue

        fitness, gate_quantile, threshold, validation_metrics = best
        blocked = validation_gate_blocks(
            {
                "total_return": float(validation_metrics.get("total_return", 0.0)),
                "sharpe": float(validation_metrics.get("sharpe", 0.0)),
                "max_drawdown": float(validation_metrics.get("max_drawdown", 0.0)),
                "closed_trades": int(validation_metrics.get("closed_trades", 0)),
            },
            validation_gate,
        )
        threshold_series.loc[month_mask] = threshold
        allow_entry.loc[month_mask] = not blocked
        row.update(
            {
                "status": "validation_gate_block" if blocked else "ok",
                "allow_entry": bool(not blocked),
                "gate_quantile": gate_quantile,
                "threshold": threshold,
                "validation_fitness": fitness,
                "validation_return": float(validation_metrics.get("total_return", 0.0)),
                "validation_sharpe": float(validation_metrics.get("sharpe", 0.0)),
                "validation_max_drawdown": float(validation_metrics.get("max_drawdown", 0.0)),
                "validation_trades": int(validation_metrics.get("closed_trades", 0)),
            }
        )
        rows.append(row)

    paper_alpha = full_alpha.reindex(paper_frame.index)
    result = simulate_paper(
        paper_frame,
        strategy=strategy,
        costs=costs,
        alpha_score=paper_alpha,
        alpha_threshold=threshold_series,
        allow_entry=allow_entry,
        leg1=leg1,
        leg2=leg2,
    )
    gate_frame = pd.DataFrame(rows)
    result["monthly_gate"] = {
        "enabled": True,
        "allowed_months": int(gate_frame["allow_entry"].sum()) if not gate_frame.empty and "allow_entry" in gate_frame else 0,
        "blocked_months": int((~gate_frame["allow_entry"].astype(bool)).sum())
        if not gate_frame.empty and "allow_entry" in gate_frame
        else 0,
    }
    result["monthly_gate_frame"] = gate_frame
    return result


def pending_signal(
    latest: pd.Series,
    position: int,
    entry_idx: int,
    current_idx: int,
    strategy: StrategyConfig,
    alpha_threshold: float | pd.Series,
    allow_entry: bool = True,
) -> dict[str, Any]:
    z = float(latest["z"])
    alpha_value = float(latest["alpha_score"]) if np.isfinite(float(latest["alpha_score"])) else float("-inf")
    if position != 0:
        reason = exit_reason_for_position(position, z, current_idx - entry_idx, strategy)
        return {
            "timestamp": str(latest.name),
            "action": "exit_next_open" if reason else "hold",
            "reason": reason or "hold_position",
            "z": z,
            "alpha_score": alpha_value,
        }
    if not allow_entry:
        return {
            "timestamp": str(latest.name),
            "action": "none",
            "reason": "monthly_gate_blocked",
            "z": z,
            "alpha_score": alpha_value,
        }
    if abs(z) >= strategy.entry_z and alpha_value >= float(alpha_threshold) and entry_filters_pass(
        latest.to_frame().T,
        0,
        strategy,
    ):
        return {
            "timestamp": str(latest.name),
            "action": "enter_next_open",
            "side": "short_spread" if z > 0 else "long_spread",
            "reason": "entry_short_spread" if z > 0 else "entry_long_spread",
            "z": z,
            "alpha_score": alpha_value,
        }
    return {
        "timestamp": str(latest.name),
        "action": "none",
        "reason": "entry_gate_blocked" if abs(z) >= strategy.entry_z else "no_entry",
        "z": z,
        "alpha_score": alpha_value,
    }


def exit_reason_for_position(position: int, z: float, held: int, strategy: StrategyConfig) -> str:
    if abs(z) <= strategy.exit_z:
        return "exit_z"
    if position < 0 and z >= strategy.stop_z:
        return "stop_z"
    if position > 0 and z <= -strategy.stop_z:
        return "stop_z"
    if held >= strategy.max_holding_bars:
        return "time_stop"
    return ""


def interval_delta(interval: str) -> pd.Timedelta:
    unit = interval[-1]
    value = int(interval[:-1])
    if unit == "m":
        return pd.Timedelta(minutes=value)
    if unit == "h":
        return pd.Timedelta(hours=value)
    if unit == "d":
        return pd.Timedelta(days=value)
    raise ValueError(f"Unsupported interval: {interval}")


def write_paper_outputs(
    output_dir: Path,
    summary: dict[str, Any],
    result: dict[str, Any],
    config: dict[str, Any],
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "paper_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, default=str)
    with (output_dir / "config_snapshot.json").open("w", encoding="utf-8") as f:
        json.dump(config, f, indent=2, default=str)
    result["equity"].to_csv(output_dir / "paper_equity.csv", index=False)
    result["trades"].to_csv(output_dir / "paper_trades.csv", index=False)
    if "monthly_gate_frame" in result:
        result["monthly_gate_frame"].to_csv(output_dir / "monthly_gate.csv", index=False)
    write_paper_report(output_dir, summary)


def write_paper_report(output_dir: Path, summary: dict[str, Any]) -> None:
    lines = ["# AlphaGPT Paper Trading Report", ""]
    lines.append("```json")
    lines.append(json.dumps(summary, indent=2, default=str))
    lines.append("```")
    (output_dir / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
