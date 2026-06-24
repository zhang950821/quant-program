from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class StrategyConfig:
    initial_capital: float = 10000.0
    gross_notional: float = 3000.0
    entry_z: float = 2.0
    exit_z: float = 0.3
    stop_z: float = 3.5
    max_holding_bars: int = 96
    min_zero_cross_count: float | None = None
    max_abs_trend_gap: float | None = None
    max_beta_drift: float | None = None
    max_spread_vol: float | None = None


@dataclass(frozen=True)
class CostConfig:
    taker_fee_bps: float = 4.0
    slippage_bps: float = 2.0
    slippage_stress_bps_per_leg: float = 0.0
    bid_ask_spread_bps: float = 2.0

    @property
    def one_way_bps(self) -> float:
        return (
            float(self.taker_fee_bps)
            + float(self.slippage_bps)
            + float(self.slippage_stress_bps_per_leg)
            + float(self.bid_ask_spread_bps) / 2.0
        )


def backtest_gate(
    frame: pd.DataFrame,
    strategy: StrategyConfig,
    costs: CostConfig,
    alpha_score: pd.Series | None = None,
    alpha_threshold: float | None = None,
    collect_details: bool = True,
) -> tuple[dict[str, Any], pd.DataFrame, pd.DataFrame]:
    data = frame.copy()
    if alpha_score is not None:
        data["alpha_score"] = alpha_score.reindex(data.index)
    else:
        data["alpha_score"] = np.inf
    if alpha_threshold is None:
        alpha_threshold = -np.inf

    position = 0
    q1 = 0.0
    q2 = 0.0
    entry_idx = -1
    entry_price1 = 0.0
    entry_price2 = 0.0
    entry_z = 0.0
    entry_alpha = 0.0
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

    for i in range(0, len(data) - 1):
        timestamp = timestamps[i]
        z = float(z_arr[i])
        alpha_value = float(alpha_arr[i])

        if position != 0:
            exit_reason = ""
            held = i - entry_idx
            if abs(z) <= strategy.exit_z:
                exit_reason = "exit_z"
            elif position < 0 and z >= strategy.stop_z:
                exit_reason = "stop_z"
            elif position > 0 and z <= -strategy.stop_z:
                exit_reason = "stop_z"
            elif held >= strategy.max_holding_bars:
                exit_reason = "time_stop"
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
                        "entry_timestamp": timestamps[entry_idx + 1],
                        "exit_timestamp": timestamps[i + 1],
                        "side": "long_spread" if position > 0 else "short_spread",
                        "entry_z": entry_z,
                        "exit_z": z,
                        "entry_alpha": entry_alpha,
                        "holding_bars": held,
                        "price_pnl": price_pnl,
                        "cost": cost,
                        "net_pnl": net_pnl,
                        "exit_reason": exit_reason,
                    }
                )
                position = 0
                q1 = 0.0
                q2 = 0.0

        if (
            position == 0
            and abs(z) >= strategy.entry_z
            and alpha_value >= alpha_threshold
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

        unrealized = 0.0
        if position != 0:
            unrealized = q1 * (float(close1[i]) - entry_price1) + q2 * (float(close2[i]) - entry_price2)
        equity_value = strategy.initial_capital + realized + unrealized
        equity_values.append(equity_value)
        if collect_details:
            equity_rows.append(
                {
                    "timestamp": timestamp,
                    "equity": equity_value,
                    "realized_pnl": realized,
                    "unrealized_pnl": unrealized,
                    "position": position,
                }
            )

    if position != 0:
        timestamp = timestamps[-1]
        price_pnl = q1 * (float(close1[-1]) - entry_price1) + q2 * (float(close2[-1]) - entry_price2)
        exit_notional = abs(q1 * float(close1[-1])) + abs(q2 * float(close2[-1]))
        entry_notional = abs(q1 * entry_price1) + abs(q2 * entry_price2)
        cost = (entry_notional + exit_notional) * costs.one_way_bps / 10000.0
        net_pnl = price_pnl - cost
        realized += net_pnl
        trades.append(
            {
                "entry_timestamp": timestamps[entry_idx + 1],
                "exit_timestamp": timestamps[-1],
                "side": "long_spread" if position > 0 else "short_spread",
                "entry_z": entry_z,
                "exit_z": float(z_arr[-1]),
                "entry_alpha": entry_alpha,
                "holding_bars": len(data) - 1 - entry_idx,
                "price_pnl": price_pnl,
                "cost": cost,
                "net_pnl": net_pnl,
                "exit_reason": "forced_end",
            }
        )
        equity_value = strategy.initial_capital + realized
        equity_values.append(equity_value)
        if collect_details:
            equity_rows.append(
                {
                    "timestamp": timestamp,
                    "equity": equity_value,
                    "realized_pnl": realized,
                    "unrealized_pnl": 0.0,
                    "position": 0,
                }
            )

    metrics = summarize_fast(strategy.initial_capital, equity_values, trades)
    equity = pd.DataFrame(equity_rows) if collect_details else pd.DataFrame()
    trades_df = pd.DataFrame(trades) if collect_details else pd.DataFrame()
    return metrics, equity, trades_df


def entry_filters_pass(data: pd.DataFrame, row_index: int, strategy: StrategyConfig) -> bool:
    if strategy.min_zero_cross_count is not None:
        if not _passes_minimum(data, "zero_cross_count", row_index, float(strategy.min_zero_cross_count)):
            return False
    if strategy.max_abs_trend_gap is not None:
        if not _passes_abs_maximum(data, "trend_gap", row_index, float(strategy.max_abs_trend_gap)):
            return False
    if strategy.max_beta_drift is not None:
        if not _passes_maximum(data, "beta_drift", row_index, float(strategy.max_beta_drift)):
            return False
    if strategy.max_spread_vol is not None:
        if not _passes_maximum(data, "spread_vol", row_index, float(strategy.max_spread_vol)):
            return False
    return True


def _passes_minimum(data: pd.DataFrame, column: str, row_index: int, threshold: float) -> bool:
    if column not in data:
        return False
    value = float(data[column].iloc[row_index])
    return bool(np.isfinite(value) and value >= threshold)


def _passes_maximum(data: pd.DataFrame, column: str, row_index: int, threshold: float) -> bool:
    if column not in data:
        return False
    value = float(data[column].iloc[row_index])
    return bool(np.isfinite(value) and value <= threshold)


def _passes_abs_maximum(data: pd.DataFrame, column: str, row_index: int, threshold: float) -> bool:
    if column not in data:
        return False
    value = float(data[column].iloc[row_index])
    return bool(np.isfinite(value) and abs(value) <= threshold)


def summarize_fast(initial_capital: float, equity_values: list[float], trades: list[dict[str, Any]]) -> dict[str, Any]:
    if not equity_values:
        return {
            "final_equity": initial_capital,
            "total_return": 0.0,
            "sharpe": 0.0,
            "max_drawdown": 0.0,
            "closed_trades": 0,
            "win_rate": 0.0,
            "profit_factor": 0.0,
            "cost_drag": 0.0,
            "stop_rate": 0.0,
        }
    curve = np.asarray(equity_values, dtype=float)
    prev = np.r_[initial_capital, curve[:-1]]
    returns = np.divide(curve - prev, prev, out=np.zeros_like(curve), where=np.abs(prev) > 1e-12)
    bar_count = max(len(returns), 1)
    annualization = min(35040.0, float(bar_count))
    vol = float(returns.std() * np.sqrt(annualization))
    ann_return = float((curve[-1] / initial_capital) ** (annualization / bar_count) - 1.0)
    sharpe = ann_return / vol if vol > 1e-12 else 0.0
    running_max = np.maximum.accumulate(curve)
    drawdown = curve / running_max - 1.0
    pnl = np.asarray([float(row["net_pnl"]) for row in trades], dtype=float)
    if pnl.size:
        wins = float(pnl[pnl > 0].sum())
        losses = float(-pnl[pnl < 0].sum())
        win_rate = float((pnl > 0).mean())
        profit_factor = wins / losses if losses > 1e-12 else float(99.0 if wins > 0 else 0.0)
        gross = float(sum(abs(float(row["price_pnl"])) for row in trades))
        cost = float(sum(float(row["cost"]) for row in trades))
        cost_drag = cost / gross if gross > 1e-12 else 0.0
        stop_rate = float(sum(str(row["exit_reason"]) == "stop_z" for row in trades) / len(trades))
        net_pnl = float(pnl.sum())
    else:
        win_rate = 0.0
        profit_factor = 0.0
        cost_drag = 0.0
        stop_rate = 0.0
        net_pnl = 0.0
    return {
        "final_equity": float(curve[-1]),
        "total_pnl": net_pnl,
        "total_return": float(curve[-1] / initial_capital - 1.0),
        "annualized_return": ann_return,
        "sharpe": float(sharpe),
        "max_drawdown": float(drawdown.min()),
        "closed_trades": int(len(trades)),
        "win_rate": win_rate,
        "profit_factor": profit_factor,
        "cost_drag": cost_drag,
        "stop_rate": stop_rate,
    }


def summarize(initial_capital: float, equity: pd.DataFrame, trades: pd.DataFrame) -> dict[str, Any]:
    if equity.empty:
        return {
            "final_equity": initial_capital,
            "total_return": 0.0,
            "sharpe": 0.0,
            "max_drawdown": 0.0,
            "closed_trades": 0,
            "win_rate": 0.0,
            "profit_factor": 0.0,
            "cost_drag": 0.0,
            "stop_rate": 0.0,
        }
    curve = equity["equity"].astype(float)
    returns = curve.pct_change().replace([np.inf, -np.inf], np.nan).fillna(0.0)
    bar_count = max(len(returns), 1)
    annualization = min(35040.0, float(bar_count))
    vol = float(returns.std(ddof=0) * np.sqrt(annualization))
    ann_return = float((curve.iloc[-1] / initial_capital) ** (annualization / bar_count) - 1.0)
    sharpe = ann_return / vol if vol > 1e-12 else 0.0
    drawdown = curve / curve.cummax() - 1.0
    closed = int(len(trades))
    if trades.empty:
        win_rate = 0.0
        profit_factor = 0.0
        cost_drag = 0.0
        stop_rate = 0.0
        net_pnl = 0.0
    else:
        pnl = trades["net_pnl"].astype(float)
        wins = pnl[pnl > 0].sum()
        losses = -pnl[pnl < 0].sum()
        win_rate = float((pnl > 0).mean())
        profit_factor = float(wins / losses) if losses > 1e-12 else float(99.0 if wins > 0 else 0.0)
        gross = trades["price_pnl"].astype(float).abs().sum()
        cost = trades["cost"].astype(float).sum()
        cost_drag = float(cost / gross) if gross > 1e-12 else 0.0
        stop_rate = float((trades["exit_reason"].astype(str) == "stop_z").mean())
        net_pnl = float(pnl.sum())
    return {
        "final_equity": float(curve.iloc[-1]),
        "total_pnl": net_pnl,
        "total_return": float(curve.iloc[-1] / initial_capital - 1.0),
        "annualized_return": ann_return,
        "sharpe": float(sharpe),
        "max_drawdown": float(drawdown.min()),
        "closed_trades": closed,
        "win_rate": win_rate,
        "profit_factor": profit_factor,
        "cost_drag": cost_drag,
        "stop_rate": stop_rate,
    }
