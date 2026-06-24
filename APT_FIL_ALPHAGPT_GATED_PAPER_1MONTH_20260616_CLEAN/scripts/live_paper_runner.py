from __future__ import annotations

import argparse
import json
import time
import traceback
from pathlib import Path
from typing import Any

import pandas as pd

from alphagpt_pair_miner.config import load_config, project_path
from alphagpt_pair_miner.paper import run_paper


def main() -> int:
    parser = argparse.ArgumentParser(description="Run and monitor the APT/FIL AlphaGPT paper strategy.")
    parser.add_argument("--config", required=True, help="YAML config path")
    parser.add_argument("--once", action="store_true", help="run one refresh and exit")
    parser.add_argument("--reset", action="store_true", help="reset forward-mode state")
    parser.add_argument("--start-mode", choices=["rolling_window", "forward"], help="override live.start_mode")
    args = parser.parse_args()

    config_file = Path(args.config).resolve()
    config = load_config(config_file)
    live_cfg = dict(config.get("live", {}))
    if args.start_mode:
        live_cfg["start_mode"] = args.start_mode
    mode = str(live_cfg.get("start_mode", "rolling_window"))
    refresh_seconds = int(live_cfg.get("refresh_seconds", 900))

    output_dir = paper_output_dir(config, config_file)
    output_dir.mkdir(parents=True, exist_ok=True)
    state_path = output_dir / "live_state.json"
    if args.reset and state_path.exists():
        state_path.unlink()

    while True:
        try:
            state = load_or_init_state(state_path, live_cfg, mode)
            paper_start = select_paper_start(state, live_cfg, mode)
            run_config = dict(config)
            run_config["paper"] = dict(config.get("paper", {}))
            run_config["paper"]["start"] = paper_start
            run_config["paper"]["download"] = dict(run_config["paper"].get("download", {}))
            run_config["paper"]["download"]["enabled"] = True

            summary, output_dir = run_paper(run_config, config_file)
            status_text = build_status(output_dir, summary, state, live_cfg, mode)
            (output_dir / "STATUS.txt").write_text(status_text, encoding="utf-8")
            print(status_text)
            print("")
            print(f"Next refresh in {refresh_seconds} seconds. Press Ctrl+C to stop.")
        except Exception as exc:  # pragma: no cover - operational monitor path
            output_dir.mkdir(parents=True, exist_ok=True)
            status_text = build_error_status(exc)
            (output_dir / "STATUS.txt").write_text(status_text, encoding="utf-8")
            (output_dir / "ERROR.log").write_text(traceback.format_exc(), encoding="utf-8")
            print(status_text)

        if args.once:
            break
        if mode == "forward" and forward_finished(state_path):
            print("Forward paper duration reached. Exiting.")
            break
        time.sleep(max(refresh_seconds, 30))
    return 0


def paper_output_dir(config: dict[str, Any], config_file: Path) -> Path:
    base_dir = config_file.parent.parent
    run_cfg = config.get("run", {})
    return project_path(run_cfg.get("output_dir", "outputs"), base_dir) / str(run_cfg.get("run_id", "paper"))


def load_or_init_state(state_path: Path, live_cfg: dict[str, Any], mode: str) -> dict[str, Any]:
    if state_path.exists():
        return json.loads(state_path.read_text(encoding="utf-8"))
    now = pd.Timestamp.now(tz="UTC")
    duration_days = float(live_cfg.get("duration_days", 30))
    start_offset_bars = int(live_cfg.get("forward_start_offset_bars", 2))
    interval_minutes = int(live_cfg.get("interval_minutes", 15))
    start = now - pd.Timedelta(minutes=interval_minutes * max(start_offset_bars, 0))
    state = {
        "mode": mode,
        "created_at_utc": str(now),
        "forward_start_utc": str(start),
        "forward_end_utc": str(start + pd.Timedelta(days=duration_days)),
    }
    state_path.write_text(json.dumps(state, indent=2), encoding="utf-8")
    return state


def select_paper_start(state: dict[str, Any], live_cfg: dict[str, Any], mode: str) -> str:
    if mode == "forward":
        return str(state["forward_start_utc"])
    window_days = float(live_cfg.get("window_days", 30))
    now = pd.Timestamp.now(tz="UTC")
    return str(now - pd.Timedelta(days=window_days))


def forward_finished(state_path: Path) -> bool:
    if not state_path.exists():
        return False
    state = json.loads(state_path.read_text(encoding="utf-8"))
    end = pd.Timestamp(state["forward_end_utc"]).tz_convert("UTC")
    return pd.Timestamp.now(tz="UTC") >= end


def build_status(
    output_dir: Path,
    summary: dict[str, Any],
    state: dict[str, Any],
    live_cfg: dict[str, Any],
    mode: str,
) -> str:
    metrics = summary["metrics"]
    current = summary["state"]
    signal = summary["latest_signal"]
    monthly_gate = summary.get("monthly_gate", {})
    trades = read_trades(output_dir / "paper_trades.csv")
    last_rows = int(live_cfg.get("status_trade_rows", 8))
    lines = [
        "APT/FIL AlphaGPT Paper Trading Status",
        "=" * 42,
        f"Updated UTC: {pd.Timestamp.now(tz='UTC')}",
        f"Mode: {mode}",
        f"Paper window: {summary.get('paper_start')} -> {summary.get('paper_end')}",
        f"Forward state: {state.get('forward_start_utc')} -> {state.get('forward_end_utc')}",
        "",
        "Performance",
        f"  Equity: {float(current.get('equity', 0.0)):.2f}",
        f"  Return: {float(metrics.get('total_return', 0.0)):.2%}",
        f"  Realized PnL: {float(current.get('realized_pnl', 0.0)):.2f}",
        f"  Unrealized PnL: {float(current.get('unrealized_pnl', 0.0)):.2f}",
        f"  Max drawdown: {float(metrics.get('max_drawdown', 0.0)):.2%}",
        f"  Sharpe: {float(metrics.get('sharpe', 0.0)):.3f}",
        "",
        "Trades",
        f"  Closed trades: {int(metrics.get('closed_trades', 0))}",
        f"  Win rate: {float(metrics.get('win_rate', 0.0)):.2%}",
        f"  Profit factor: {float(metrics.get('profit_factor', 0.0)):.3f}",
        f"  Stop rate: {float(metrics.get('stop_rate', 0.0)):.2%}",
        "",
        "Monthly Gate",
        f"  Enabled: {bool(monthly_gate.get('enabled', False))}",
        f"  Allowed months in window: {int(monthly_gate.get('allowed_months', 0))}",
        f"  Blocked months in window: {int(monthly_gate.get('blocked_months', 0))}",
        "",
        "Current Position",
        f"  Side: {current.get('side')}",
        f"  Entry time: {current.get('entry_timestamp')}",
        f"  Entry z: {current.get('entry_z')}",
        f"  Entry alpha: {current.get('entry_alpha')}",
        f"  Quantity: {json.dumps(current.get('quantity', {}), sort_keys=True)}",
        "",
        "Latest Signal",
        f"  Action: {signal.get('action')}",
        f"  Reason: {signal.get('reason')}",
        f"  z: {float(signal.get('z', 0.0)):.4f}",
        f"  alpha: {float(signal.get('alpha_score', 0.0)):.4f}",
        "",
        "Output Files",
        f"  {output_dir / 'STATUS.txt'}",
        f"  {output_dir / 'paper_summary.json'}",
        f"  {output_dir / 'paper_trades.csv'}",
        f"  {output_dir / 'paper_equity.csv'}",
        f"  {output_dir / 'monthly_gate.csv'}",
    ]
    if not trades.empty:
        lines.extend(["", f"Last {min(last_rows, len(trades))} Closed Trades"])
        lines.extend(format_trade_rows(trades.tail(last_rows)))
    return "\n".join(lines)


def build_error_status(exc: Exception) -> str:
    return "\n".join(
        [
            "APT/FIL AlphaGPT Paper Trading Status",
            "=" * 42,
            f"Updated UTC: {pd.Timestamp.now(tz='UTC')}",
            "Status: ERROR",
            f"Error: {type(exc).__name__}: {exc}",
            "The full traceback was written to ERROR.log.",
        ]
    )


def read_trades(path: Path) -> pd.DataFrame:
    if not path.exists() or path.stat().st_size == 0:
        return pd.DataFrame()
    return pd.read_csv(path)


def format_trade_rows(trades: pd.DataFrame) -> list[str]:
    rows = []
    keep = ["exit_timestamp", "side", "net_pnl", "exit_reason", "holding_bars"]
    for _, trade in trades.iterrows():
        values = []
        for col in keep:
            value = trade.get(col, "")
            if col == "net_pnl":
                value = f"{float(value):.2f}"
            values.append(str(value))
        rows.append("  " + " | ".join(values))
    return rows


if __name__ == "__main__":
    raise SystemExit(main())
