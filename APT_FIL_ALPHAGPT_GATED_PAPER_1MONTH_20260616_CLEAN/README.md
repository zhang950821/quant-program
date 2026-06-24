# APT/FIL AlphaGPT Paper Trading Package

This package runs a local paper-trading monitor for the APTUSDT/FILUSDT AlphaGPT pair strategy.

It does not place real orders. It only downloads public Binance USD-M futures klines and simulates strategy signals, trades, equity, and PnL.

## Quick Start

Open PowerShell in this folder and run:

```powershell
powershell -ExecutionPolicy Bypass -File .\RUN_PAPER_TRADING_1MONTH.ps1
```

The first run creates a local `.venv`, installs Python dependencies, downloads historical klines, and starts refreshing status every 15 minutes.
The default package downloads about 365 days of APT/FIL 15m history so the monthly validation gate has enough context.

To run one update and exit:

```powershell
powershell -ExecutionPolicy Bypass -File .\RUN_ONCE_UPDATE.ps1
```

To open the latest status file:

```powershell
powershell -ExecutionPolicy Bypass -File .\OPEN_STATUS.ps1
```

## Output Files

The main outputs are written to:

```text
outputs\live_apt_fil_alphagpt_1month\
```

Important files:

```text
STATUS.txt           human-readable latest status
paper_summary.json   machine-readable metrics and current state
paper_trades.csv     closed trade log
paper_equity.csv     equity curve
monthly_gate.csv     monthly validation-gate decisions
REPORT.md            raw summary report
ERROR.log            traceback if a refresh fails
```

## Default Mode

By default, the script runs `rolling_window` mode:

- It simulates the latest 30 days of paper trading.
- It refreshes every 15 minutes.
- This lets a new user immediately see trade count, PnL, current position, and latest signal.

To start a clean forward-only 30-day paper from the first launch:

```powershell
powershell -ExecutionPolicy Bypass -File .\RUN_PAPER_TRADING_1MONTH.ps1 -StartMode forward -Reset
```

Forward mode writes its start and end timestamps into:

```text
outputs\live_apt_fil_alphagpt_1month\live_state.json
```

## Strategy Settings

The default strategy config is:

```text
configs\paper_apt_fil_live_1month.yaml
```

Current settings:

- Pair: APTUSDT / FILUSDT
- Interval: 15m
- Formula: `NEG(f_abs_z)`
- Threshold: `-2.103126228204294`
- Gross notional: 3000
- Entry z: 2.0
- Exit z: 0.3
- Stop z: 3.5
- Max holding bars: 72
- Costs: 4 bps taker fee, 2 bps slippage, 2 bps bid-ask spread
- Monthly gate: enabled; each month is tradable only if the prior validation period passes return, Sharpe, drawdown, and trade-count checks

If the latest signal says `monthly_gate_blocked`, the strategy is deliberately not opening new trades for that month.

## Requirements

- Windows PowerShell
- Python 3.11 or newer recommended
- Internet access to `https://fapi.binance.com`

If Binance public API is unavailable from the user's network, data download will fail and `ERROR.log` will show the reason.

## Stop

Press `Ctrl+C` in the running PowerShell window.
