$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
& (Join-Path $Root "RUN_PAPER_TRADING_1MONTH.ps1") -Once
