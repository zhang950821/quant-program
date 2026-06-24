$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
$Status = Join-Path $Root "outputs\live_apt_fil_alphagpt_1month\STATUS.txt"
if (-not (Test-Path -LiteralPath $Status)) {
    Write-Host "STATUS.txt not found yet. Run RUN_ONCE_UPDATE.ps1 or RUN_PAPER_TRADING_1MONTH.ps1 first."
    exit 1
}
notepad.exe $Status
