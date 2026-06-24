param(
    [ValidateSet("rolling_window", "forward")]
    [string]$StartMode = "rolling_window",
    [switch]$Once,
    [switch]$Reset
)

$ErrorActionPreference = "Stop"

$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $Root

$VenvPython = Join-Path $Root ".venv\Scripts\python.exe"
if (-not (Test-Path -LiteralPath $VenvPython)) {
    $Python = $null
    try {
        $Python = (Get-Command py -ErrorAction Stop).Source
        & $Python -3 -m venv (Join-Path $Root ".venv")
    } catch {
        $Python = (Get-Command python -ErrorAction Stop).Source
        & $Python -m venv (Join-Path $Root ".venv")
    }
}

& $VenvPython -m pip install --upgrade pip
& $VenvPython -m pip install -r (Join-Path $Root "requirements.txt")

$env:PYTHONPATH = Join-Path $Root "src"
$ArgsList = @(
    (Join-Path $Root "scripts\live_paper_runner.py"),
    "--config",
    (Join-Path $Root "configs\paper_apt_fil_live_1month.yaml"),
    "--start-mode",
    $StartMode
)
if ($Once) {
    $ArgsList += "--once"
}
if ($Reset) {
    $ArgsList += "--reset"
}

& $VenvPython @ArgsList
