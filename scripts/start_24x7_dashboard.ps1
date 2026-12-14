# One-Click Launcher: Strictly Read-Only 24/7 Accuracy/CLV Tracker + Live Web Dashboard
# Uses ZERO API keys, imports ZERO order code, and NEVER places live orders.

$ProjectRoot = Split-Path -Parent $PSScriptRoot
Set-Location $ProjectRoot

$VenvPy = Join-Path $ProjectRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $VenvPy)) {
    Write-Error "Virtual environment not found at $VenvPy. Run python -m venv .venv first."
    exit 1
}

# Guarantee live trading env var is UNSET inside this read-only monitoring session
Remove-Item Env:\POLYMARKET_LIVE_TRADING -ErrorAction SilentlyContinue
$env:PYTHONPATH = "src"

Write-Host "Starting Read-Only 24/7 Model Accuracy/CLV Daemon + Live Dashboard on http://127.0.0.1:8787 ..." -ForegroundColor Cyan
& $VenvPy -m betting_analyst.daemon_24x7 --with-dashboard --port 8787 --open
