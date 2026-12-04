# Set up the Windows Python environment for the desktop app and CLI.

$ErrorActionPreference = "Stop"

Write-Host "--- Garmin Mosaic Setup Script ---" -ForegroundColor Cyan

$venvDir = Join-Path $PSScriptRoot ".venv"
$venvPython = Join-Path $venvDir "Scripts\python.exe"
$requirements = Join-Path $PSScriptRoot "requirements.txt"

if (-not (Test-Path -LiteralPath $venvPython -PathType Leaf)) {
    if (-not (Get-Command python -ErrorAction SilentlyContinue)) {
        Write-Host "[ERROR] Install Python and add it to PATH, then rerun setup." -ForegroundColor Red
        exit 1
    }
    Write-Host "Creating virtual environment in $venvDir..." -ForegroundColor Yellow
    python -m venv $venvDir
    if ($LASTEXITCODE -ne 0 -or -not (Test-Path -LiteralPath $venvPython -PathType Leaf)) {
        Write-Host "[ERROR] Failed to create virtual environment." -ForegroundColor Red
        exit 1
    }
}

Write-Host "Installing dependencies from requirements.txt..." -ForegroundColor Yellow
& $venvPython -m pip install --upgrade pip
if ($LASTEXITCODE -ne 0) {
    Write-Host "[ERROR] Failed to upgrade pip." -ForegroundColor Red
    exit 1
}

& $venvPython -m pip install -r $requirements
if ($LASTEXITCODE -ne 0) {
    Write-Host "[ERROR] Dependency installation failed." -ForegroundColor Red
    exit 1
}

try {
    & $venvPython -c "import tkinter as tk; root = tk.Tk(); root.withdraw(); root.destroy()" 2>$null
    $guiReady = $LASTEXITCODE -eq 0
} catch {
    $guiReady = $false
}

Write-Host "[OK] Environment ready. Run from $PSScriptRoot" -ForegroundColor Green
if ($guiReady) {
    Write-Host "Desktop app: .\.venv\Scripts\python.exe .\garmin_mosaic_gui.py"
} else {
    Write-Warning "The desktop app needs a working Tk window. Run setup in a desktop session with Python's Tcl/Tk and IDLE feature installed."
}
Write-Host "CLI: .\.venv\Scripts\python.exe .\garmin_mosaic.py survey.RSD"
exit 0
