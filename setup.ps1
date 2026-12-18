# One-time setup for SnapVanish: creates .venv, installs packages, downloads the model.
#   .\setup.ps1            creates .venv (recommended)
#   .\setup.ps1 -System    installs into the current Python instead
param(
    [switch]$System,
    [switch]$NoPause
)

$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

function Test-Python3 {
    param([string]$Exe, [string[]]$PreArgs = @())
    try {
        $out = & $Exe @PreArgs -c "import sys; print(sys.version_info[0])" 2>$null
        return ($LASTEXITCODE -eq 0 -and ($out -match '^3$'))
    } catch {
        return $false
    }
}

function Find-Python {
    # Prefer the 'python' on PATH (normally the version you use), then the 'py' launcher.
    $python = Get-Command python -ErrorAction SilentlyContinue
    if ($python -and (Test-Python3 $python.Source)) { return @($python.Source) }
    $py = Get-Command py -ErrorAction SilentlyContinue
    if ($py -and (Test-Python3 $py.Source @("-3"))) { return @($py.Source, "-3") }
    return $null
}

try {
    $base = @(Find-Python)
    if ($base.Count -eq 0 -or -not $base[0]) {
        Write-Host "Python was not found. Install Python 3.9 or newer from https://www.python.org/downloads/ and run setup.ps1 again." -ForegroundColor Red
        exit 1
    }
    $baseExe = [string]$base[0]
    $baseArgs = @()
    if ($base.Count -gt 1) { $baseArgs = @($base[1..($base.Count - 1)]) }

    $venvDir = Join-Path $PSScriptRoot ".venv"
    $venvPython = Join-Path $venvDir "Scripts\python.exe"

    if ($System) {
        $pythonExe = $baseExe
        $pythonArgs = $baseArgs
        Write-Host "Using the system Python (-System)." -ForegroundColor Cyan
    } else {
        if (-not (Test-Path $venvPython)) {
            Write-Host "[1/3] Creating virtual environment in .venv ..." -ForegroundColor Cyan
            & $baseExe @baseArgs -m venv $venvDir
            if ($LASTEXITCODE -ne 0) { throw "Could not create the virtual environment. Try running setup.ps1 -System." }
        } else {
            Write-Host "Using existing virtual environment .venv" -ForegroundColor Cyan
        }
        $pythonExe = $venvPython
        $pythonArgs = @()
    }

    Write-Host "[2/3] Installing Python packages (this can take a few minutes) ..." -ForegroundColor Cyan
    & $pythonExe @pythonArgs -m pip install --upgrade pip
    & $pythonExe @pythonArgs -m pip install -r requirements.txt
    if ($LASTEXITCODE -ne 0) {
        throw "Package installation failed. Check your internet connection and run setup.ps1 again. If your Python is very new (e.g. 3.15), some packages may not have builds for it yet; install Python 3.11-3.13 and retry."
    }

    Write-Host "[3/3] Downloading the person-segmentation model ..." -ForegroundColor Cyan
    & $pythonExe @pythonArgs (Join-Path $PSScriptRoot "scripts\download_model.py")
    if ($LASTEXITCODE -ne 0) { throw "Model download failed. Run scripts\download_model.py again." }

    Write-Host ""
    Write-Host "Setup complete!" -ForegroundColor Green
    Write-Host "  Start SnapVanish : .\run.ps1"
    $shownPython = if ($System) { (@($pythonExe) + $pythonArgs) -join " " } else { ".venv\Scripts\python.exe" }
    Write-Host "  Run the tests    : $shownPython -m pip install -r requirements-dev.txt"
    Write-Host "                     $shownPython -m pytest -q"
    Write-Host "  OBS Virtual Cam  : install OBS Studio once (see README) to use SnapVanish"
    Write-Host "                     as a real webcam in WhatsApp, Zoom, Meet and Teams."
    exit 0
} catch {
    Write-Host $_.Exception.Message -ForegroundColor Red
    exit 1
}
