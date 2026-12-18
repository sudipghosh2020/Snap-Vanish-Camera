# Optional helper: install OBS Studio so the "OBS Virtual Camera" device exists.
# SnapVanish does not need OBS to be running, only its virtual-camera driver.
#
#   powershell -ExecutionPolicy Bypass -File scripts\setup_virtual_camera.ps1
#   powershell -ExecutionPolicy Bypass -File scripts\setup_virtual_camera.ps1 -CheckOnly
#
# Installing OBS may show a Windows UAC prompt. OBS is free and open source.
#
# The default version is pinned to 31.1.2: OBS Studio 33.0.x's virtual-camera
# module installed and registered, but Chrome and OpenCV could not start it on
# Windows 11 (25H2). 31.1.2 was verified end-to-end (SnapVanish -> OBS Virtual
# Camera -> Chrome / WhatsApp Web). Override with -ObsVersion if you need a
# different release.

[CmdletBinding()]
param(
    [switch]$CheckOnly,
    [switch]$Force,
    [string]$ObsVersion = "31.1.2"
)

$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $PSScriptRoot

function Test-PyVcam {
    param([string]$Exe, [string[]]$PreArgs = @())
    try {
        & $Exe @PreArgs -c "import pyvirtualcam" 2>$null | Out-Null
        return ($LASTEXITCODE -eq 0)
    } catch {
        return $false
    }
}

function Find-Python {
    # Use an interpreter that has the project's dependencies installed.
    $venv = Join-Path $ProjectRoot ".venv\Scripts\python.exe"
    if ((Test-Path $venv) -and (Test-PyVcam $venv)) { return @($venv) }
    $python = Get-Command python -ErrorAction SilentlyContinue
    if ($python -and (Test-PyVcam $python.Source)) { return @($python.Source) }
    $py = Get-Command py -ErrorAction SilentlyContinue
    if ($py -and (Test-PyVcam $py.Source @("-3"))) { return @($py.Source, "-3") }
    return $null
}

function Test-ObsInstall {
    $candidates = @(
        (Join-Path $env:ProgramFiles "obs-studio"),
        (Join-Path ${env:ProgramFiles(x86)} "obs-studio")
    )
    foreach ($path in $candidates) {
        if ($path -and (Test-Path $path)) { return $true }
    }
    return $false
}

function Get-ObsVersion {
    $roots = @(
        "HKLM:\SOFTWARE\Microsoft\Windows\CurrentVersion\Uninstall",
        "HKLM:\SOFTWARE\WOW6432Node\Microsoft\Windows\CurrentVersion\Uninstall",
        "HKCU:\SOFTWARE\Microsoft\Windows\CurrentVersion\Uninstall"
    )
    foreach ($root in $roots) {
        Get-ChildItem $root -ErrorAction SilentlyContinue | ForEach-Object {
            $item = Get-ItemProperty $_.PSPath -ErrorAction SilentlyContinue
            if ($item -and $item.DisplayName -match '^OBS Studio') {
                return [string]$item.DisplayVersion
            }
        }
    }
    return $null
}

$installedObs = Get-ObsVersion

Write-Host "SnapVanish - virtual camera setup helper" -ForegroundColor Cyan
Write-Host ""

$pythonCmd = @(Find-Python)
if ($pythonCmd.Count -gt 0 -and $pythonCmd[0]) {
    $pythonExe = [string]$pythonCmd[0]
    $pythonArgs = @()
    if ($pythonCmd.Count -gt 1) { $pythonArgs = @($pythonCmd[1..($pythonCmd.Count - 1)]) }

    Write-Host "Checking whether pyvirtualcam can open the virtual camera..."
    & $pythonExe @pythonArgs (Join-Path $ProjectRoot "scripts\check_virtual_camera.py") --duration 2
    $checkExit = $LASTEXITCODE
    if ($checkExit -eq 0) {
        Write-Host ""
        Write-Host "The virtual camera works. You can use SnapVanish in any video call." -ForegroundColor Green
        exit 0
    }
    Write-Host ""
    Write-Host "The virtual camera could not be opened." -ForegroundColor Yellow
} else {
    Write-Host "No Python with SnapVanish's packages (pyvirtualcam) was found." -ForegroundColor Yellow
    Write-Host "Run setup.bat (or .\setup.ps1) first, then run this helper again." -ForegroundColor Yellow
    exit 1
}

if ($CheckOnly) {
    if (Test-ObsInstall) {
        Write-Host "OBS Studio appears to be installed, but the virtual camera test failed." -ForegroundColor Yellow
        if ($installedObs) { Write-Host "Detected OBS Studio version: $installedObs" -ForegroundColor Yellow }
        Write-Host "Known-good version is $ObsVersion. If you have a different version, reinstall with:" -ForegroundColor Yellow
        Write-Host "  powershell -ExecutionPolicy Bypass -File scripts\setup_virtual_camera.ps1 -Force" -ForegroundColor Yellow
        Write-Host "Otherwise try rebooting Windows, then run: python scripts\check_virtual_camera.py" -ForegroundColor Yellow
    } else {
        Write-Host "OBS Studio does not appear to be installed." -ForegroundColor Yellow
        Write-Host "Install it with: winget install --id OBSProject.OBSStudio -e --version $ObsVersion" -ForegroundColor Yellow
    }
    exit 1
}

if ((Test-ObsInstall) -and (-not $Force)) {
    Write-Host "OBS Studio looks installed at:" -ForegroundColor Yellow
    Write-Host "  $env:ProgramFiles\obs-studio"
    if ($installedObs -and ($installedObs -ne $ObsVersion)) {
        Write-Host "Detected version: $installedObs (tested working version: $ObsVersion)." -ForegroundColor Yellow
        Write-Host "Re-run with -Force to replace it with $ObsVersion, or try a reboot first." -ForegroundColor Yellow
    } else {
        Write-Host "If the camera still fails, reboot Windows once, or re-run with -Force to reinstall." -ForegroundColor Yellow
    }
    exit 1
}

$winget = Get-Command winget -ErrorAction SilentlyContinue
if (-not $winget) {
    Write-Host "winget is not available on this PC." -ForegroundColor Yellow
    Write-Host "Download OBS Studio $ObsVersion from https://github.com/obsproject/obs-studio/releases"
    Write-Host "and install it, then run: python scripts\check_virtual_camera.py"
    exit 1
}

Write-Host "Installing OBS Studio $ObsVersion with winget. Accept the Windows UAC prompt if it appears..." -ForegroundColor Cyan
& winget install --id OBSProject.OBSStudio -e --version $ObsVersion --source winget --accept-package-agreements --accept-source-agreements
if ($LASTEXITCODE -ne 0) {
    Write-Host "winget could not install OBS Studio (exit code $LASTEXITCODE)." -ForegroundColor Red
    Write-Host "You can install OBS Studio $ObsVersion manually from https://github.com/obsproject/obs-studio/releases"
    exit $LASTEXITCODE
}

Write-Host ""
Write-Host "OBS Studio $ObsVersion installed. Windows may need a reboot before the camera driver is visible." -ForegroundColor Green
Write-Host "After rebooting (or if it already works), test with:"
Write-Host "  python scripts\check_virtual_camera.py"
Write-Host ""
Write-Host "Then start SnapVanish and pick 'OBS Virtual Camera' in your call app."
