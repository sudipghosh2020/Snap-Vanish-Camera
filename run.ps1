# Start SnapVanish using the project's .venv if it exists, otherwise the Python on PATH
# (falling back to the Windows 'py' launcher).
# Extra arguments are passed through, e.g.:
#   .\run.ps1 --scene aurora --double-snap
param(
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$AppArgs
)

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

$venv = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
if (Test-Path $venv) {
    & $venv -m snapvanish @AppArgs
    exit $LASTEXITCODE
}

$python = Get-Command python -ErrorAction SilentlyContinue
if ($python -and (Test-Python3 $python.Source)) {
    & $python.Source -m snapvanish @AppArgs
    exit $LASTEXITCODE
}

$py = Get-Command py -ErrorAction SilentlyContinue
if ($py -and (Test-Python3 $py.Source @("-3"))) {
    & $py.Source -3 -m snapvanish @AppArgs
    exit $LASTEXITCODE
}

Write-Host "Python was not found. Install Python 3.9 or newer from https://www.python.org/downloads/ and run .\setup.ps1" -ForegroundColor Red
exit 1
