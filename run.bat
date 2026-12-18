@echo off
setlocal EnableExtensions
cd /d "%~dp0"

if exist ".venv\Scripts\python.exe" goto run_venv

rem Prefer the 'python' on PATH, then the Windows 'py' launcher.
python -c "import sys" >nul 2>nul
if not errorlevel 1 goto run_python

py -3 -c "import sys" >nul 2>nul
if not errorlevel 1 goto run_py

echo Python was not found. Install Python 3.9 or newer from https://www.python.org/downloads/
echo and tick "Add python.exe to PATH", then run setup.bat again.
exit /b 1

:run_venv
".venv\Scripts\python.exe" -m snapvanish %*
set "RC=%errorlevel%"
goto done

:run_python
python -m snapvanish %*
set "RC=%errorlevel%"
goto done

:run_py
py -3 -m snapvanish %*
set "RC=%errorlevel%"
goto done

:done
exit /b %RC%
