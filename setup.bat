@echo off
setlocal EnableExtensions
cd /d "%~dp0"

set "USE_SYSTEM="
set "NO_PAUSE="
for %%A in (%*) do (
  if /I "%%A"=="--system" set "USE_SYSTEM=1"
  if /I "%%A"=="--no-pause" set "NO_PAUSE=1"
)

if defined USE_SYSTEM goto system_python
if exist ".venv\Scripts\python.exe" goto have_venv

echo [1/3] Creating virtual environment in .venv ...
set "BOOTSTRAP="
python -c "import sys" >nul 2>nul
if not errorlevel 1 set "BOOTSTRAP=python"
if defined BOOTSTRAP goto make_venv
py -3 -c "import sys" >nul 2>nul
if errorlevel 1 goto no_python
set "BOOTSTRAP=py -3"
:make_venv
%BOOTSTRAP% -m venv .venv
if errorlevel 1 goto venv_failed
set "PY=.venv\Scripts\python.exe"
goto install

:have_venv
echo Using existing virtual environment .venv
set "PY=.venv\Scripts\python.exe"
goto install

:system_python
set "PY="
python -c "import sys" >nul 2>nul
if not errorlevel 1 set "PY=python"
if defined PY goto do_system
py -3 -c "import sys" >nul 2>nul
if errorlevel 1 goto no_python
set "PY=py -3"
:do_system
echo Using the system Python (--system)
goto install

:install
echo [2/3] Installing Python packages (this can take a few minutes) ...
%PY% -m pip install --upgrade pip
if errorlevel 1 goto pip_failed
%PY% -m pip install -r requirements.txt
if errorlevel 1 goto pip_failed

echo [3/3] Downloading the person-segmentation model ...
%PY% scripts\download_model.py
if errorlevel 1 goto model_failed

echo.
echo Setup complete!
echo   Start SnapVanish : run.bat
echo   Run the tests    : %PY% -m pip install -r requirements-dev.txt
echo                      %PY% -m pytest -q
echo   OBS Virtual Cam  : install OBS Studio once (see README) to use SnapVanish
echo                      as a real webcam in WhatsApp, Zoom, Meet and Teams.
echo.
set "RC=0"
goto done

:no_python
echo Python was not found. Install Python 3.9 or newer from https://www.python.org/downloads/
echo and tick "Add python.exe to PATH", then run setup.bat again.
set "RC=1"
goto done

:venv_failed
echo Could not create the .venv virtual environment. Try: setup.bat --system
set "RC=1"
goto done

:pip_failed
echo Package installation failed. Check your internet connection, then run setup.bat again.
echo If your Python is very new (for example 3.15), some packages may not have builds for it
echo yet; install Python 3.11-3.13 from https://www.python.org/downloads/ and retry.
set "RC=1"
goto done

:model_failed
echo Model download failed. See the messages above, or run: %PY% scripts\download_model.py
set "RC=1"
goto done

:done
if not defined NO_PAUSE pause
exit /b %RC%
