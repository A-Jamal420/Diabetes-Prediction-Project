@echo off
cd /d "%~dp0"

set "PY="
py -3 --version >nul 2>nul && set "PY=py -3"
if not defined PY (
    python --version >nul 2>nul && set "PY=python"
)
if not defined PY (
    echo Python was not found.
    echo Install Python 3.10+ from python.org and tick "Add python.exe to PATH".
    pause
    exit /b 1
)

echo Using: %PY%
echo Checking required packages (first run may take a few minutes)...
%PY% -m pip install -q -r requirements.txt
echo Starting the app - your browser will open shortly. Close this window to stop it.
%PY% -m streamlit run app.py
pause