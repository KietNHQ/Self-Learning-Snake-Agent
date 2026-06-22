@echo off
title Slither Vision Learning Agent Launcher
echo =======================================================
echo    SLITHER VISION LEARNING AGENT - ONE-CLICK RUNNER
echo =======================================================
echo.

cd /d "%~dp0slither-vision-agent"

if exist .venv goto activate_venv

echo [SYSTEM] Virtual environment (.venv) not found.
echo [SYSTEM] Creating virtual environment...
python -m venv .venv

echo [SYSTEM] Activating virtual environment...
call .venv\Scripts\activate.bat

echo [SYSTEM] Installing Python dependencies (this may take a few minutes)...
pip install -r requirements.txt
goto run_app

:activate_venv
echo [SYSTEM] Activating virtual environment...
call .venv\Scripts\activate.bat

:run_app
echo.
echo [SYSTEM] Starting Desktop Dashboard GUI...
python scripts/run_demo.py

echo.
echo [SYSTEM] Program closed.
pause
