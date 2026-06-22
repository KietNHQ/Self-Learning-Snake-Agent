@echo off
title Slither Vision Learning Agent Launcher
echo =======================================================
echo    SLITHER VISION LEARNING AGENT - ONE-CLICK RUNNER
echo =======================================================
echo.

# Move into the project directory
cd /d "%~dp0slither-vision-agent"

# 1. Check for Virtual Environment
if not exist .venv (
    echo [SYSTEM] Virtual environment (.venv) not found.
    echo [SYSTEM] Creating virtual environment...
    python -m venv .venv
    
    echo [SYSTEM] Activating virtual environment...
    call .venv\Scripts\activate.bat
    
    echo [SYSTEM] Installing Python dependencies (this may take a few minutes)...
    pip install -r requirements.txt
) else (
    echo [SYSTEM] Activating virtual environment...
    call .venv\Scripts\activate.bat
)

# 2. Start primary Dashboard GUI
echo.
echo [SYSTEM] Starting Desktop Dashboard GUI...
python scripts/run_demo.py

echo.
echo [SYSTEM] Program closed.
pause
