@echo off
title AI Push Agent
cd /d "%~dp0"

where python >nul 2>nul
if errorlevel 1 (
    echo [ERROR] Python not found. Please install Python 3.10+ first.
    pause
    exit /b 1
)

echo [1/2] Checking dependencies (first run may take a few minutes)...
python -c "import streamlit, pandas, plotly, openpyxl" >nul 2>nul
if errorlevel 1 (
    python -m pip install -r requirements.txt
)

echo [2/2] Starting web app. Browser will open http://localhost:8501
echo.
echo   - Keep this window OPEN (minimize is OK) while using the app
echo   - Close this window to STOP the service
echo   - All data stays in local memory only
echo.

start "" cmd /c "timeout /t 6 /nobreak >nul & start http://localhost:8501"
python -m streamlit run app.py --server.address 127.0.0.1 --server.port 8501 --server.headless true --browser.gatherUsageStats false

echo.
echo Service stopped. If this was unexpected, report the messages above.
pause
