@echo off
title Push to GitHub
cd /d "%~dp0"

echo Pushing to GitHub...
echo   Username: smercury-st
echo   Password: paste your GitHub token (characters are hidden while pasting - this is normal, just press Enter)
echo.

git push -u origin main

echo.
if errorlevel 1 (
    echo [FAILED] Check the error above. Common causes: token expired / repo scope not checked / network issue.
    pause
) else (
    echo [SUCCESS] Pushed to https://github.com/smercury-st/activity-push-agent
    echo This window will close in 10 seconds.
    timeout /t 10 /nobreak >nul
)
