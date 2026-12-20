@echo off
title Second Chance AI - Emergency Command Centre
cd /d "%~dp0"
if not exist venv\Scripts\python.exe (
  echo Second Chance AI is not installed yet.
  echo Please double-click INSTALL.bat first, then run START.bat again.
  pause
  exit /b 1
)
echo ============================================
echo   Second Chance AI - Emergency Command Centre
echo   Opening http://127.0.0.1:8000
echo   Keep this window open while using the app.
echo   Press Ctrl+C to stop the server.
echo ============================================
start /b cmd /c "timeout /t 4 >nul & start http://127.0.0.1:8000"
venv\Scripts\python.exe backend\app.py
pause
