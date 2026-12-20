@echo off
title Second Chance AI - Install
cd /d "%~dp0"
echo ============================================
echo   Second Chance AI - Installation
echo ============================================
echo.
where python >nul 2>nul
if errorlevel 1 (
  echo Python was not found on this computer.
  echo Please install Python 3.11 or newer from https://www.python.org/downloads/
  echo IMPORTANT: tick "Add python.exe to PATH" during installation.
  echo Then run INSTALL.bat again.
  pause
  exit /b 1
)
python --version
echo.
if not exist venv (
  echo Creating virtual environment...
  python -m venv venv
  if errorlevel 1 (
    echo Failed to create virtual environment.
    pause
    exit /b 1
  )
)
echo Installing required packages (first time needs internet, may take a few minutes)...
venv\Scripts\python.exe -m pip install --upgrade pip
venv\Scripts\python.exe -m pip install -r requirements.txt
if errorlevel 1 (
  echo.
  echo Package installation failed. Check your internet connection and run INSTALL.bat again.
  pause
  exit /b 1
)
echo.
echo ============================================
echo   Installation complete!
echo   Now double-click START.bat to run
echo   Second Chance AI.
echo ============================================
pause
