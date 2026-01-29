@echo off
REM Quick activation script for Windows CMD users
REM Usage: run_venv.bat python script.py

cd /d "%~dp0"

REM Check if venv exists
if not exist "venv\Scripts\activate.bat" (
    echo Virtual environment not found!
    echo Run: python -m venv venv
    pause
    exit /b 1
)

REM Activate venv and run the provided command
call venv\Scripts\activate.bat
%*
