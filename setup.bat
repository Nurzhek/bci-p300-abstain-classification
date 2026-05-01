@echo off
setlocal enabledelayedexpansion

echo ===============================================
echo     SSVEP-BCI Classification Project Setup
echo ===============================================

where python >nul 2>nul
if %errorlevel% neq 0 (
    echo Error: Python is not installed or not in your PATH.
    echo Please install Python from https://www.python.org/downloads/ and try again.
    exit /b 1
)

echo Note: If you encounter XGBoost DLL errors, install the Microsoft Visual C++ Redistributable.

echo ===============================================
echo [Python] Creating virtual environment '.venv'...
python -m venv .venv
if %errorlevel% neq 0 (
    echo Failed to create virtual environment.
    exit /b 1
)

echo [Python] Activating virtual environment...
call .venv\Scripts\activate.bat

echo [Python] Upgrading pip...
python -m pip install --upgrade pip

echo [Python] Installing dependencies from requirements.txt...
pip install -r requirements.txt

echo ===============================================
echo [Jupyter] Registering custom kernel...
python -m ipykernel install --user --name=bci_project_venv --display-name="Python (bci_project_venv)"

echo ===============================================
echo                  SETUP COMPLETE
echo ===============================================
echo Next steps:
echo   1. .venv\Scripts\activate
echo   2. python scripts\download_data.py
echo   3. python scripts\train.py
echo   4. python scripts\evaluate.py
echo   5. python -m pytest tests\
echo ===============================================
pause
