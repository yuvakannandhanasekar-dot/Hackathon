@echo off
rem One-time setup: creates a virtual environment and installs the dependencies.
cd /d "%~dp0"
where py >nul 2>nul
if %errorlevel%==0 (py -3 -m venv .venv) else (python -m venv .venv)
if not exist ".venv\Scripts\python.exe" (
    echo Could not create the virtual environment. Install Python 3.10+ from python.org.
    pause
    exit /b 1
)
".venv\Scripts\python.exe" -m pip install --upgrade pip
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 (
    echo Installation failed. See the error above.
    pause
    exit /b 1
)
echo.
echo Setup complete. Start FloodGuard AI with run.bat
pause
