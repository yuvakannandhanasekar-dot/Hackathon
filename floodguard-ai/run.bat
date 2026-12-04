@echo off
rem FloodGuard AI dashboard at http://localhost:8077
rem To open it from other devices on a TRUSTED network (no login!), uncomment:
rem set FLOODGUARD_HOST=0.0.0.0
cd /d "%~dp0"
start "" http://localhost:8077
if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" app.py
) else (
    python app.py
)
if errorlevel 1 pause
