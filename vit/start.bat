@echo off
REM MoveSafe launcher: creates the virtual environment on first run, then starts the app over HTTPS
REM (phones only allow the camera on https:// pages).
cd /d "%~dp0"
set PORT=8777
if not exist ".venv\Scripts\python.exe" (
    echo Creating virtual environment...
    python -m venv .venv || goto :error
    ".venv\Scripts\python" -m pip install --upgrade pip
    ".venv\Scripts\python" -m pip install -r requirements.txt || goto :error
)
echo.
echo MoveSafe is starting. Open:
".venv\Scripts\python" tools\make_cert.py --port %PORT% || goto :error
echo (Ollama with qwen3:4b-instruct is optional - without it MoveSafe uses built-in templates.)
echo.
".venv\Scripts\streamlit" run app.py --server.address 0.0.0.0 --server.port %PORT% ^
    --server.sslCertFile certs\movesafe.crt --server.sslKeyFile certs\movesafe.key
goto :eof
:error
echo Setup failed. Make sure Python 3.11+ is installed and on PATH.
pause
