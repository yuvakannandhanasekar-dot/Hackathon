@echo off
REM MoveSafe launcher: creates the virtual environment on first run, then starts the app.
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo Creating virtual environment...
    python -m venv .venv || goto :error
    ".venv\Scripts\python" -m pip install --upgrade pip
    ".venv\Scripts\python" -m pip install -r requirements.txt || goto :error
)
echo.
echo MoveSafe is starting. Open on this computer: http://localhost:8501
for /f "tokens=2 delims=:" %%a in ('ipconfig ^| findstr /c:"IPv4"') do echo On a phone on the same Wi-Fi:     http://%%a:8501
echo (Ollama with qwen3:4b-instruct is optional - without it MoveSafe uses built-in templates.)
echo.
".venv\Scripts\streamlit" run app.py --server.address 0.0.0.0 --server.port 8501
goto :eof
:error
echo Setup failed. Make sure Python 3.11+ is installed and on PATH.
pause
