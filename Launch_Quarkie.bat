@echo off
cd /d "%~dp0"
if exist ".venv\Scripts\activate.bat" (
    call ".venv\Scripts\activate.bat"
)
start "" cmd /c "timeout /t 3 /nobreak >nul && start http://localhost:8501"
streamlit run dashboard.py --server.port 8501 --server.headless true --theme.base="dark"
pause
