@echo off
cd /d "W:\Ai Arena\Quarkie"
call ".venv\Scripts\activate.bat"
start "" cmd /c "timeout /t 3 /nobreak >nul && start http://localhost:8501"
streamlit run dashboard.py --server.port 8501 --server.headless true --theme.base="dark"
pause
