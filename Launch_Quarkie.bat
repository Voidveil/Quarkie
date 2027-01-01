@echo off
cd /d "W:\Ai Arena\Quarkie"
call ".venv\Scripts\activate.bat"
start "" "http://localhost:8501"
streamlit run dashboard.py --server.port 8501 --server.headless true --theme.base="dark"
pause
