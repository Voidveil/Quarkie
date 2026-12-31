@echo off
title Quarkie Exotic Star Lab
cd /d "W:\Ai Arena\Quarkie"

if not exist ".venv\Scripts\python.exe" (
    echo [ERROR] Virtual environment not found in W:\Ai Arena\Quarkie\.venv
    pause
    exit /b 1
)

echo ========================================================
echo   QUARKIE: RELATIVISTIC QUARK STAR & DEGENERATE LAB
echo ========================================================
echo Starting local web server at http://localhost:8501 ...
echo Close this window whenever you want to stop the server.
echo.

".venv\Scripts\python.exe" -m streamlit run dashboard.py --server.port 8501 --theme.base="dark"
pause
