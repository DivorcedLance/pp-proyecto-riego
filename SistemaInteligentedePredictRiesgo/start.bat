@echo off
REM =============================================================================
REM  Inicio rapido del backend - Sistema Inteligente de Riego (Windows)
REM =============================================================================

cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo [ERROR] No se encontro el entorno virtual .venv
    echo         Ejecuta primero:  python -m venv .venv
    echo         Luego:           .venv\Scripts\python.exe -m pip install -r requirements.txt
    pause
    exit /b 1
)

if not exist ".env" (
    echo [AVISO] No existe .env - copiando .env.example
    copy /Y .env.example .env >nul
)

call .venv\Scripts\activate.bat
python app.py
pause
