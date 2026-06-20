# =============================================================================
#  Inicio rapido del backend - Sistema Inteligente de Riego (Windows PS)
# =============================================================================

$ErrorActionPreference = "Stop"
Set-Location -Path $PSScriptRoot

if (-not (Test-Path ".venv\Scripts\python.exe")) {
    Write-Host "[ERROR] No se encontro el entorno virtual .venv" -ForegroundColor Red
    Write-Host "        Crealo con:  python -m venv .venv" -ForegroundColor Yellow
    Write-Host "        Luego:       .\.venv\Scripts\python.exe -m pip install -r requirements.txt" -ForegroundColor Yellow
    Read-Host "Presiona Enter para salir"
    exit 1
}

if (-not (Test-Path ".env")) {
    Write-Host "[AVISO] No existe .env - copiando .env.example" -ForegroundColor Yellow
    Copy-Item ".env.example" ".env" -Force
}

& .\.venv\Scripts\Activate.ps1
python app.py
Read-Host "Presiona Enter para cerrar"
