@echo off
setlocal
cd /d "%~dp0"
if "%~1"=="" (
    py -3.12 -m venv .venv312 || exit /b 1
) else (
    "%~1" -m venv .venv312 || exit /b 1
)
.venv312\Scripts\python.exe -m pip install -r requirements.txt
