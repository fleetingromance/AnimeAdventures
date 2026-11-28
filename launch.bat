@echo off
cd /d "%~dp0"
.venv312\Scripts\python.exe -m src.gui %*
