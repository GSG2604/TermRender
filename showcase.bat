@echo off
set "PY=%~dp0venv\Scripts\python.exe"
if not exist "%PY%" set "PY=python"
"%PY%" "%~dp0showcase\showcase.py" %*
if errorlevel 1 pause
