@echo off
set "PY=%~dp0venv\Scripts\python.exe"
if not exist "%PY%" set "PY=python"
rem termrender.ui without a terminal (synthetic events + times)
"%PY%" "%~dp0tests\test_ui.py"
pause
