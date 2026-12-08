@echo off
set "PY=%~dp0venv\Scripts\python.exe"
if not exist "%PY%" set "PY=python"
rem termrender.ui with every widget over a moving background (Ctrl+Q quits)
"%PY%" "%~dp0examples\ui_demo.py"
if errorlevel 1 pause
