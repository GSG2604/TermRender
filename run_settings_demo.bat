@echo off
set "PY=%~dp0venv\Scripts\python.exe"
if not exist "%PY%" set "PY=python"
rem The library settings panel over a moving picture (Ctrl+G panel, Ctrl+Q quits)
"%PY%" "%~dp0examples\settings_demo.py"
if errorlevel 1 pause
