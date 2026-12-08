@echo off
set "PY=%~dp0venv\Scripts\python.exe"
if not exist "%PY%" set "PY=python"
rem GPU backend against the CPU one (same text), no window
"%PY%" "%~dp0tests\test_gpu.py"
pause
