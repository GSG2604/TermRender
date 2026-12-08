@echo off
set "PY=%~dp0venv\Scripts\python.exe"
if not exist "%PY%" set "PY=python"
set TERMRENDER_THREADS=2
"%PY%" "%~dp0tests\test_render.py"
pause
