@echo off
set "PY=%~dp0venv\Scripts\python.exe"
if not exist "%PY%" set "PY=python"
rem Where the time of a frame goes, stage by stage (no terminal, no window)
"%PY%" "%~dp0tests\bench_stages.py" %*
pause
