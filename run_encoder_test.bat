@echo off
set "PY=%~dp0venv\Scripts\python.exe"
if not exist "%PY%" set "PY=python"
rem The encoder against its frozen copy (same bytes) and how long each takes on a full-size frame
"%PY%" "%~dp0tests\test_encoder_equal.py"
pause
