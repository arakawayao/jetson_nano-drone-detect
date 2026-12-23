@echo off
setlocal DisableDelayedExpansion
set "PY=%~dp0..\..\dual-jetson-inference\.venv\Scripts\python.exe"
if not exist "%PY%" set "PY=python.exe"
"%PY%" -B -u "%~dp0server.py" %*
exit /b %errorlevel%
