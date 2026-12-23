@echo off
setlocal DisableDelayedExpansion
title Jetson Xavier NX - 3 rounds of local H.264 processing
set "PY=%~dp0..\..\dual-jetson-inference\.venv\Scripts\python.exe"
if not exist "%PY%" set "PY=python.exe"
"%PY%" -B -u "%~dp0nx_fps.py"
set "RESULT=%ERRORLEVEL%"
if not "%RESULT%"=="0" echo Test failed. Check SSH and the latest runs\nx-fps-*\nx.log.
pause
exit /b %RESULT%
