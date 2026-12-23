@echo off
setlocal DisableDelayedExpansion
title Jetson Xavier NX - Local NVDEC
set "PY=%~dp0..\..\dual-jetson-inference\.venv\Scripts\python.exe"
if not exist "%PY%" set "PY=python.exe"
echo Keep this window open. Enter the Jetson SSH password here when prompted.
"%PY%" -B -u "%~dp0desktop.py" --nx-local
if errorlevel 1 pause
