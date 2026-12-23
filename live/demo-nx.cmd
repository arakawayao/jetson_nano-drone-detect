@echo off
setlocal DisableDelayedExpansion
title Jetson Xavier NX - live paired test
call "%~dp0run.cmd" --demo --check-two --record
if errorlevel 1 echo Test failed. See live\runs for details.
pause
