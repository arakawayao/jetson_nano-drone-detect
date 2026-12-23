@echo off
setlocal DisableDelayedExpansion
title Jetson Xavier NX - local H.264 benchmark
set "JOB=/home/zxn/nx_multimodal_03/opt_IMo4Y9hY/long_KOYTRIOE/board_r0cijWw7"
echo Enter the NX SSH password if prompted. Video stays on the board.
ssh.exe -T -b 169.254.148.99 -o ConnectTimeout=10 -o StrictHostKeyChecking=yes -o UpdateHostKeys=no -o ForwardAgent=no zxn@169.254.148.100 "cd %JOB% && test -f live/engine.so && test -f counts.json && PYTHONPATH=live python3 -B -u - --site" < "%~dp0board_run.py"
set "RESULT=%ERRORLEVEL%"
if not "%RESULT%"=="0" echo Failed. Check SSH and the existing board job directory %JOB%.
pause
exit /b %RESULT%
