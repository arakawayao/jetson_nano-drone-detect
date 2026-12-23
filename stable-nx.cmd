@echo off
setlocal DisableDelayedExpansion
cd /d "%~dp0" || exit /b 1
set "out=stable-results-%RANDOM%-%RANDOM%"
mkdir "%out%" || exit /b 1
echo Testing stability first, then three tiled modes. Enter the board password locally.
echo This creates a new build directory. The original project and engine are preserved.
echo Local output: "%CD%\%out%"
set "src=native.cpp tracking.hpp frame_plan.hpp codec_bench.hpp test_tracking.cpp compile_native.sh run.py pair.py bench.py multi_eval.py compare_runs.py test_evaluation.py stable_bench.py stable.sh"
set "files=board.log summary.json control_tiles.csv stable_tiles.csv control_visible.csv stable_visible.csv control_720p.csv stable_720p.csv control_infrared.csv stable_infrared.csv stable_tiles.mp4 stable_visible.mp4 stable_infrared.mp4 stable_720p.mp4"
for %%F in (%src%) do if not exist "%%F" goto failed
tar.exe -cf - %src% | ssh.exe -T -o BatchMode=no -o StrictHostKeyChecking=yes -o ConnectTimeout=10 -o UpdateHostKeys=no -o ClearAllForwardings=yes -o ForwardAgent=no -o ServerAliveInterval=30 zxn@169.254.148.100 "set -eu; umask 077; cd /home/zxn/nx_multimodal_03/opt_IMo4Y9hY/long_KOYTRIOE; job=$(mktemp -d stable_XXXXXXXX); cd $job; tar -xf -; bash stable.sh" | tar.exe -xf - -C "%out%" %files%
if errorlevel 1 goto failed
for %%F in (%files%) do (
    if not exist "%out%\%%F" goto failed
    for %%V in ("%out%\%%F") do if %%~zV EQU 0 goto failed
)
findstr /b /c:"STABLE_BENCH_FINISHED" "%out%\board.log" >nul || goto failed
findstr /b /c:"QUALITY_PASS" "%out%\board.log"
echo Results ready: "%CD%\%out%"
exit /b 0
:failed
echo Run or transfer incomplete. Check the first error above. Original files are unchanged.
exit /b 1
