@echo off
setlocal DisableDelayedExpansion
cd /d "%~dp0" || exit /b 1
set "report=nx-bench-%RANDOM%-%RANDOM%.log"
if exist "%report%" exit /b 1
echo New isolated build on Xavier NX. No existing engines or outputs will be replaced.
echo Enter the board password locally. The build and benchmarks may take several minutes.
echo Log: %CD%\%report%
tar.exe -cf - native.cpp tracking.hpp frame_plan.hpp codec_bench.hpp test_tracking.cpp compile_native.sh run.py pair.py bench.py multi_eval.py bench.sh check-login.sh | ssh.exe -T -o StrictHostKeyChecking=yes -o ConnectTimeout=10 -o UpdateHostKeys=no -o ForwardAgent=no -o ClearAllForwardings=yes -o ServerAliveInterval=30 zxn@169.254.148.100 "set -eu; umask 077; cd /home/zxn/nx_multimodal_03; job=$(mktemp -d opt_XXXXXXXX); cd $job; tar -xf -; bash -o pipefail -c 'bash bench.sh 2>&1 | tee board.log'" > "%report%"
set "status=%errorlevel%"
type "%report%"
exit /b %status%
