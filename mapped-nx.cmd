@echo off
setlocal DisableDelayedExpansion
cd /d "%~dp0" || exit /b 1
set "report=nx-mapped-%RANDOM%-%RANDOM%.log"
if exist "%report%" exit /b 1
echo 720p mapped-I/O check. Using the same video, CSV reference and FP16 engine.
echo Log: %CD%\%report%
tar.exe -cf - native.cpp tracking.hpp frame_plan.hpp codec_bench.hpp compile_native.sh run.py pair.py bench.py multi_eval.py mapped_bench.py mapped.sh | ssh.exe -T -o StrictHostKeyChecking=yes -o ConnectTimeout=10 -o UpdateHostKeys=no -o ForwardAgent=no -o ClearAllForwardings=yes -o ServerAliveInterval=30 zxn@169.254.148.100 "set -eu; umask 077; cd /home/zxn/nx_multimodal_03/opt_IMo4Y9hY/long_KOYTRIOE; job=$(mktemp -d mapped_XXXXXXXX); cd $job; tar -xf -; bash -o pipefail -c 'bash mapped.sh 2>&1 | tee board.log'" > "%report%"
set "status=%errorlevel%"
type "%report%"
exit /b %status%
