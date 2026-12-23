@echo off
setlocal DisableDelayedExpansion
cd /d "%~dp0" || exit /b 1
set "report=board-info-%RANDOM%-%RANDOM%.txt"
if exist "%report%" exit /b 1
echo Read-only NX inspection. Only enter the board password at the SSH prompt.
ssh.exe -T -o StrictHostKeyChecking=yes -o ConnectTimeout=10 -o UpdateHostKeys=no -o ForwardAgent=no -o ClearAllForwardings=yes zxn@169.254.148.100 bash -s < inspect-nx.sh > "%report%"
if errorlevel 1 exit /b 1
type "%report%"
echo NX_INFO_OK %report%
