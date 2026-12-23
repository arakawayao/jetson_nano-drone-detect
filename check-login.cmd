@echo off
setlocal DisableDelayedExpansion
cd /d "%~dp0" || exit /b 1
set "report=login-check-%RANDOM%-%RANDOM%.txt"
if exist "%report%" exit /b 1
echo Checking the public key and file permissions only. Enter password at the SSH prompt.
ssh.exe -T -o StrictHostKeyChecking=yes -o ConnectTimeout=10 -o UpdateHostKeys=no -o ForwardAgent=no -o ClearAllForwardings=yes zxn@169.254.148.100 bash -s < check-login.sh > "%report%"
if errorlevel 1 exit /b 1
type "%report%"
