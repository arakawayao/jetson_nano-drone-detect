@echo off
setlocal
cd /d "%~dp0" || exit /b 1
set "out=nx-source-%RANDOM%-%RANDOM%.tar.gz"
if exist "%out%" exit /b 1
echo Read-only source export from zxn@169.254.148.100. Enter the SSH password at the prompt.
ssh.exe -T -o BatchMode=no -o StrictHostKeyChecking=yes -o UpdateHostKeys=no -o ConnectTimeout=10 -o ClearAllForwardings=yes -o ForwardAgent=no -o NumberOfPasswordPrompts=1 zxn@169.254.148.100 "cd /home/zxn/nx_multimodal_03 && set -o pipefail && find . -type d \( -name '.*' ! -name . -o -name 'build*' -o -name venv -o -name node_modules -o -name __pycache__ \) -prune -o -type f -size -4M \( -name '*.cpp' -o -name '*.cc' -o -name '*.c' -o -name '*.cu' -o -name '*.cuh' -o -name '*.h' -o -name '*.hpp' -o -name '*.py' -o -name '*.sh' -o -name '*.cmake' -o -name CMakeLists.txt -o -name Makefile -o -name '*.md' -o -name 'requirements*.txt' \) -print0 | tar -czf - --null -T -" > "%out%.part"
if errorlevel 1 goto failed
tar.exe -tzf "%out%.part" | findstr /r "." >nul
if errorlevel 1 goto failed
ren "%out%.part" "%out%" || goto failed
echo Source export OK: %out%
exit /b 0
:failed
echo Export failed. No board files were modified. Do not share passwords.
exit /b 1
