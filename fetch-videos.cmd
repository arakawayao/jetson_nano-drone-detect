@echo off
setlocal
cd /d "%~dp0" || exit /b 1
set "out=review-videos-%RANDOM%-%RANDOM%"
set "clips=tiles.mp4 whole.mp4 visible_fast_0.mp4 infrared_fast_0.mp4 mapped_1.mp4"
mkdir "%out%" || exit /b 1
echo Downloading five annotated videos from the Jetson. Enter the SSH password at the prompt.
ssh.exe -T -o BatchMode=no -o StrictHostKeyChecking=yes -o UpdateHostKeys=no -o ConnectTimeout=10 -o ClearAllForwardings=yes -o ForwardAgent=no -o NumberOfPasswordPrompts=1 zxn@169.254.148.100 "cd /home/zxn/nx_multimodal_03/opt_IMo4Y9hY && tar -cf - -C long_KOYTRIOE tiles.mp4 whole.mp4 -C .. visible_fast_0.mp4 infrared_fast_0.mp4 -C long_KOYTRIOE/mapped_zEwXeXVa mapped_1.mp4" | tar.exe -xvf - -C "%out%" %clips%
if errorlevel 1 goto failed
for %%F in (%clips%) do (
    if not exist "%out%\%%F" goto failed
    for %%V in ("%out%\%%F") do if %%~zV EQU 0 goto failed
)
echo Videos ready: "%CD%\%out%"
echo Compare tiles.mp4 and whole.mp4 first.
exit /b 0
:failed
echo Incomplete transfer. Check the SSH or tar error above. Board files were not changed.
exit /b 1
