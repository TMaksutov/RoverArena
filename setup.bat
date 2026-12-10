@echo off
REM One-time setup: ROS 2 Humble (RoboStack) + MuJoCo in C:\r4 (short path on purpose: Windows path limits).
cd /d "%~dp0"
set "MAMBA_ROOT_PREFIX=C:\n"
if not exist "tools\micromamba.exe" curl -fL -o tools\micromamba.exe https://github.com/mamba-org/micromamba-releases/releases/latest/download/micromamba-win-64.exe || goto :fail
if not exist "C:\r4\python.exe" tools\micromamba.exe create -y -p C:\r4 -f environment.yml || goto :fail
if not exist "assets\objects\rubber_duck_toy" tools\micromamba.exe run -p C:\r4 python tools\get_objects.py || echo Object download failed: the long house will have no movable objects. Run tools\get_objects.py later.
if not exist ".env" copy ".env.example" ".env" >nul
echo.
echo Done. Put your OpenRouter key in .env (for the LLM agents), then run start.bat.
pause
exit /b 0
:fail
echo Setup failed, see the messages above.
pause
exit /b 1
