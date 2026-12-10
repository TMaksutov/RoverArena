@echo off
REM RoverArena (ROS 2 + MuJoCo) web UI: http://localhost:8080. Close this window to stop.
cd /d "%~dp0"
set PYTHONIOENCODING=utf-8
set "MAMBA_ROOT_PREFIX=C:\n"
if not exist "C:\r4\python.exe" (echo No ROS env yet: run setup.bat first. & pause & exit /b 1)
if not exist "build\scenes\office\scene.xml" call tools\micromamba.exe run -p C:\r4 python tools\convert_all.py
findstr /b /i /c:"LLM=local" .env >nul 2>&1 && start "local LLM" /min local_llm.bat
tools\micromamba.exe run -p C:\r4 python -m arena.web_node
if errorlevel 1 pause
