@echo off
REM MultiBotArena sandbox: map, agent, chat, camera, 3D view, logs.
REM Opens http://localhost:8080 in the browser. Close this window to stop.
cd /d "%~dp0"
set PATH=%~dp0.venv\Library\bin;%PATH%
set PYTHONIOENCODING=utf-8
".venv\python.exe" -m arena.webui
