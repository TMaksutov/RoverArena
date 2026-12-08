@echo off
REM MultiBotArena sandbox: map, agent, chat, camera, 3D view, logs.
REM Opens http://localhost:8080 in the browser. Close this window to stop.
cd /d "%~dp0"
set PYTHONIOENCODING=utf-8
if exist ".venv\Scripts\python.exe" goto :pip
if exist ".venv\python.exe" goto :conda
echo No .venv yet: run setup.bat first.
pause
exit /b 1

:pip
".venv\Scripts\python.exe" -m arena.webui
goto :end

:conda
set "PATH=%~dp0.venv\Library\bin;%PATH%"
".venv\python.exe" -m arena.webui

:end
if errorlevel 1 pause
