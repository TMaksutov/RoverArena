@echo off
REM One-time setup: creates .venv with Python 3.10-3.12 and installs requirements.txt.
cd /d "%~dp0"
set PY=
for %%v in (3.12 3.11 3.10) do (
  if not defined PY (
    py -%%v -c "import sys" >nul 2>&1 && set PY=py -%%v
  )
)
if not defined PY (
  python -c "import sys; sys.exit(0 if (3,10) <= sys.version_info[:2] <= (3,12) else 1)" >nul 2>&1 && set PY=python
)
if not defined PY (
  echo Python 3.10, 3.11 or 3.12 not found. Install it from https://www.python.org/downloads/
  echo ^(tick "Add python.exe to PATH"^) and run setup.bat again.
  pause
  exit /b 1
)
echo Using: %PY%
if not exist ".venv\Scripts\python.exe" if not exist ".venv\python.exe" %PY% -m venv .venv || goto :fail
if exist ".venv\Scripts\python.exe" (set VPY=.venv\Scripts\python.exe) else (set VPY=.venv\python.exe)
"%VPY%" -m pip install --upgrade pip >nul
"%VPY%" -m pip install -r requirements.txt || goto :fail
if not exist ".env" copy ".env.example" ".env" >nul
echo.
echo Done. Put your OpenRouter key in .env (for the LLM agents), then run start.bat.
pause
exit /b 0
:fail
echo Setup failed, see the messages above.
pause
exit /b 1
