@echo off
REM Optional argument: the quantization, Q8_0 (default) or Q4_K_M. The arena page uses it to switch models.
REM Local AI for the arena: llama.cpp server on http://127.0.0.1:8090 (used when .env has LLM=local).
set "QUANT=%~1"
if not defined QUANT set "QUANT=Q8_0"
netstat -ano | findstr /c:"127.0.0.1:8090 " | findstr LISTENING >nul && (echo The local AI is already running. & exit /b 0)
if not defined LLM_HOME set "LLM_HOME=D:\ai-models"
if not exist "%LLM_HOME%\llama.cpp\llama-server.exe" (echo No llama.cpp in %LLM_HOME%: see README.md & pause & exit /b 1)
"%LLM_HOME%\llama.cpp\llama-server.exe" -m "%LLM_HOME%\Qwen3.5-4B\Qwen3.5-4B-%QUANT%.gguf" ^
  --mmproj "%LLM_HOME%\Qwen3.5-4B\mmproj-Qwen3.5-4B-Q8_0.gguf" -ngl 99 -c 8192 --parallel 1 --jinja ^
  --host 127.0.0.1 --port 8090
if errorlevel 1 pause
