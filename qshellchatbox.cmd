@echo off
setlocal enabledelayedexpansion

set REPO_ROOT=%~dp0
cd /d "%REPO_ROOT%"

if exist ".venv\Scripts\python.exe" (
  set PYTHON_EXE=.venv\Scripts\python.exe
) else (
  set PYTHON_EXE=python
)

if not exist "logs" mkdir "logs"
set TS=%RANDOM%_%RANDOM%
set STDOUT=logs\chatbox_%TS%_stdout.log
set STDERR=logs\chatbox_%TS%_stderr.log

set PYTHONUTF8=1

"%PYTHON_EXE%" -X faulthandler src\apps\qshll_chatbox.py %* 1> "%STDOUT%" 2> "%STDERR%"
if errorlevel 1 (
  echo Chatbox exited with code %errorlevel%.
  echo See logs: %STDERR%
  pause
)
