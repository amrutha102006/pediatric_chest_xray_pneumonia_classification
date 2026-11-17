@echo off
REM ==============================================================================
REM   LAUNCHER: Interactive Console/CLI for CN Security & DIP Continuation
REM ==============================================================================
cd /d "%~dp0"
echo Starting Interactive Console Demo...
echo.
if exist "%~dp0.venv\Scripts\python.exe" (
    set "PY_EXE=%~dp0.venv\Scripts\python.exe"
) else if exist "D:\medical_xray_project\.venv\Scripts\python.exe" (
    set "PY_EXE=D:\medical_xray_project\.venv\Scripts\python.exe"
) else (
    set "PY_EXE=python"
)
"%PY_EXE%" interactive_cli_app.py
echo.
pause
