@echo off
REM Launcher script for the CN to DIP Continuation Demonstration
cd /d "%~dp0"
echo Starting CN to DIP Continuation Demo...
echo.
if exist "%~dp0.venv\Scripts\python.exe" (
    set "PY_EXE=%~dp0.venv\Scripts\python.exe"
) else if exist "D:\medical_xray_project\.venv\Scripts\python.exe" (
    set "PY_EXE=D:\medical_xray_project\.venv\Scripts\python.exe"
) else (
    set "PY_EXE=python"
)
"%PY_EXE%" demonstrate_cn_to_dip.py
echo.
pause
