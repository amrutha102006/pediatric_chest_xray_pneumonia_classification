@echo off
REM ==============================================================================
REM   LAUNCHER: Interactive GUI for CN Security Module & DIP Pipeline Continuation
REM ==============================================================================
cd /d "%~dp0"
echo Starting Graphical User Interface (GUI)...
echo.
if exist "%~dp0.venv\Scripts\python.exe" (
    set "PY_EXE=%~dp0.venv\Scripts\python.exe"
) else if exist "D:\medical_xray_project\.venv\Scripts\python.exe" (
    set "PY_EXE=D:\medical_xray_project\.venv\Scripts\python.exe"
) else (
    set "PY_EXE=python"
)
"%PY_EXE%" interactive_gui_app.py
if %ERRORLEVEL% NEQ 0 (
    echo.
    echo Application exited with code %ERRORLEVEL%.
    pause
)
