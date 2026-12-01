@echo off
setlocal
title ARGUS Surveillance Intelligence Live Platform
echo ==============================================================
echo       ARGUS - Adaptive Relational Graph Understanding
echo      Edge-Viable Causal Graph-Transformer Surveillance
echo ==============================================================
echo.
cd /d "%~dp0"

set "PYTHON_EXE="
if exist ".venv\Scripts\python.exe" (
    set "PYTHONPATH=%~dp0;%PYTHONPATH%"
    ".venv\Scripts\python.exe" -c "import torch" >nul 2>&1
    if not errorlevel 1 (
        set "PYTHON_EXE=.venv\Scripts\python.exe"
    )
)

if not defined PYTHON_EXE (
    if exist ".testdeps" (
        set "PYTHONPATH=%~dp0.testdeps;%~dp0;%PYTHONPATH%"
    ) else (
        set "PYTHONPATH=%~dp0;%PYTHONPATH%"
    )
    if exist ".venv\Scripts\python.exe" (
        ".venv\Scripts\python.exe" -c "import torch" >nul 2>&1
        if not errorlevel 1 (
            set "PYTHON_EXE=.venv\Scripts\python.exe"
        )
    )
)

if not defined PYTHON_EXE (
    where python >nul 2>&1
    if not errorlevel 1 (
        python -c "import torch" >nul 2>&1
        if not errorlevel 1 (
            set "PYTHON_EXE=python"
        )
    )
)

if not defined PYTHON_EXE (
    echo [ERROR] No Python interpreter capable of importing torch was found.
    echo         Checked .venv\Scripts\python.exe and system python ^(with PYTHONPATH=%PYTHONPATH%^).
    pause
    exit /b 1
)

echo [*] Using Python: %PYTHON_EXE%
echo [*] Initializing ARGUS Platform at http://127.0.0.1:7860...

start /b "" powershell -NoProfile -ExecutionPolicy Bypass -Command "for ($i = 0; $i -lt 120; $i++) { try { $c = New-Object System.Net.Sockets.TcpClient('127.0.0.1', 7860); $c.Close(); Start-Process 'http://127.0.0.1:7860'; break } catch { Start-Sleep -Milliseconds 500 } }"

"%PYTHON_EXE%" web_demo.py --port 7860 --host 127.0.0.1 --checkpoint outputs\checkpoints_rlvd\best.pt

if errorlevel 1 (
    echo.
    echo [ERROR] Web demo exited with an error code.
    pause
)
endlocal
