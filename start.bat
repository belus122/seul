@echo off
chcp 65001 >nul
title Localhost Server

rem ===== Settings =====
set PORT=8000

rem Move to the folder where this .bat file is located
cd /d "%~dp0"

rem Find Python (python first, then py launcher)
set PY=
where python >nul 2>nul
if %errorlevel%==0 (
    set PY=python
) else (
    where py >nul 2>nul
    if %errorlevel%==0 set PY=py
)

if "%PY%"=="" (
    echo [ERROR] Python was not found.
    echo Install Python from https://www.python.org/downloads/
    echo and check "Add python.exe to PATH" during installation.
    echo.
    pause
    exit /b 1
)

echo ==========================================
echo  Serving folder: %cd%
echo  Address       : http://localhost:%PORT%
echo  Press Ctrl+C to stop the server.
echo ==========================================
echo.

rem Open the browser after a short delay so the server is ready
start "" /b cmd /c "timeout /t 2 /nobreak >nul && start http://localhost:%PORT%"

%PY% -m http.server %PORT%

echo.
echo Server stopped.
pause