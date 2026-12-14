@echo off
chcp 65001 >nul
setlocal
set "REPO=%~dp0"
set "PYTHON_EXE=%REPO%.venv\Scripts\python.exe"
if not exist "%PYTHON_EXE%" (
    echo Python environment not found: %PYTHON_EXE%
    pause
    exit /b 1
)
set "PYTHONIOENCODING=utf-8"
"%PYTHON_EXE%" "%REPO%pc_client\arm_demo.py" --home-only --execute %*
set "RESULT=%ERRORLEVEL%"
echo.
pause
exit /b %RESULT%
