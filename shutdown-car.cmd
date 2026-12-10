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
pushd "%REPO%"
"%PYTHON_EXE%" -m pc_client.handover.car_power shutdown %*
set "RESULT=%ERRORLEVEL%"
popd
echo.
pause
exit /b %RESULT%
