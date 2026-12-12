@echo off
setlocal enabledelayedexpansion

cd /d "%~dp0.."
set "PROJECT_ROOT=%CD%"
set "VENV_PYTHON=%PROJECT_ROOT%\.venv\Scripts\python.exe"

if not exist "%VENV_PYTHON%" (
    echo [ERROR] Virtual environment not found at: %VENV_PYTHON%
    echo Please run scripts\setup_env.bat first.
    pause
    exit /b 1
)

set "DICT_PATH=%PROJECT_ROOT%\configs\rec\keyboard_dict.txt"
set "DATA_DIR=%PROJECT_ROOT%\exampledata"

echo =======================================================
echo          PPOCRLabel v3.1.6 Keyboard Annotation Launcher
echo =======================================================
echo Project Root: %PROJECT_ROOT%
echo Data Dir:     %DATA_DIR%
echo Dict Path:    %DICT_PATH%
echo =======================================================
echo.

"%VENV_PYTHON%" "%PROJECT_ROOT%\scripts\launch_label.py" %*
if %ERRORLEVEL% NEQ 0 (
    echo.
    echo [ERROR] PPOCRLabel exited with error code: %ERRORLEVEL%
    pause
)
