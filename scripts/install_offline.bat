@echo off
setlocal enabledelayedexpansion

echo ======================================================================
echo [Offline Install] Setting up Virtual Environment from Local Cache...
echo ======================================================================

set SCRIPT_DIR=%~dp0
for %%I in ("%SCRIPT_DIR%..") do set PROJECT_DIR=%%~fI
cd /d "%PROJECT_DIR%"

set FORCE_RECREATE=0
if /i "%~1"=="--recreate" set FORCE_RECREATE=1
if /i "%~1"=="-r" set FORCE_RECREATE=1

if not exist "packages" (
    echo [ERROR] packages\ folder not found!
    echo Please ensure packages\ contains cached wheel files ^(run scripts\bundle_env.bat on source machine^).
    exit /b 1
)

dir /b "packages\*.whl" >nul 2>&1
if %ERRORLEVEL% neq 0 (
    echo [ERROR] packages\ folder is empty ^(no .whl files found^)!
    echo Please run scripts\bundle_env.bat on a machine with internet access first, or use scripts\setup_env.bat for online install.
    exit /b 1
)

set PYTHON_CMD=

:: Check py -3.10
py -3.10 -c "import sys; print(sys.version)" >nul 2>&1
if %ERRORLEVEL% equ 0 (
    set PYTHON_CMD=py -3.10
    goto :FOUND_PYTHON
)

:: Check default path
if exist "C:\Users\%USERNAME%\AppData\Local\Programs\Python\Python310\python.exe" (
    set PYTHON_CMD="C:\Users\%USERNAME%\AppData\Local\Programs\Python\Python310\python.exe"
    goto :FOUND_PYTHON
)

:: Check C:\Python310
if exist "C:\Python310\python.exe" (
    set PYTHON_CMD="C:\Python310\python.exe"
    goto :FOUND_PYTHON
)

python -c "import sys; exit(0 if sys.version_info.major==3 and sys.version_info.minor==10 else 1)" >nul 2>&1
if %ERRORLEVEL% equ 0 (
    set PYTHON_CMD=python
    goto :FOUND_PYTHON
)

echo [ERROR] Python 3.10 is required on the target machine!
exit /b 1

:FOUND_PYTHON
echo Using Python: %PYTHON_CMD%

set NEED_VENV_BUILD=0
if not exist ".venv" (
    set NEED_VENV_BUILD=1
) else if "%FORCE_RECREATE%"=="1" (
    echo [INFO] --recreate flag specified. Removing existing .venv...
    rmdir /s /q ".venv"
    set NEED_VENV_BUILD=1
) else (
    if not exist ".venv\Scripts\python.exe" (
        echo [WARN] .venv\Scripts\python.exe is missing. Rebuilding .venv...
        rmdir /s /q ".venv"
        set NEED_VENV_BUILD=1
    ) else if not exist ".venv\Scripts\activate.bat" (
        echo [WARN] .venv\Scripts\activate.bat is missing. Rebuilding .venv...
        rmdir /s /q ".venv"
        set NEED_VENV_BUILD=1
    ) else (
        set "VENV_RECORDED_PATH="
        for /f "usebackq tokens=1,* delims==" %%A in (".venv\Scripts\activate.bat") do (
            if /i "%%A"=="set VIRTUAL_ENV" set "VENV_RECORDED_PATH=%%B"
        )
        if /i not "!VENV_RECORDED_PATH!"=="%PROJECT_DIR%\.venv" (
            echo [WARN] Detected relocated/copied .venv ^(recorded: "!VENV_RECORDED_PATH!", current: "%PROJECT_DIR%\.venv"^).
            echo [WARN] Automatically removing stale .venv and rebuilding for current machine/drive...
            rmdir /s /q ".venv"
            set NEED_VENV_BUILD=1
        ) else (
            ".venv\Scripts\python.exe" -c "import sys; exit(0)" >nul 2>&1
            if !ERRORLEVEL! neq 0 (
                echo [WARN] Existing .venv\Scripts\python.exe failed health check ^(base Python path in pyvenv.cfg may be invalid^).
                echo [WARN] Automatically removing stale .venv and rebuilding...
                rmdir /s /q ".venv"
                set NEED_VENV_BUILD=1
            )
        )
    )
)

if "%NEED_VENV_BUILD%"=="1" (
    echo Creating clean virtual environment at %PROJECT_DIR%\.venv...
    %PYTHON_CMD% -m venv .venv
    if !ERRORLEVEL! neq 0 (
        echo [ERROR] Failed to create .venv!
        exit /b 1
    )
    echo [OK] Virtual environment created at %PROJECT_DIR%\.venv.
) else (
    echo [INFO] Valid virtual environment .venv already exists at %PROJECT_DIR%\.venv.
)

echo Activating .venv...
call .venv\Scripts\activate.bat

echo Installing packages completely offline from packages\ directory...
python -m pip install --no-index --find-links=packages pip setuptools wheel
python -m pip install --no-index --find-links=packages -r requirements.txt

echo ======================================================================
echo [Offline Install] Verifying target environment...
echo ======================================================================
python scripts\verify_env.py

echo ======================================================================
echo [Offline Install] Done! Ready to train on target machine.
echo ======================================================================
