@echo off
setlocal enabledelayedexpansion

echo ======================================================================
echo [Setup] Initializing Python 3.10 Virtual Environment (.venv)...
echo ======================================================================

set SCRIPT_DIR=%~dp0
for %%I in ("%SCRIPT_DIR%..") do set PROJECT_DIR=%%~fI
cd /d "%PROJECT_DIR%"

set FORCE_RECREATE=0
if /i "%~1"=="--recreate" set FORCE_RECREATE=1
if /i "%~1"=="-r" set FORCE_RECREATE=1

set PYTHON_CMD=

:: Check py -3.10
py -3.10 -c "import sys; print(sys.version)" >nul 2>&1
if %ERRORLEVEL% equ 0 (
    set PYTHON_CMD=py -3.10
    goto :FOUND_PYTHON
)

:: Check known default Python 3.10 path
if exist "C:\Users\%USERNAME%\AppData\Local\Programs\Python\Python310\python.exe" (
    set PYTHON_CMD="C:\Users\%USERNAME%\AppData\Local\Programs\Python\Python310\python.exe"
    goto :FOUND_PYTHON
)

:: Check C:\Python310\python.exe
if exist "C:\Python310\python.exe" (
    set PYTHON_CMD="C:\Python310\python.exe"
    goto :FOUND_PYTHON
)

:: Check system python
python -c "import sys; exit(0 if sys.version_info.major==3 and sys.version_info.minor==10 else 1)" >nul 2>&1
if %ERRORLEVEL% equ 0 (
    set PYTHON_CMD=python
    goto :FOUND_PYTHON
)

echo [ERROR] Could not find Python 3.10!
echo Please make sure Python 3.10 is installed.
exit /b 1

:FOUND_PYTHON
echo Using Python executable: %PYTHON_CMD%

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
    echo Creating virtual environment at %PROJECT_DIR%\.venv...
    %PYTHON_CMD% -m venv .venv
    if !ERRORLEVEL! neq 0 (
        echo [ERROR] Failed to create virtual environment!
        exit /b 1
    )
    echo [OK] Virtual environment created at %PROJECT_DIR%\.venv.
) else (
    echo [INFO] Valid virtual environment .venv already exists at %PROJECT_DIR%\.venv.
)

if /i "%~1"=="--check-only" (
    echo [OK] Venv check/create complete ^(--check-only mode^).
    exit /b 0
)
if /i "%~2"=="--check-only" (
    echo [OK] Venv check/create complete ^(--check-only mode^).
    exit /b 0
)

echo Activating .venv...
call .venv\Scripts\activate.bat

echo Upgrading pip and wheel...
python -m pip install --upgrade pip setuptools wheel -i https://mirrors.aliyun.com/pypi/simple/ --trusted-host mirrors.aliyun.com

echo Installing PaddlePaddle-GPU and dependencies from requirements.txt...
echo (Using Aliyun and Tsinghua high-speed mirrors with Paddle official wheel links)
python -m pip install paddlepaddle-gpu==2.6.2 -i https://mirrors.aliyun.com/pypi/simple/ --extra-index-url https://pypi.tuna.tsinghua.edu.cn/simple -f https://www.paddlepaddle.org.cn/whl/windows/mkl/avx/stable.html --trusted-host mirrors.aliyun.com --trusted-host pypi.tuna.tsinghua.edu.cn --trusted-host www.paddlepaddle.org.cn
python -m pip install -r requirements.txt -i https://mirrors.aliyun.com/pypi/simple/ --extra-index-url https://pypi.tuna.tsinghua.edu.cn/simple --trusted-host mirrors.aliyun.com --trusted-host pypi.tuna.tsinghua.edu.cn

:: Ensure CUDA 11.8 & cuDNN 8 DLLs (cudnn64_8.dll, cublas64_11.dll) exist in .venv\Lib\site-packages\paddle\libs
:: when target machine has system CUDA 12.x (cudnn64_9.dll)
if not exist ".venv\Lib\site-packages\paddle\libs\cudnn64_8.dll" (
    if defined CONDA_PREFIX (
        if exist "%CONDA_PREFIX%\Lib\site-packages\nvidia\cudnn\bin\cudnn64_8.dll" (
            echo [Setup] Provisioning CUDA 11.8 ^& cuDNN 8 runtime DLLs from CONDA_PREFIX into .venv\Lib\site-packages\paddle\libs...
            for /d %%D in ("%CONDA_PREFIX%\Lib\site-packages\nvidia\*") do (
                if exist "%%~fD\bin\*.dll" copy /y "%%~fD\bin\*.dll" ".venv\Lib\site-packages\paddle\libs\" >nul
            )
        )
    ) else if defined CUDA_PATH (
        if exist "%CUDA_PATH%\bin\cudnn64_8.dll" (
            echo [Setup] Provisioning CUDA 11.8 ^& cuDNN 8 runtime DLLs from CUDA_PATH into .venv\Lib\site-packages\paddle\libs...
            copy /y "%CUDA_PATH%\bin\*.dll" ".venv\Lib\site-packages\paddle\libs\" >nul
        )
    )
)

echo ======================================================================
echo [Setup] Running Environment Verification...
echo ======================================================================
python scripts\verify_env.py

echo ======================================================================
echo [Setup] Complete! Virtual environment is ready at %PROJECT_DIR%\.venv
echo ======================================================================
