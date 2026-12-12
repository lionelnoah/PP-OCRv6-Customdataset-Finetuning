@echo off
setlocal enabledelayedexpansion

echo ======================================================================
echo [Bundle] Caching All Dependencies for Offline Relocatable Deployment...
echo ======================================================================

set SCRIPT_DIR=%~dp0
set PROJECT_DIR=%SCRIPT_DIR%..
cd /d "%PROJECT_DIR%"

if not exist ".venv\Scripts\activate.bat" (
    echo [ERROR] Virtual environment .venv not found!
    echo Please run scripts\setup_env.bat first before bundling.
    exit /b 1
)

echo Activating .venv...
call .venv\Scripts\activate.bat

if not exist "packages" (
    mkdir packages
)

echo Downloading wheel packages into packages\ directory...
python -m pip download -r requirements.txt -d packages -i https://mirrors.aliyun.com/pypi/simple/ --extra-index-url https://pypi.tuna.tsinghua.edu.cn/simple -f https://www.paddlepaddle.org.cn/whl/windows/mkl/avx/stable.html --trusted-host mirrors.aliyun.com --trusted-host pypi.tuna.tsinghua.edu.cn --trusted-host www.paddlepaddle.org.cn
python -m pip download pip setuptools wheel -d packages -i https://mirrors.aliyun.com/pypi/simple/ --trusted-host mirrors.aliyun.com

echo ======================================================================
echo [Bundle] Package cache complete!
echo Packages cached in: %PROJECT_DIR%\packages
echo To deploy on another machine:
echo   1. Copy the entire project folder to the target machine.
echo   2. Run scripts\install_offline.bat
echo ======================================================================
