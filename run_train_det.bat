@echo off
setlocal enabledelayedexpansion

echo ======================================================================
echo [Train] PP-OCRv6 DB Text Detection Transfer Training Launcher
echo ======================================================================

set SCRIPT_DIR=%~dp0
cd /d "%SCRIPT_DIR%"

if not exist ".venv\Scripts\activate.bat" (
    echo [ERROR] Virtual environment .venv not found!
    echo Please run scripts\setup_env.bat first.
    exit /b 1
)

call .venv\Scripts\activate.bat

set CONFIG_FILE=configs\det\PP-OCRv6_det_keyboard_finetune.yml
set USE_GPU_OPT=

if /i "%~1"=="finetune" (
    echo Using Real Keyboard Detection Fine-tune Profile
    set CONFIG_FILE=configs\det\PP-OCRv6_det_keyboard_finetune.yml
    shift
) else if /i "%~1"=="v2" (
    echo Using V2 Keyboard Detection Fine-tune Profile
    set CONFIG_FILE=configs\det\PP-OCRv6_det_keyboard_finetune_v2.yml
    shift
) else if /i "%~1"=="tiny" (
    echo Using Tiny Keyboard Detection Fine-tune Profile
    set CONFIG_FILE=configs\det\PP-OCRv6_det_keyboard_finetune_tiny.yml
    shift
) else if /i "%~1"=="default" (
    set CONFIG_FILE=configs\det\PP-OCRv6_det_keyboard.yml
    shift
)

if "%1"=="cpu" (
    echo Using CPU Training Mode
    set USE_GPU_OPT=Global.use_gpu=false
    shift
)

echo Starting DB detection training with: %CONFIG_FILE%
if not "%USE_GPU_OPT%"=="" (
    python tools\train_det.py -c %CONFIG_FILE% -o %USE_GPU_OPT% %1 %2 %3 %4 %5 %6 %7 %8 %9
) else (
    python tools\train_det.py -c %CONFIG_FILE% %1 %2 %3 %4 %5 %6 %7 %8 %9
)
