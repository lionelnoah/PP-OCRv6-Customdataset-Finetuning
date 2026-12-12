@echo off
setlocal enabledelayedexpansion

echo ======================================================================
echo [Train] PP-OCRv6 Keyboard Recognition Transfer Training Launcher
echo ======================================================================

set SCRIPT_DIR=%~dp0
cd /d "%SCRIPT_DIR%"

if not exist ".venv\Scripts\activate.bat" (
    echo [ERROR] Virtual environment .venv not found!
    echo Please run scripts\setup_env.bat first.
    exit /b 1
)

call .venv\Scripts\activate.bat

set CONFIG_FILE=configs\rec\PP-OCRv6_keyboard_5g.yml
set USE_GPU_OPT=

if /i "%~1"=="finetune" (
    echo Using Real Keyboard Fine-tune Profile ^(configs\rec\PP-OCRv6_keyboard_finetune_8g.yml^)
    set CONFIG_FILE=configs\rec\PP-OCRv6_keyboard_finetune_8g.yml
    shift
) else if /i "%~1"=="v2" (
    echo Using V2 Keyboard Fine-tune Profile ^(configs\rec\PP-OCRv6_keyboard_finetune_v2.yml^)
    set CONFIG_FILE=configs\rec\PP-OCRv6_keyboard_finetune_v2.yml
    shift
) else if /i "%~1"=="tiny" (
    echo Using Tiny Keyboard Fine-tune Profile ^(configs\rec\PP-OCRv6_keyboard_finetune_tiny.yml^)
    set CONFIG_FILE=configs\rec\PP-OCRv6_keyboard_finetune_tiny.yml
    shift
) else if /i "%~1"=="8g" (
    echo Using 8GB VRAM configuration ^(RTX 4060 Profile - configs\rec\PP-OCRv6_keyboard_finetune_8g.yml^)
    set CONFIG_FILE=configs\rec\PP-OCRv6_keyboard_finetune_8g.yml
    shift
) else if /i "%~1"=="5g" (
    echo Using 5GB VRAM configuration ^(Low-VRAM Profile^)
    set CONFIG_FILE=configs\rec\PP-OCRv6_keyboard_5g.yml
    shift
) else if /i "%~1"=="cpu" (
    echo Using CPU Training Mode
    set CONFIG_FILE=configs\rec\PP-OCRv6_keyboard_5g.yml
    set USE_GPU_OPT=Global.use_gpu=false
    shift
) else (
    set GPU_VRAM_MB=0
    for /f "usebackq tokens=1" %%M in (`nvidia-smi --query-gpu^=memory.total --format^=csv^,noheader^,nounits 2^>nul`) do (
        if "!GPU_VRAM_MB!"=="0" set GPU_VRAM_MB=%%M
    )
    if !GPU_VRAM_MB! GEQ 7000 (
        echo [Auto-Detect] Detected !GPU_VRAM_MB! MiB GPU VRAM ^(^>= 7000 MiB^) -^> Using 8GB VRAM configuration
        set CONFIG_FILE=configs\rec\PP-OCRv6_keyboard_8g.yml
    ) else (
        echo [Auto-Detect] Detected !GPU_VRAM_MB! MiB GPU VRAM -^> Defaulting to 5GB VRAM configuration
        echo ^(Tip: pass '8g' for 8GB+ VRAM, '5g' for 5GB VRAM, 'cpu' for CPU mode^)
        set CONFIG_FILE=configs\rec\PP-OCRv6_keyboard_5g.yml
    )
)

echo Starting training with: %CONFIG_FILE%
if /i "%~1"=="--dry-run" (
    echo [Dry-Run] Selected config: %CONFIG_FILE% ^| GPU option: %USE_GPU_OPT%
    exit /b 0
)

if not "%USE_GPU_OPT%"=="" (
    python tools\train_rec.py -c %CONFIG_FILE% -o %USE_GPU_OPT% %1 %2 %3 %4 %5 %6 %7 %8 %9
) else (
    python tools\train_rec.py -c %CONFIG_FILE% %1 %2 %3 %4 %5 %6 %7 %8 %9
)
