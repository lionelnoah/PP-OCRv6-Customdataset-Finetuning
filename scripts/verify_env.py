"""
Environment and Hardware Verification Script
Verifies:
1. Python version (3.10 required) & .venv path ownership (relocation check)
2. PaddlePaddle GPU & CUDA acceleration + VRAM profile recommendation (5g vs 8g)
3. OpenVINO runtime & available devices (CPU, GPU, etc.)
4. PaddleOCR & vision dependencies
"""

import sys
import os


def check_python():
    print("=" * 60)
    print("[1/4] Checking Python & Virtual Environment Ownership...")
    project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    expected_venv = os.path.join(project_root, ".venv")
    exe_path = os.path.abspath(sys.executable)

    print(f"  Project root:      {project_root}")
    print(f"  Python executable: {exe_path}")
    print(f"  Python version:    {sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}")

    ver_ok = (sys.version_info.major == 3 and sys.version_info.minor == 10)
    if ver_ok:
        print("  [PASS] Python 3.10 detected.")
    else:
        print(f"  [WARN] Expected Python 3.10, found {sys.version_info.major}.{sys.version_info.minor}.")

    venv_env = os.environ.get("VIRTUAL_ENV", "")
    exe_in_project = os.path.normcase(exe_path).startswith(os.path.normcase(expected_venv))
    env_matches = (not venv_env) or (os.path.normcase(os.path.abspath(venv_env)) == os.path.normcase(expected_venv))

    if exe_in_project and env_matches:
        print(f"  [PASS] Virtual environment is properly bound to {expected_venv}")
        return ver_ok
    else:
        print(f"  [FAIL] Virtual environment path mismatch!")
        print(f"         Expected under: {expected_venv}")
        print(f"         Actual exe:     {exe_path}")
        if venv_env:
            print(f"         VIRTUAL_ENV:    {venv_env}")
        print("         Hint: Run 'scripts\\setup_env.bat --recreate' or 'scripts\\install_offline.bat --recreate' to rebuild .venv.")
        return False


def check_paddle():
    print("=" * 60)
    print("[2/4] Checking PaddlePaddle & CUDA GPU Acceleration...")
    try:
        import paddle
        print(f"  PaddlePaddle version: {paddle.__version__}")
        compiled_cuda = paddle.device.is_compiled_with_cuda()
        print(f"  Compiled with CUDA: {compiled_cuda}")

        device = paddle.device.get_device()
        print(f"  Current device: {device}")

        if compiled_cuda:
            # Run test tensor calculation on GPU
            paddle.device.set_device('gpu:0')
            a = paddle.to_tensor([1.5, 2.5, 3.5], dtype='float32')
            b = paddle.to_tensor([2.0, 2.0, 2.0], dtype='float32')
            c = a * b
            print(f"  GPU Tensor Test: {a.numpy()} * {b.numpy()} = {c.numpy()}")
            props = paddle.device.cuda.get_device_properties(0)
            vram_mb = props.total_memory / (1024 ** 2)
            print(f"  GPU Name: {props.name}")
            print(f"  Total GPU Memory: {vram_mb:.1f} MB")
            if vram_mb >= 7500:
                print("  [PROFILE] >= 7.5GB VRAM detected -> Recommended Profile: '8g' (configs/rec/PP-OCRv6_keyboard_8g.yml)")
            else:
                print("  [PROFILE] < 7.5GB VRAM detected -> Recommended Profile: '5g' (configs/rec/PP-OCRv6_keyboard_5g.yml)")
            print("  [PASS] PaddlePaddle-GPU CUDA acceleration is working properly!")
            return True
        else:
            print("  [WARN] PaddlePaddle is running in CPU-only mode. GPU acceleration is disabled.")
            return False
    except Exception as e:
        print(f"  [FAIL] Error checking PaddlePaddle: {e}")
        return False


def check_openvino():
    print("=" * 60)
    print("[3/4] Checking OpenVINO Production Runtime...")
    try:
        import openvino as ov
        print(f"  OpenVINO version: {ov.__version__}")
        core = ov.Core()
        devices = core.available_devices
        print(f"  Available OpenVINO Devices: {devices}")
        for dev in devices:
            dev_name = core.get_property(dev, "FULL_DEVICE_NAME")
            print(f"    - {dev}: {dev_name}")
        print("  [PASS] OpenVINO runtime initialized successfully.")
        return True
    except Exception as e:
        print(f"  [FAIL] Error checking OpenVINO: {e}")
        return False


def check_ocr_dependencies():
    print("=" * 60)
    print("[4/4] Checking PaddleOCR & Core Dependencies...")
    packages = ["cv2", "PIL", "yaml", "shapely", "numpy"]
    all_ok = True
    for pkg in packages:
        try:
            __import__(pkg)
            print(f"  [PASS] {pkg} imported successfully.")
        except Exception as e:
            print(f"  [FAIL] Missing package {pkg}: {e}")
            all_ok = False
    return all_ok


def main():
    print("Starting Environment Verification...")
    p1 = check_python()
    p2 = check_paddle()
    p3 = check_openvino()
    p4 = check_ocr_dependencies()
    print("=" * 60)
    if p1 and p2 and p3 and p4:
        print(">>> ALL CHECKS PASSED! The environment is ready for training and deployment. <<<")
        sys.exit(0)
    else:
        print(">>> SOME CHECKS FAILED OR HAD WARNINGS. Please inspect the log above. <<<")
        sys.exit(1)


if __name__ == "__main__":
    main()
