#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
One-Click Offline Keyboard Annotation Bundle Builder.
Packages a zero-install, relocatable Python 3.10 runtime + OpenVINO Keyboard OCR Engine
+ Customized PPOCRLabel v3.1.6 + 30 Example Images + Batch Workflows into:
  - release/keyboard_annotation_offline_bundle/
  - release/keyboard_annotation_offline_bundle.zip
"""

import os
import sys
import shutil
import zipfile
import time

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BASE_PYTHON_DIR = sys.base_prefix
VENV_SITE_PACKAGES = os.path.join(PROJECT_ROOT, ".venv", "Lib", "site-packages")

BUNDLE_NAME = "keyboard_annotation_offline_bundle"
BUNDLE_DIR = os.path.join(PROJECT_ROOT, "release", BUNDLE_NAME)
BUNDLE_ZIP = os.path.join(PROJECT_ROOT, "release", f"{BUNDLE_NAME}.zip")


# Whitelist of site-packages items required for PPOCRLabel GUI + OpenVINO CPU inference
SITE_PACKAGES_WHITELIST = [
    "PyQt5",
    "PyQt5-5.15.11.dist-info",
    "PyQt5_Qt5-5.15.2.dist-info",
    "pyqt5_sip-12.20.0.dist-info",
    "cv2",
    "opencv_python-4.11.0.86.dist-info",
    "numpy",
    "numpy.libs",
    "numpy-1.26.4.dist-info",
    "PIL",
    "pillow-12.3.0.dist-info",
    "openvino",
    "openvino-2026.4.1.dist-info",
    "openvino_telemetry",
    "openvino_telemetry-2025.2.0.dist-info",
    "shapely",
    "shapely.libs",
    "shapely-2.1.2.dist-info",
    "pyclipper",
    "pyclipper-1.4.0.dist-info",
    "openpyxl",
    "openpyxl-3.1.5.dist-info",
    "et_xmlfile",
    "et_xmlfile-2.0.0.dist-info",
    "yaml",
    "_yaml",
    "PyYAML-6.0.2.dist-info",
    "packaging",
    "packaging-26.3.dist-info",
    "tqdm",
    "tqdm-4.70.1.dist-info",
    "colorama",
    "colorama-0.4.6.dist-info",
    "six.py",
    "six-1.17.0.dist-info",
    "typing_extensions.py",
    "typing_extensions-4.16.0.dist-info",
    "PPOCRLabel",
    "ppocrlabel-3.1.6.dist-info",
]

# Stdlib directories not needed in offline annotation runtime
STDLIB_EXCLUDES = {
    "site-packages",
    "test",
    "tests",
    "idlelib",
    "tkinter",
    "turtledemo",
    "ensurepip",
    "pydoc_data",
    "lib2to3",
    "distutils",
    "__pycache__",
}


def copy_clean_tree(src, dst, ignore_names=None):
    ignore_set = set(ignore_names or [])

    def _ignore(path, names):
        ignored = {n for n in names if n in ignore_set or n == "__pycache__" or n.endswith(".pyc")}
        return ignored

    shutil.copytree(src, dst, ignore=_ignore, dirs_exist_ok=True)


def build_portable_python_env(py_env_dir):
    print(f"[1/6] Building standalone Python 3.10 runtime in: {py_env_dir}")
    os.makedirs(py_env_dir, exist_ok=True)

    # 1. Copy root executables and DLLs from base Python 3.10
    root_files = [
        "python.exe",
        "pythonw.exe",
        "python3.dll",
        "python310.dll",
        "vcruntime140.dll",
        "vcruntime140_1.dll",
        "LICENSE.txt",
    ]
    for fname in root_files:
        src_f = os.path.join(BASE_PYTHON_DIR, fname)
        if os.path.exists(src_f):
            shutil.copy2(src_f, os.path.join(py_env_dir, fname))

    #Also copy msvcp140.dll from PyQt5/Qt5/bin or system if available so bare Windows machines never miss VC++ runtime
    pyqt_msvcp = os.path.join(VENV_SITE_PACKAGES, "PyQt5", "Qt5", "bin", "msvcp140.dll")
    if os.path.exists(pyqt_msvcp):
        shutil.copy2(pyqt_msvcp, os.path.join(py_env_dir, "msvcp140.dll"))

    # 2. Copy DLLs/ (excluding Tkinter/Tcl binaries)
    dll_src = os.path.join(BASE_PYTHON_DIR, "DLLs")
    dll_dst = os.path.join(py_env_dir, "DLLs")
    copy_clean_tree(
        dll_src,
        dll_dst,
        ignore_names={"_tkinter.pyd", "tcl86t.dll", "tk86t.dll", "_testcapi.pyd", "_testinternalcapi.pyd", "_testbuffer.pyd"},
    )

    # 3. Copy Standard Library Lib/ (excluding site-packages and test/tk bloat)
    lib_src = os.path.join(BASE_PYTHON_DIR, "Lib")
    lib_dst = os.path.join(py_env_dir, "Lib")
    copy_clean_tree(lib_src, lib_dst, ignore_names=STDLIB_EXCLUDES)

    # 4. Copy whitelisted site-packages from .venv
    sp_dst = os.path.join(lib_dst, "site-packages")
    os.makedirs(sp_dst, exist_ok=True)
    for item in SITE_PACKAGES_WHITELIST:
        s_path = os.path.join(VENV_SITE_PACKAGES, item)
        d_path = os.path.join(sp_dst, item)
        if not os.path.exists(s_path):
            print(f"  [WARN] Optional whitelist item not found: {item}")
            continue
        if os.path.isdir(s_path):
            copy_clean_tree(s_path, d_path)
        else:
            shutil.copy2(s_path, d_path)

    # 5. Prune non-CPU / non-IR plugins and unused heavy binaries inside site-packages to keep bundle compact
    ov_libs = os.path.join(sp_dst, "openvino", "libs")
    if os.path.exists(ov_libs):
        prune_ov = [
            "openvino_intel_npu_compiler.dll",
            "openvino_intel_npu_plugin.dll",
            "openvino_intel_gpu_plugin.dll",
            "openvino_auto_batch_plugin.dll",
            "openvino_auto_plugin.dll",
            "openvino_hetero_plugin.dll",
            "openvino_onnx_frontend.dll",
            "openvino_pytorch_frontend.dll",
            "openvino_tensorflow_frontend.dll",
            "openvino_tensorflow_lite_frontend.dll",
            "openvino_paddle_frontend.dll",
            "openvino_gguf_frontend.dll",
            "openvino.lib",
            "openvino_c.lib",
            "cache.json",
        ]
        for pf in prune_ov:
            p_path = os.path.join(ov_libs, pf)
            if os.path.exists(p_path):
                os.remove(p_path)

    cv2_dir = os.path.join(sp_dst, "cv2")
    if os.path.exists(cv2_dir):
        ffmpeg_dll = os.path.join(cv2_dir, "opencv_videoio_ffmpeg4110_64.dll")
        if os.path.exists(ffmpeg_dll):
            os.remove(ffmpeg_dll)
        cv2_data = os.path.join(cv2_dir, "data")
        if os.path.exists(cv2_data):
            shutil.rmtree(cv2_data)

    pyqt_qt5 = os.path.join(sp_dst, "PyQt5", "Qt5")
    if os.path.exists(pyqt_qt5):
        for unused_sub in ["qml", "qsci", "translations"]:
            sub_p = os.path.join(pyqt_qt5, unused_sub)
            if os.path.exists(sub_p):
                shutil.rmtree(sub_p)
        pyqt_bin = os.path.join(pyqt_qt5, "bin")
        for unused_dll in [
            "Qt5Designer.dll",
            "Qt5Quick.dll",
            "Qt5QuickTemplates2.dll",
            "Qt5QuickControls2.dll",
            "Qt5QuickParticles.dll",
            "Qt5QuickShapes.dll",
            "Qt5QuickTest.dll",
            "Qt5QuickWidgets.dll",
            "Qt5Qml.dll",
            "Qt5QmlModels.dll",
            "Qt5QmlWorkerScript.dll",
            "Qt5Location.dll",
            "Qt5Positioning.dll",
            "Qt5PositioningQuick.dll",
            "Qt5XmlPatterns.dll",
            "Qt5Sensors.dll",
            "Qt5SerialPort.dll",
            "Qt5WebSockets.dll",
            "Qt5WebChannel.dll",
            "Qt5Multimedia.dll",
            "Qt5MultimediaQuick.dll",
            "Qt5MultimediaWidgets.dll",
            "Qt5Bluetooth.dll",
            "Qt5Nfc.dll",
            "Qt5RemoteObjects.dll",
            "Qt5Help.dll",
            "Qt5Sql.dll",
            "Qt5Test.dll",
            "Qt5DBus.dll",
            "d3dcompiler_47.dll",
            "libGLESv2.dll",
            "libEGL.dll",
        ]:
            dll_p = os.path.join(pyqt_bin, unused_dll)
            if os.path.exists(dll_p):
                os.remove(dll_p)

    # 6. Write python310._pth for strict isolation from host machine environment
    pth_path = os.path.join(py_env_dir, "python310._pth")
    with open(pth_path, "w", encoding="utf-8") as f:
        f.write("DLLs\n")
        f.write("Lib\n")
        f.write("Lib/site-packages\n")
        f.write("../app\n")
        f.write("import site\n")


def build_app_directory(app_dir):
    print(f"[2/6] Populating application code, OpenVINO models & configs in: {app_dir}")
    os.makedirs(app_dir, exist_ok=True)

    # 1. Copy customized PPOCRLabel into app/PPOCRLabel as well for easy inspection
    ppocr_label_src = os.path.join(VENV_SITE_PACKAGES, "PPOCRLabel")
    ppocr_label_dst = os.path.join(app_dir, "PPOCRLabel")
    copy_clean_tree(ppocr_label_src, ppocr_label_dst)

    # 2. Copy OpenVINO Det & Rec models (V2)
    det_src_dir = os.path.join(PROJECT_ROOT, "output", "inference_v2", "det")
    rec_src_dir = os.path.join(PROJECT_ROOT, "output", "inference_v2", "rec")
    det_dst_dir = os.path.join(app_dir, "models", "det")
    rec_dst_dir = os.path.join(app_dir, "models", "rec")
    os.makedirs(det_dst_dir, exist_ok=True)
    os.makedirs(rec_dst_dir, exist_ok=True)

    for ext in [".xml", ".bin"]:
        shutil.copy2(
            os.path.join(det_src_dir, f"det_openvino{ext}"),
            os.path.join(det_dst_dir, f"det_openvino{ext}"),
        )
        shutil.copy2(
            os.path.join(rec_src_dir, f"rec_openvino{ext}"),
            os.path.join(rec_dst_dir, f"rec_openvino{ext}"),
        )

    # 3. Copy configs (keyboard_dict.txt + symbol_quickref.txt)
    cfg_dst_dir = os.path.join(app_dir, "configs")
    os.makedirs(cfg_dst_dir, exist_ok=True)
    shutil.copy2(
        os.path.join(PROJECT_ROOT, "configs", "rec", "keyboard_dict.txt"),
        os.path.join(cfg_dst_dir, "keyboard_dict.txt"),
    )
    quickref_src = os.path.join(
        PROJECT_ROOT, "release", "keyboard_ocr_openvino_cpp_bundle", "configs", "symbol_quickref.txt"
    )
    if os.path.exists(quickref_src):
        shutil.copy2(quickref_src, os.path.join(cfg_dst_dir, "symbol_quickref.txt"))

    # 4. Write app/scripts/ (launch_label.py, batch_preannotate.py, verify_and_convert_annotations.py)
    scripts_dir = os.path.join(app_dir, "scripts")
    os.makedirs(scripts_dir, exist_ok=True)

    write_bundle_scripts(scripts_dir)


def write_bundle_scripts(scripts_dir):
    # --- 1. launch_label.py ---
    launch_code = '''#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Offline Relocatable Launcher for PPOCRLabel v3.1.6 with Built-in OpenVINO Keyboard OCR.
"""

import os
import sys

if sys.platform.startswith("win"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
APP_DIR = os.path.dirname(SCRIPT_DIR)
BUNDLE_ROOT = os.path.dirname(APP_DIR)

if APP_DIR not in sys.path:
    sys.path.insert(0, APP_DIR)

# Ensure Qt platform plugin and DLL search paths are configured before importing PyQt5
PY_ENV_DIR = os.path.join(BUNDLE_ROOT, "python_env")
SITE_PACKAGES = os.path.join(PY_ENV_DIR, "Lib", "site-packages")
QT_PLUGINS = os.path.join(SITE_PACKAGES, "PyQt5", "Qt5", "plugins")
if os.path.exists(QT_PLUGINS):
    os.environ["QT_QPA_PLATFORM_PLUGIN_PATH"] = os.path.join(QT_PLUGINS, "platforms")

for dll_sub in [
    os.path.join(SITE_PACKAGES, "PyQt5", "Qt5", "bin"),
    os.path.join(SITE_PACKAGES, "openvino", "libs"),
    os.path.join(SITE_PACKAGES, "numpy.libs"),
    os.path.join(SITE_PACKAGES, "shapely.libs"),
]:
    if os.path.exists(dll_sub):
        os.environ["PATH"] = dll_sub + os.pathsep + os.environ.get("PATH", "")
        if hasattr(os, "add_dll_directory"):
            try:
                os.add_dll_directory(dll_sub)
            except Exception:
                pass


def setup_settings(data_dir):
    try:
        from PPOCRLabel.libs.settings import Settings
        import PPOCRLabel.libs.constants as c

        s = Settings()
        s.load()
        s[c.SETTING_LAST_OPEN_DIR] = data_dir
        s[c.SETTING_SAVE_DIR] = data_dir
        s[c.SETTING_AUTO_SAVE] = True
        s.save()
        print(f"[OK] Pre-configured PPOCRLabel workspace to: {data_dir}")
    except Exception as e:
        print(f"[WARN] Failed to pre-seed PPOCRLabel settings: {e}")


def main():
    data_dir = os.path.abspath(os.path.join(BUNDLE_ROOT, "exampledata"))
    dict_path = os.path.abspath(os.path.join(APP_DIR, "configs", "keyboard_dict.txt"))
    det_xml = os.path.abspath(os.path.join(APP_DIR, "models", "det", "det_openvino.xml"))
    rec_xml = os.path.abspath(os.path.join(APP_DIR, "models", "rec", "rec_openvino.xml"))

    setup_settings(data_dir)

    user_args = sys.argv[1:]
    args = [
        "PPOCRLabel",
        "--lang",
        "ch",
        "--gpu",
        "False",
        "--det_model_dir",
        det_xml,
        "--rec_model_dir",
        rec_xml,
        "--rec_char_dict_path",
        dict_path,
    ]

    font_candidates = [
        r"C:\\Windows\\Fonts\\seguiemj.ttf",
        r"C:\\Windows\\Fonts\\segoeui.ttf",
        r"C:\\Windows\\Fonts\\msyh.ttc",
        r"C:\\Windows\\Fonts\\simhei.ttf",
    ]
    for font_p in font_candidates:
        if os.path.exists(font_p):
            args.extend(["--label_font_path", font_p])
            break

    for a in user_args:
        args.append(a)

    print(f"Launching Offline PPOCRLabel v3.1.6 with OpenVINO Keyboard OCR Engine...")
    from PPOCRLabel.PPOCRLabel import get_main_app

    app, win = get_main_app(args)

    try:
        if hasattr(win, "importDirImages") and os.path.exists(data_dir):
            win.importDirImages(data_dir)
            print(f"[OK] Automatically loaded {len(win.mImgList)} images from: {data_dir}")
    except Exception as e:
        print(f"[INFO] Auto-import info: {e}")

    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
'''
    with open(os.path.join(scripts_dir, "launch_label.py"), "w", encoding="utf-8") as f:
        f.write(launch_code)

    # --- 2. batch_preannotate.py ---
    preannotate_code = '''#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Offline Batch Pre-Annotation Script using Built-in OpenVINO Keyboard OCR Engine.
Generates PPOCRLabel-compatible Label.txt and fileState.txt for a folder of keyboard images.
"""

import os
import sys
import json
import time
import shutil
import argparse
import cv2
import numpy as np

if sys.platform.startswith("win"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
APP_DIR = os.path.dirname(SCRIPT_DIR)
BUNDLE_ROOT = os.path.dirname(APP_DIR)

if APP_DIR not in sys.path:
    sys.path.insert(0, APP_DIR)

from PPOCRLabel.libs.openvino_ocr import OpenVINOKeyboardOCR


def natural_image_list(data_dir):
    exts = {".png", ".jpg", ".jpeg", ".bmp"}
    files = [
        f
        for f in os.listdir(data_dir)
        if os.path.isfile(os.path.join(data_dir, f)) and os.path.splitext(f)[1].lower() in exts
    ]

    def _key(name):
        stem = os.path.splitext(name)[0]
        return (0, int(stem)) if stem.isdigit() else (1, name.lower())

    return sorted(files, key=_key)


def main():
    parser = argparse.ArgumentParser(description="Batch Pre-Annotate Keyboard Images Offline (OpenVINO)")
    parser.add_argument(
        "--dir",
        type=str,
        default=os.path.join(BUNDLE_ROOT, "exampledata"),
        help="Target image directory to pre-annotate (default: exampledata/)",
    )
    args = parser.parse_args()

    data_dir = os.path.abspath(args.dir)
    if not os.path.exists(data_dir):
        print(f"[ERROR] Target directory does not exist: {data_dir}")
        sys.exit(1)

    det_xml = os.path.join(APP_DIR, "models", "det", "det_openvino.xml")
    rec_xml = os.path.join(APP_DIR, "models", "rec", "rec_openvino.xml")
    dict_path = os.path.join(APP_DIR, "configs", "keyboard_dict.txt")

    engine = OpenVINOKeyboardOCR(
        rec_model_path=rec_xml,
        det_model_path=det_xml,
        dict_path=dict_path,
        device="CPU",
    )

    images = natural_image_list(data_dir)
    if not images:
        print(f"[WARN] No images (.png/.jpg/.jpeg/.bmp) found in: {data_dir}")
        sys.exit(0)

    folder_name = os.path.basename(data_dir.rstrip("\\\\/"))
    label_path = os.path.join(data_dir, "Label.txt")
    filestate_path = os.path.join(data_dir, "fileState.txt")

    # Backup existing Label.txt if present
    if os.path.exists(label_path):
        bak_path = label_path + ".bak"
        shutil.copy2(label_path, bak_path)
        print(f"[INFO] Backed up existing Label.txt to: {bak_path}")

    label_records = {}
    filestate_records = {}
    t_start = time.time()

    print(f"\\nStarting OpenVINO offline pre-annotation on {len(images)} images in: {data_dir}")
    for idx, img_name in enumerate(images, 1):
        img_path = os.path.join(data_dir, img_name)
        im = cv2.imdecode(np.fromfile(img_path, dtype=np.uint8), cv2.IMREAD_COLOR)
        if im is None:
            print(f"[WARN] Failed to decode image: {img_path}")
            continue

        preds, lat = engine.infer_image_array(im)
        preds = sorted(
            preds,
            key=lambda p: (int(p["center"][1] // 40) * 40, int(p["center"][0])),
        )
        boxes_out = [
            {
                "transcription": p["text"],
                "points": [[int(pt[0]), int(pt[1])] for pt in p["points"]],
                "difficult": False,
            }
            for p in preds
        ]
        rel_key = f"{folder_name}/{img_name}"
        label_records[rel_key] = boxes_out
        filestate_records[rel_key] = 1
        print(f"  [{idx:02d}/{len(images):02d}] {img_name}: {len(boxes_out)} keys ({lat['total_ms']:.1f} ms)")

    with open(label_path, "w", encoding="utf-8") as f:
        for k, v in label_records.items():
            f.write(f"{k}\\t{json.dumps(v, ensure_ascii=False)}\\n")

    with open(filestate_path, "w", encoding="utf-8") as f:
        for k, v in filestate_records.items():
            f.write(f"{k}\\t{v}\\n")

    elapsed = time.time() - t_start
    print("\\n=======================================================")
    print("[DONE] Offline OpenVINO Pre-Annotation Complete!")
    print(f"  - Images processed : {len(label_records)}")
    print(f"  - Total time       : {elapsed:.2f} s")
    print(f"  - Saved Labels     : {label_path}")
    print(f"  - Saved FileState  : {filestate_path}")
    print("=======================================================")


if __name__ == "__main__":
    main()
'''
    with open(os.path.join(scripts_dir, "batch_preannotate.py"), "w", encoding="utf-8") as f:
        f.write(preannotate_code)

    # --- 3. verify_and_convert_annotations.py ---
    src_verify = os.path.join(PROJECT_ROOT, "scripts", "verify_and_convert_annotations.py")
    with open(src_verify, "r", encoding="utf-8") as f:
        verify_code = f.read()

    # Adjust default paths to be relative to BUNDLE_ROOT
    old_main = '''def main():
    parser = argparse.ArgumentParser(description="Verify and Convert PPOCRLabel Annotations")
    parser.add_argument("--label_file", type=str, default="exampledata/Label.txt", help="Path to Label.txt")
    parser.add_argument("--dict_file", type=str, default="configs/rec/keyboard_dict.txt", help="Path to dictionary")
    parser.add_argument("--raw_dir", type=str, default="exampledata", help="Directory of raw images")
    parser.add_argument("--export_dir", type=str, default=None, help="Directory to export datasets")
    args = parser.parse_args()'''

    new_main = '''def main():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    app_dir = os.path.dirname(script_dir)
    bundle_root = os.path.dirname(app_dir)
    parser = argparse.ArgumentParser(description="Verify and Convert PPOCRLabel Annotations")
    parser.add_argument("--label_file", type=str, default=os.path.join(bundle_root, "exampledata", "Label.txt"), help="Path to Label.txt")
    parser.add_argument("--dict_file", type=str, default=os.path.join(app_dir, "configs", "keyboard_dict.txt"), help="Path to dictionary")
    parser.add_argument("--raw_dir", type=str, default=os.path.join(bundle_root, "exampledata"), help="Directory of raw images")
    parser.add_argument("--export_dir", type=str, default=os.path.join(bundle_root, "exampledata", "dataset"), help="Directory to export datasets")
    args = parser.parse_args()'''

    verify_code = verify_code.replace(old_main, new_main)
    with open(os.path.join(scripts_dir, "verify_and_convert_annotations.py"), "w", encoding="utf-8") as f:
        f.write(verify_code)


def copy_exampledata_and_docs(bundle_dir):
    print("[3/6] Copying default 30 exampledata images, annotations, and SOP docs...")
    ex_src = os.path.join(PROJECT_ROOT, "exampledata")
    ex_dst = os.path.join(bundle_dir, "exampledata")
    os.makedirs(ex_dst, exist_ok=True)

    for i in range(1, 31):
        img_name = f"{i}.png"
        src_p = os.path.join(ex_src, img_name)
        if os.path.exists(src_p):
            shutil.copy2(src_p, os.path.join(ex_dst, img_name))

    for meta_file in ["Label.txt", "fileState.txt"]:
        src_m = os.path.join(ex_src, meta_file)
        if os.path.exists(src_m):
            shutil.copy2(src_m, os.path.join(ex_dst, meta_file))

    docs_dst = os.path.join(bundle_dir, "docs")
    os.makedirs(docs_dst, exist_ok=True)
    shutil.copy2(
        os.path.join(PROJECT_ROOT, "docs", "annotation_guide.md"),
        os.path.join(docs_dst, "键盘图像标注规范与作业指导书.md"),
    )
    shutil.copy2(
        os.path.join(PROJECT_ROOT, "docs", "KEYBOARD_ANNOTATION_SOP.md"),
        os.path.join(docs_dst, "键盘OCR数据标注操作规程_SOP.md"),
    )


def write_root_bat_and_readme(bundle_dir):
    print("[4/6] Writing root one-click .bat launchers and offline user guide...")

    env_header = '''@echo off
chcp 65001 >nul
setlocal enabledelayedexpansion

cd /d "%~dp0"
set "BUNDLE_ROOT=%CD%"
set "PY_ENV=%BUNDLE_ROOT%\\python_env"
set "PYTHON_EXE=%PY_ENV%\\python.exe"
set "SITE_PKGS=%PY_ENV%\\Lib\\site-packages"

set "PYTHONNOUSERSITE=1"
set "PYTHONPATH=%BUNDLE_ROOT%\\app;%PY_ENV%\\Lib;%SITE_PKGS%"
set "QT_QPA_PLATFORM_PLUGIN_PATH=%SITE_PKGS%\\PyQt5\\Qt5\\plugins\\platforms"
set "PATH=%PY_ENV%;%PY_ENV%\\DLLs;%SITE_PKGS%\\PyQt5\\Qt5\\bin;%SITE_PKGS%\\openvino\\libs;%SITE_PKGS%\\numpy.libs;%SITE_PKGS%\\shapely.libs;%PATH%"

if not exist "%PYTHON_EXE%" (
    echo [ERROR] Built-in Python runtime not found at: %PYTHON_EXE%
    pause
    exit /b 1
)
'''

    bat1 = (
        env_header
        + '''
echo ======================================================================
echo       PPOCRLabel v3.1.6 键盘图像离线标注工具 (OpenVINO 智能预标注版)
echo ======================================================================
echo 工作目录: %BUNDLE_ROOT%\\exampledata
echo 字符字典: %BUNDLE_ROOT%\\app\\configs\\keyboard_dict.txt
echo ======================================================================
echo.

"%PYTHON_EXE%" "%BUNDLE_ROOT%\\app\\scripts\\launch_label.py" %*
if %ERRORLEVEL% NEQ 0 (
    echo.
    echo [ERROR] 标注工具异常退出，错误码: %ERRORLEVEL%
    pause
)
'''
    )
    with open(os.path.join(bundle_dir, "1_启动标注工具.bat"), "w", encoding="utf-8") as f:
        f.write(bat1.replace("\n", "\r\n"))

    bat2 = (
        env_header
        + '''
set "TARGET_DIR=%BUNDLE_ROOT%\\exampledata"
if not "%~1"=="" set "TARGET_DIR=%~1"

echo ======================================================================
echo       OpenVINO 键盘图像离线一键批量预标注
echo ======================================================================
echo 目标图片目录: %TARGET_DIR%
echo (提示: 也可直接将任意图片文件夹拖拽到本脚本图标上执行批量预标注)
echo ======================================================================
echo.

"%PYTHON_EXE%" "%BUNDLE_ROOT%\\app\\scripts\\batch_preannotate.py" --dir "%TARGET_DIR%"
echo.
pause
'''
    )
    with open(os.path.join(bundle_dir, "2_一键预标注图片.bat"), "w", encoding="utf-8") as f:
        f.write(bat2.replace("\n", "\r\n"))

    bat3 = (
        env_header
        + '''
echo ======================================================================
echo       键盘标注 100%% 字典闭包校验与 PaddleOCR 训练数据集导出
echo ======================================================================
echo.

"%PYTHON_EXE%" "%BUNDLE_ROOT%\\app\\scripts\\verify_and_convert_annotations.py" %*
echo.
pause
'''
    )
    with open(os.path.join(bundle_dir, "3_校验并导出数据集.bat"), "w", encoding="utf-8") as f:
        f.write(bat3.replace("\n", "\r\n"))

    readme_txt = '''================================================================================
         垂类屏幕字符图像离线标注便携包 (免安装绿色版 + OpenVINO 智能预标注)
================================================================================

【一、 环境特点】
1. 零安装、零网络依赖：内置精简版 Python 3.10 运行时、PyQt5 图形库与 OpenVINO CPU 推理引擎。
   目标电脑无需安装 Python、无需显卡驱动、无需联网，解压到任意盘符（C:/D:/桌面/U盘）即可使用。
2. 内置专属键盘模型：已集成训练好的 PP-OCRv6 键盘检测模型与识别模型（支持 232 字键盘字典及
   ⌫、↵、⇧、␣、🎤、∨、✕ 等特殊功能图标），在界面内点击“自动标注”或“重新识别”即可毫秒级离线识别。
3. 默认自带示例数据：exampledata/ 目录下已附带 30 张标准键盘图片及 100% 校验通过的 Label.txt。

--------------------------------------------------------------------------------
【二、 三步快速操作流程】

第一步：启动图形界面查看或标注
  -> 双击运行【1_启动标注工具.bat】
  -> 程序会自动打开 exampledata/ 目录并加载 30 张键盘图片。
  -> 若要标注新图片：
     方法 A：将新图片放入 exampledata/ 目录（或新建文件夹，在软件左上角点击“文件 -> 打开目录”）；
     方法 B：把新图片文件夹直接拖拽到【2_一键预标注图片.bat】图标上，自动生成初版 Label.txt 后再打开软件微调。

第二步：PPOCRLabel 常用快捷键与自动识别
  - W               : 新建矩形检测框（紧贴文字/符号边缘保留 2~4 像素边距，切勿框选整个键帽外框）
  - Q               : 新建四点多边形框
  - Ctrl + R        : 对当前选中的框调用本地 OpenVINO 模型【重新识别】
  - Ctrl + Shift + R: 对当前图片所有检测框调用本地 OpenVINO 模型【全部重新识别】
  - Ctrl + E        : 编辑选中框的文字标签
  - Delete / 退格键 : 删除选中的框
  - Ctrl + V        : 确认当前图片标注（状态变为绿色 √）并保存
  - A / D           : 切换上一张 / 下一张图片

  * 功能键快捷录入提示：
    在编辑标签或导出校验时，支持直接粘贴符号或输入英文别名（导出脚本会自动转译为标准 Unicode）：
    - 退格键: ⌫  (或输入 <del>)
    - 回车键: ↵  (或输入 <enter>)
    - 大小写: ⇧  (或输入 <shift>)
    - 空格键: ␣  (或输入 <space>)
    - 收起键: ∨  (或输入 <down>)
    - 关闭键: ✕  (或输入 <close>)
    - 语音键: 🎤 (或输入 <mic>)
    - 装饰图标/超纲候选汉字: 统一标注为 ###（训练时自动忽略）

第三步：离线字典校验与数据集导出
  -> 标注完成后，双击运行【3_校验并导出数据集.bat】
  -> 脚本会自动检查所有标注框是否 100% 符合 keyboard_dict.txt（232 字字典），确保 0 超纲字符；
  -> 自动在 exampledata/dataset/ 下导出训练所需的：
     - train_det.txt (DB 检测训练标签)
     - train_rec.txt (PP-OCRv6 识别训练标签)
     - crop_img/     (所有按键的高清透视裁剪图)
  -> 将图片目录与导出的 dataset/ 拷回训练机即可直接启动模型微调！

--------------------------------------------------------------------------------
【三、 详细规范文档】
请查阅 docs/ 目录下的：
  1. 《键盘图像标注规范与作业指导书.md》
  2. 《键盘OCR数据标注操作规程_SOP.md》
================================================================================
'''
    with open(os.path.join(bundle_dir, "README_离线标注使用说明.txt"), "w", encoding="utf-8") as f:
        f.write(readme_txt.replace("\n", "\r\n"))


def create_zip_archive(bundle_dir, zip_path):
    print(f"[5/6] Compressing bundle into archive: {zip_path}")
    if os.path.exists(zip_path):
        os.remove(zip_path)

    parent_dir = os.path.dirname(bundle_dir)
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for root, _, files in os.walk(bundle_dir):
            for file in files:
                full_path = os.path.join(root, file)
                rel_path = os.path.relpath(full_path, parent_dir)
                zf.write(full_path, rel_path)


def dir_size_mb(path):
    total = 0
    for root, _, files in os.walk(path):
        for f in files:
            fp = os.path.join(root, f)
            if os.path.exists(fp):
                total += os.path.getsize(fp)
    return total / (1024 * 1024)


def main():
    t0 = time.time()
    print("======================================================================")
    print("  Building Offline Keyboard Annotation Bundle (Zero-Install + OpenVINO)")
    print("======================================================================")

    if os.path.exists(BUNDLE_DIR):
        print(f"Cleaning previous bundle directory: {BUNDLE_DIR}")
        shutil.rmtree(BUNDLE_DIR)

    py_env_dir = os.path.join(BUNDLE_DIR, "python_env")
    app_dir = os.path.join(BUNDLE_DIR, "app")

    build_portable_python_env(py_env_dir)
    build_app_directory(app_dir)
    copy_exampledata_and_docs(BUNDLE_DIR)
    write_root_bat_and_readme(BUNDLE_DIR)
    create_zip_archive(BUNDLE_DIR, BUNDLE_ZIP)

    uncompressed_mb = dir_size_mb(BUNDLE_DIR)
    zip_mb = os.path.getsize(BUNDLE_ZIP) / (1024 * 1024)
    elapsed = time.time() - t0

    print("\n[6/6] Build Summary:")
    print(f"  - Bundle Directory : {BUNDLE_DIR} ({uncompressed_mb:.1f} MB)")
    print(f"  - Bundle ZIP File  : {BUNDLE_ZIP} ({zip_mb:.1f} MB)")
    print(f"  - Total Build Time : {elapsed:.1f} s")
    print("======================================================================")


if __name__ == "__main__":
    main()
