"""
Launcher for PPOCRLabel tailored for keyboard character and icon annotation.
Configures default paths to exampledata and custom keyboard dictionary.
Ensures stable GUI launch without CUDA/C++ startup crashes.
"""

import os
import sys
import argparse

# Ensure UTF-8 console on Windows
if sys.platform.startswith("win"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass

def setup_settings(project_root, data_dir):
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
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(script_dir)
    data_dir = os.path.abspath(os.path.join(project_root, "exampledata"))
    dict_path = os.path.abspath(os.path.join(project_root, "configs", "rec", "keyboard_dict.txt"))
    det_xml = os.path.abspath(os.path.join(project_root, "output", "inference_v2", "det", "det_openvino.xml"))
    rec_xml = os.path.abspath(os.path.join(project_root, "output", "inference_v2", "rec", "rec_openvino.xml"))

    setup_settings(project_root, data_dir)

    # For GUI stability on Windows, default to CPU mode for the annotation tool
    # to avoid Qt GUI event loop / CUDA driver conflicts on workstation GPUs.
    user_args = sys.argv[1:]
    gpu_flag = "False"
    if "--gpu" in user_args:
        idx = user_args.index("--gpu")
        if idx + 1 < len(user_args):
            gpu_flag = user_args[idx + 1]

    args = [
        "PPOCRLabel",
        "--lang", "ch",
        "--gpu", gpu_flag,
        "--det_model_dir", det_xml,
        "--rec_model_dir", rec_xml,
        "--rec_char_dict_path", dict_path,
    ]

    # Check for emoji/symbol font for proper rendering of 🎤, ⌫, ↵
    font_candidates = [
        r"C:\Windows\Fonts\seguiemj.ttf",
        r"C:\Windows\Fonts\segoeui.ttf",
        r"C:\Windows\Fonts\msyh.ttc",
        r"C:\Windows\Fonts\simhei.ttf",
    ]
    for font_p in font_candidates:
        if os.path.exists(font_p):
            args.extend(["--label_font_path", font_p])
            break

    # Append any user passed CLI overrides (excluding any manually handled flags)
    for a in user_args:
        if a not in ["--gpu", gpu_flag]:
            args.append(a)

    print(f"Launching PPOCRLabel v3.1.6 with args: {args}")
    from PPOCRLabel.PPOCRLabel import get_main_app
    app, win = get_main_app(args)

    # Automatically load images from exampledata
    try:
        if hasattr(win, "importDirImages") and os.path.exists(data_dir):
            win.importDirImages(data_dir)
            print(f"[OK] Automatically loaded {len(win.mImgList)} images from: {data_dir}")
    except Exception as e:
        print(f"[INFO] Auto-import info: {e}")

    sys.exit(app.exec_())

if __name__ == "__main__":
    main()
