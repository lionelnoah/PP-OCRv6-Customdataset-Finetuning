"""
Build dedicated keyboard character dictionary for PaddleOCR recognition fine-tuning.
Outputs: configs/rec/keyboard_dict.txt
Each line is a single unique character sorted deterministically by Unicode code point.
Note: Fullwidth percent '％' (U+FF05) is intentionally excluded in favor of ASCII '%' (U+0025)
to prevent visual homoglyph CTC probability splitting.
"""

import os
import sys
import json


def get_keyboard_characters():
    chars = set()

    # 1. Digits
    digits = "0123456789"
    for c in digits:
        chars.add(c)

    # 2. English Uppercase & Lowercase
    ascii_letters = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ"
    for c in ascii_letters:
        chars.add(c)

    # 3. Standard ASCII Punctuation and Keyboard Symbols (excluding space; space handled by use_space_char: true)
    ascii_punctuation = r"""`~!@#$%^&*()-_=+[{]}\|;:'",<.>/?"""
    for c in ascii_punctuation:
        chars.add(c)

    # 4. Chinese & Full-width Keyboard Symbols (excluding fullwidth '％' U+FF05; '%' U+0025 is unified)
    cjk_punctuation = (
        "·~！@#￥%……&*（）——-+={【}】：；“”‘’《》，。？/、"
        "§△→←↑↓"
        "＠／＋＃＊［］＆〈〉〔〕"
    )
    for c in cjk_punctuation:
        chars.add(c)

    # 5. Overseas & TMO Symbols (Currency, Math, Legal, Accents)
    overseas_symbols = (
        "÷×£€°©®™¢•√πΔ∆"
        "§¥$"
    )
    for c in overseas_symbols:
        chars.add(c)

    # 6. Functional Icon Unicode Glyphs (Single Character Tokens)
    icon_symbols = (
        "⌫"   # U+232B Backspace/Delete key
        "⇧"   # U+21E7 Shift/Caps key
        "↵"   # U+21B5 Enter/Return key
        "␣"   # U+2423 Space key tray
        "∨"   # U+2228 Hide/Dropdown key
        "✕"   # U+2715 Close/Clear key
    )
    for c in icon_symbols:
        chars.add(c)

    # 7. Characters from Functional Keyboard Key Strings & Category Tabs (Chinese & English)
    functional_strings = [
        # Baseline curated Chinese soft keyboard keys & panel tabs (56 chars)
        "中", "英", "中/英", "确定", "换行", "返回", "删除", "清空",
        "搜索", "完成", "符号", "数字", "拼音", "英文", "笔画",
        "重试", "撤销", "全选", "复制", "粘贴", "剪切",
        "安全键盘", "登录", "最近", "表情", "重输", "分词", "更多",
        "写", "发", "消", "隐", "上",
        # Newly annotated real keyboard keys & tabs across OCR1 & OCR2 (+16 chars)
        "网络", "网址", "常用", "半", "半角", "角标", "数学",
        "下一项", "确认", "继续", "空格",
        # English soft keyboard keys
        "Caps", "Shift", "Enter", "Delete", "Del", "Backspace", "Space",
        "Esc", "Tab", "Done", "Go", "Search", "Send", "Next", "Clear", "Hide",
    ]
    for s in functional_strings:
        for c in s:
            chars.add(c)

    # Ensure fullwidth percent homoglyph is never included
    chars.discard("％")
    sorted_chars = sorted(list(chars))
    return sorted_chars


def build_dict(output_path, additional_label_files=None):
    chars = set(get_keyboard_characters())

    # If additional label files provided, extract any unseen valid characters
    if additional_label_files:
        for fpath in additional_label_files:
            if os.path.exists(fpath):
                print(f"Extracting characters from label file: {fpath}")
                with open(fpath, "r", encoding="utf-8") as f:
                    for line in f:
                        line = line.strip()
                        if not line:
                            continue
                        parts = line.split("\t", 1)
                        if len(parts) >= 2:
                            rhs = parts[1].strip()
                            if rhs.startswith("[") and rhs.endswith("]"):
                                try:
                                    items = json.loads(rhs)
                                    for it in items:
                                        t = it.get("transcription", "").replace("％", "%")
                                        if t and t != "###" and "待识别" not in t:
                                            for c in t:
                                                chars.add(c)
                                    continue
                                except Exception:
                                    pass
                            text = rhs.replace("％", "%")
                            if text and text != "###" and "待识别" not in text:
                                for c in text:
                                    chars.add(c)

    # Discard line break characters, tabs, space, and fullwidth percent
    chars.discard("\n")
    chars.discard("\r")
    chars.discard("\t")
    chars.discard(" ")
    chars.discard("％")

    sorted_chars = sorted(list(chars))
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w", encoding="utf-8", newline="\n") as f:
        for c in sorted_chars:
            f.write(c + "\n")

    print(f"[OK] Generated {len(sorted_chars)} unique characters in {output_path}")
    print("Character sample preview (first 50):")
    print("".join(sorted_chars[:50]))
    return output_path


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Build Keyboard Dictionary")
    parser.add_argument("--output", type=str, default=None, help="Output dictionary file path")
    parser.add_argument("--additional_label_files", nargs="*", default=None, help="Additional label files to parse")
    args = parser.parse_args()

    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(script_dir)
    default_out = args.output or os.path.join(project_root, "configs", "rec", "keyboard_dict.txt")
    build_dict(default_out, additional_label_files=args.additional_label_files)
