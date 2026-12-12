"""
Dataset Preparation, PPOCRLabel Annotation Converter, and Character Dictionary Validator.
"""

import os
import sys
import json
import argparse
from PIL import Image

# Common semantic tags mapped to single Unicode characters
ICON_ALIAS_MAP = {
    "<del>": "⌫",        # U+232B Backspace/Delete key
    "<backspace>": "⌫",
    "<shift>": "⇧",      # U+21E7 Shift/Caps key
    "<caps>": "⇧",
    "<enter>": "↵",      # U+21B5 Enter/Return key
    "<return>": "↵",
    "<space>": "␣",      # U+2423 Space key tray
    "<down>": "∨",       # U+2228 Hide/Dropdown key
    "<hide>": "∨",
    "<close>": "✕",      # U+2715 Close/Clear key
    "<clear>": "✕",
    "<mic>": "🎤",       # U+1F3A4 Microphone key
}

def load_dict(dict_path, use_space_char=True):
    chars = set()
    if not os.path.exists(dict_path):
        print(f"[ERROR] Dictionary file not found: {dict_path}")
        return chars
    with open(dict_path, "r", encoding="utf-8") as f:
        for line in f:
            c = line.strip("\r\n")
            if c:
                chars.add(c)
    if use_space_char:
        chars.add(" ")
    return chars

def validate_labels(label_file, dict_path, data_root="data", use_space_char=True):
    """Validates that all characters in label_file exist in keyboard_dict.txt"""
    print(f"\n[Validation] Checking label file: {label_file}")
    chars = load_dict(dict_path, use_space_char=use_space_char)
    print(f"Loaded {len(chars)} valid characters (including space) for dictionary: {dict_path}")

    if not os.path.exists(label_file):
        print(f"[ERROR] Label file does not exist: {label_file}")
        return False

    oov_chars = set()
    total_samples = 0
    missing_images = 0
    total_boxes = 0
    small_tight_boxes = 0
    degenerate_boxes = 0

    with open(label_file, "r", encoding="utf-8") as f:
        for idx, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            total_samples += 1
            parts = line.split("\t")
            if len(parts) < 2:
                print(f"  [WARN] Line {idx} is malformed: {line[:50]}")
                continue

            rel_img_path, label = parts[0], parts[1]
            full_img_path = os.path.join(data_root, rel_img_path)
            if not os.path.exists(full_img_path):
                missing_images += 1
                if missing_images <= 3:
                    print(f"  [WARN] Image file missing: {full_img_path}")

            # Check if this is a detection JSON or recognition text
            if label.startswith("[") and label.endswith("]"):
                try:
                    boxes = json.loads(label)
                    for b in boxes:
                        total_boxes += 1
                        txt = b.get("transcription", "")
                        pts = b.get("points", [])
                        if pts:
                            xs = [p[0] for p in pts]
                            ys = [p[1] for p in pts]
                            bw = max(xs) - min(xs)
                            bh = max(ys) - min(ys)
                            if bw < 3 or bh < 3:
                                degenerate_boxes += 1
                            elif bw < 15 or bh < 15:
                                small_tight_boxes += 1
                        for c in txt:
                            if c not in chars:
                                oov_chars.add(c)
                except Exception:
                    pass
            else:
                for c in label:
                    if c not in chars:
                        oov_chars.add(c)

    print(f"Total checked samples: {total_samples}")
    if total_boxes > 0:
        print(f"Total checked detection boxes: {total_boxes} (tight small punctuation/symbol boxes [>=3px]: {small_tight_boxes})")
        if degenerate_boxes > 0:
            print(f"[WARN] Found {degenerate_boxes} degenerate boxes with width or height < 3px.")
    if missing_images > 0:
        print(f"[WARN] {missing_images} image files were missing from disk.")

    if oov_chars:
        print(f"[FAIL] Found {len(oov_chars)} Out-of-Vocabulary (OOV) characters not in dictionary:")
        for c in sorted(list(oov_chars)):
            print(f"  '{c}' (U+{ord(c):04X})")
        print("Please run `python scripts/build_dict.py` to re-synchronize the dictionary.")
        return False
    else:
        print("[PASS] All characters in the dataset are covered by the dictionary!")
        return True

def convert_ppocrlabel_to_crops(ppocrlabel_file, raw_img_dir, output_dir="data"):
    """
    Converts real camera annotations from PPOCRLabel Label.txt:
    1. Crops each keycap polygon/box and saves to data/images/real_rec/
    2. Translates icon tags (<del>, <shift>, etc.) to single Unicode characters
    3. Formats lines for data/processed/real_rec.txt
    4. Formats lines for data/processed/real_det.txt
    """
    print(f"\n[Convert] Processing PPOCRLabel file: {ppocrlabel_file}")
    if not os.path.exists(ppocrlabel_file):
        print(f"[ERROR] Annotation file not found: {ppocrlabel_file}")
        return

    rec_img_dir = os.path.join(output_dir, "images", "real_rec")
    det_img_dir = os.path.join(output_dir, "images", "real_det")
    os.makedirs(rec_img_dir, exist_ok=True)
    os.makedirs(det_img_dir, exist_ok=True)

    real_rec_lines = []
    real_det_lines = []
    crop_count = 0

    with open(ppocrlabel_file, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split("\t")
            if len(parts) < 2:
                continue

            rel_path, json_str = parts[0], parts[1]
            # locate image
            img_basename = os.path.basename(rel_path)
            src_img_path = os.path.join(raw_img_dir, img_basename)
            if not os.path.exists(src_img_path):
                src_img_path = os.path.join(raw_img_dir, rel_path)
            if not os.path.exists(src_img_path):
                print(f"  [WARN] Source image not found: {src_img_path}")
                continue

            try:
                boxes = json.loads(json_str)
                img = Image.open(src_img_path)
                w, h = img.size

                # Normalize tags inside detection json as well
                normalized_boxes = []
                for b in boxes:
                    trans = b.get("transcription", "").strip()
                    norm_trans = ICON_ALIAS_MAP.get(trans.lower(), trans)
                    b_copy = dict(b)
                    b_copy["transcription"] = norm_trans
                    normalized_boxes.append(b_copy)

                # Save detection image and annotation
                dst_det_path = os.path.join(det_img_dir, img_basename)
                if not os.path.exists(dst_det_path):
                    img.save(dst_det_path)
                rel_det_path = os.path.relpath(dst_det_path, output_dir).replace("\\", "/")
                real_det_lines.append(f"{rel_det_path}\t{json.dumps(normalized_boxes, ensure_ascii=False)}")

                # Crop keys for recognition
                for idx, b in enumerate(normalized_boxes):
                    trans = b.get("transcription", "")
                    pts = b.get("points", [])
                    if not pts or not trans or trans == "###":
                        continue

                    xs = [p[0] for p in pts]
                    ys = [p[1] for p in pts]
                    x0, y0 = max(0, min(xs)), max(0, min(ys))
                    x1, y1 = min(w, max(xs)), min(h, max(ys))

                    if x1 - x0 < 3 or y1 - y0 < 3:
                        continue

                    crop_img = img.crop((x0, y0, x1, y1))
                    crop_count += 1
                    crop_name = f"crop_{crop_count:05d}_{img_basename}"
                    dst_crop_path = os.path.join(rec_img_dir, crop_name)
                    crop_img.save(dst_crop_path)

                    rel_rec_path = os.path.relpath(dst_crop_path, output_dir).replace("\\", "/")
                    real_rec_lines.append(f"{rel_rec_path}\t{trans}")

            except Exception as e:
                print(f"  [ERROR] Error processing {src_img_path}: {e}")

    proc_dir = os.path.join(output_dir, "processed")
    os.makedirs(proc_dir, exist_ok=True)
    out_rec = os.path.join(proc_dir, "real_rec.txt")
    out_det = os.path.join(proc_dir, "real_det.txt")

    with open(out_rec, "w", encoding="utf-8") as f:
        for l in real_rec_lines:
            f.write(l + "\n")
    with open(out_det, "w", encoding="utf-8") as f:
        for l in real_det_lines:
            f.write(l + "\n")

    print(f"[OK] Converted {len(real_det_lines)} full keyboard images and {crop_count} keycap crops.")
    print(f"Saved to {out_rec} and {out_det}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Dataset Preparation & Validation Tool")
    parser.add_argument("--validate", action="store_true", help="Validate dataset characters against dictionary")
    parser.add_argument("--label_file", type=str, default="data/processed/train_rec.txt")
    parser.add_argument("--dict_file", type=str, default="configs/rec/keyboard_dict.txt")
    parser.add_argument("--convert_ppocr", action="store_true", help="Convert PPOCRLabel annotations")
    parser.add_argument("--ppocr_file", type=str, default="data/raw/Label.txt")
    parser.add_argument("--raw_dir", type=str, default="data/raw")
    parser.add_argument("--data_root", type=str, default="data", help="Root directory containing images")
    args = parser.parse_args()

    if args.convert_ppocr:
        convert_ppocrlabel_to_crops(args.ppocr_file, args.raw_dir)
    else:
        validate_labels(args.label_file, args.dict_file, data_root=args.data_root)
