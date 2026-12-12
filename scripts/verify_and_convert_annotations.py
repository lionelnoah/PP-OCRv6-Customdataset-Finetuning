"""
Verification and Conversion Pipeline for PPOCRLabel Keyboard Annotations.
Validates 100% dictionary membership against configs/rec/keyboard_dict.txt,
detects unedited tool placeholders ('待识别' or empty labels),
normalizes fullwidth percent ('％' -> '%'),
checks bounding box geometry (Tight Text-Region Mode),
and exports standard PaddleOCR DB detection and PP-OCRv6 recognition datasets.
"""

import os
import sys
import json
import argparse
from collections import Counter
from PIL import Image

# Ensure stdout handles UTF-8 on Windows
if sys.platform.startswith("win"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass

# Common semantic icon tags mapped to standard single Unicode characters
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

IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".bmp")


def normalize_label_text(text, normalize_aliases=True):
    if text is None:
        return ""
    if normalize_aliases and text.lower() in ICON_ALIAS_MAP:
        text = ICON_ALIAS_MAP[text.lower()]
    # Unify fullwidth percent homoglyph U+FF05 -> ASCII U+0025
    text = text.replace("％", "%")
    return text


def load_dict(dict_path):
    chars = set()
    if not os.path.exists(dict_path):
        print(f"[ERROR] Dictionary file not found: {dict_path}")
        return chars
    with open(dict_path, "r", encoding="utf-8") as f:
        for line in f:
            c = line.strip("\r\n")
            if c:
                chars.add(c)
    return chars


def verify_annotations(label_file, dict_path, raw_dir, normalize_aliases=True):
    """
    Scans a single label_file and validates:
    - Image existence and completeness on disk
    - Non-degenerate bounding boxes
    - Zero empty labels or '待识别' placeholders
    - 100% character inclusion in keyboard_dict.txt (after '％' -> '%' normalization)
    Returns (is_valid, stats, normalized_records)
    """
    return verify_multi_annotations(
        dataset_pairs=[(label_file, raw_dir)],
        dict_path=dict_path,
        normalize_aliases=normalize_aliases,
    )


def verify_multi_annotations(dataset_pairs, dict_path, normalize_aliases=True):
    """
    Validates one or more (label_file, raw_dir) pairs against dict_path.
    Returns (is_valid, stats, normalized_records).
    """
    dict_chars = load_dict(dict_path)
    if not dict_chars:
        return False, {}, []

    print(f"Loaded {len(dict_chars)} characters from dictionary: {dict_path}")

    total_images = 0
    total_boxes = 0
    total_valid_boxes = 0
    total_ignored_boxes = 0
    missing_images = []
    unlabeled_images = []
    placeholder_records = []
    oov_records = []
    char_counter = Counter()
    normalized_records = []

    for label_file, raw_dir in dataset_pairs:
        if not os.path.exists(label_file):
            print(f"[ERROR] Annotation label file not found: {label_file}")
            return False, {}, []
        print(f"Validating annotations: {label_file} (raw_dir: {raw_dir})")

        disk_imgs = set()
        if os.path.isdir(raw_dir):
            for fn in os.listdir(raw_dir):
                if fn.lower().endswith(IMAGE_EXTS) and not fn.startswith("synth_"):
                    disk_imgs.add(fn)

        seen_basenames = set()

        with open(label_file, "r", encoding="utf-8") as f:
            for line_no, line in enumerate(f, 1):
                line = line.strip()
                if not line:
                    continue

                parts = line.split("\t", 1)
                if len(parts) < 2:
                    print(f"[WARN] Line {line_no} malformed in {label_file}: {line[:50]}")
                    continue

                rel_img_path, json_str = parts[0], parts[1]
                img_name = os.path.basename(rel_img_path)
                seen_basenames.add(img_name)

                full_img_path = os.path.join(raw_dir, img_name)
                if not os.path.exists(full_img_path):
                    full_img_path = os.path.join(raw_dir, rel_img_path)

                if not os.path.exists(full_img_path):
                    print(f"[ERROR] Image missing on disk: {full_img_path}")
                    missing_images.append(full_img_path)
                    continue

                try:
                    with Image.open(full_img_path) as img:
                        img_w, img_h = img.size
                except Exception as e:
                    print(f"[ERROR] Cannot open image {full_img_path}: {e}")
                    missing_images.append(full_img_path)
                    continue

                total_images += 1

                try:
                    boxes = json.loads(json_str)
                except Exception as e:
                    print(f"[ERROR] JSON parse error in {img_name} (line {line_no}): {e}")
                    return False, {}, []

                valid_boxes_for_img = []
                for b_idx, box in enumerate(boxes):
                    raw_trans = box.get("transcription", "")
                    pts = box.get("points", [])
                    trans = normalize_label_text(raw_trans, normalize_aliases=normalize_aliases)

                    # Placeholder & empty check
                    if not trans.strip() or "待识别" in trans:
                        placeholder_records.append({
                            "label_file": label_file,
                            "image": img_name,
                            "box_idx": b_idx,
                            "points": pts,
                            "full_text": raw_trans,
                        })

                    # Geometry check
                    if len(pts) != 4:
                        print(f"[WARN] Box #{b_idx} in {img_name} has {len(pts)} points (expected 4).")
                    xs = [p[0] for p in pts]
                    ys = [p[1] for p in pts]
                    min_x, max_x = min(xs), max(xs)
                    min_y, max_y = min(ys), max(ys)
                    box_w = max_x - min_x
                    box_h = max_y - min_y

                    if box_w < 2 or box_h < 2:
                        print(f"[WARN] Degenerate box #{b_idx} in {img_name} dimensions: {box_w}x{box_h}")
                        continue

                    total_boxes += 1
                    if trans == "###":
                        total_ignored_boxes += 1
                    else:
                        total_valid_boxes += 1
                        for c in trans:
                            if c not in dict_chars:
                                oov_records.append({
                                    "char": c,
                                    "codepoint": f"U+{ord(c):04X}",
                                    "image": f"{raw_dir}/{img_name}",
                                    "box_idx": b_idx,
                                    "points": pts,
                                    "full_text": trans,
                                })
                            else:
                                char_counter[c] += 1

                    valid_boxes_for_img.append({
                        "transcription": trans,
                        "points": pts,
                    })

                normalized_records.append((full_img_path, valid_boxes_for_img))

        extra_on_disk = sorted(disk_imgs - seen_basenames)
        for u_img in extra_on_disk:
            unlabeled_images.append(os.path.join(raw_dir, u_img))

    # Print summary
    print("\n=======================================================")
    print("               ANNOTATION VALIDATION REPORT            ")
    print("=======================================================")
    print(f"Total images checked:        {total_images}")
    print(f"Total bounding boxes:        {total_boxes} (valid: {total_valid_boxes}, ignored '###': {total_ignored_boxes})")
    print(f"Unique characters annotated: {len(char_counter)} / {len(dict_chars)}")
    print(f"Missing images on disk:      {len(missing_images)}")
    print(f"Unlabeled images on disk:    {len(unlabeled_images)}")
    print(f"Placeholders/Empty labels:   {len(placeholder_records)}")
    print(f"Out-of-Vocabulary (OOV):     {len(oov_records)}")

    special_icons = ["⌫", "↵", "⇧", "␣", "∨", "✕", "←", "↑", "→", "↓"]
    print("\n[Functional Icon Counts]")
    for icon in special_icons:
        print(f"  {icon} (U+{ord(icon):04X}): {char_counter.get(icon, 0)}")

    has_error = False
    if missing_images:
        print(f"\n[FAIL] Missing {len(missing_images)} images on disk: {missing_images[:10]}")
        has_error = True
    if unlabeled_images:
        print(f"\n[FAIL] Found {len(unlabeled_images)} unlabeled images on disk: {unlabeled_images[:10]}")
        has_error = True
    if placeholder_records:
        print(f"\n[FAIL] Found {len(placeholder_records)} unedited placeholders or empty labels:")
        for r in placeholder_records[:20]:
            print(f"  {r['image']} box #{r['box_idx']} -> {repr(r['full_text'])} at {r['points']}")
        has_error = True
    if oov_records:
        print(f"\n[FAIL] Found {len(oov_records)} OOV characters:")
        for r in oov_records[:20]:
            print(f"  '{r['char']}' ({r['codepoint']}) in {r['image']} box #{r['box_idx']} (text: '{r['full_text']}')")
        if len(oov_records) > 20:
            print(f"  ... and {len(oov_records) - 20} more.")
        has_error = True

    if has_error:
        return False, {}, normalized_records

    print("\n[PASS] 100% of annotated characters exist in keyboard_dict.txt with 0 missing images and 0 placeholders!")
    stats = {
        "total_images": total_images,
        "total_boxes": total_boxes,
        "valid_boxes": total_valid_boxes,
        "ignored_boxes": total_ignored_boxes,
        "unique_chars": len(char_counter),
        "missing_images": 0,
        "placeholder_count": 0,
        "oov_count": 0,
    }
    return True, stats, normalized_records


def export_datasets(normalized_records, raw_dir, output_dir):
    """
    Exports:
    1. output_dir/train_det.txt
    2. output_dir/crop_img/
    3. output_dir/train_rec.txt
    """
    print(f"\n[Export] Generating PaddleOCR datasets in: {output_dir}")
    os.makedirs(output_dir, exist_ok=True)
    crop_dir = os.path.join(output_dir, "crop_img")
    os.makedirs(crop_dir, exist_ok=True)

    det_lines = []
    rec_lines = []
    crop_idx = 0

    for full_or_rel_path, boxes in normalized_records:
        img_name = os.path.basename(full_or_rel_path)
        full_img_path = full_or_rel_path
        if not os.path.exists(full_img_path) and raw_dir:
            cand = os.path.join(raw_dir, img_name)
            full_img_path = cand if os.path.exists(cand) else os.path.join(raw_dir, full_or_rel_path)

        with Image.open(full_img_path) as raw_im:
            img = raw_im.convert("RGB")
            img_w, img_h = img.size

            det_lines.append(f"{img_name}\t{json.dumps(boxes, ensure_ascii=False)}")

            for b_idx, box in enumerate(boxes):
                trans = box["transcription"]
                pts = box["points"]
                if not trans or trans == "###":
                    continue

                xs = [p[0] for p in pts]
                ys = [p[1] for p in pts]
                x0 = max(0, min(xs))
                y0 = max(0, min(ys))
                x1 = min(img_w, max(xs))
                y1 = min(img_h, max(ys))

                if x1 - x0 < 2 or y1 - y0 < 2:
                    continue

                crop = img.crop((x0, y0, x1, y1))
                crop_idx += 1
                crop_filename = f"crop_{crop_idx:05d}_{os.path.splitext(img_name)[0]}_{b_idx}.png"
                crop_save_path = os.path.join(crop_dir, crop_filename)
                crop.save(crop_save_path)

                rel_crop_path = f"crop_img/{crop_filename}"
                rec_lines.append(f"{rel_crop_path}\t{trans}")

    det_txt_path = os.path.join(output_dir, "train_det.txt")
    rec_txt_path = os.path.join(output_dir, "train_rec.txt")

    with open(det_txt_path, "w", encoding="utf-8", newline="\n") as f:
        for l in det_lines:
            f.write(l + "\n")

    with open(rec_txt_path, "w", encoding="utf-8", newline="\n") as f:
        for l in rec_lines:
            f.write(l + "\n")

    print(f"[OK] Exported {len(det_lines)} detection samples -> {det_txt_path}")
    print(f"[OK] Exported {crop_idx} cropped recognition samples -> {rec_txt_path}")
    print(f"[OK] Crops saved in -> {crop_dir}")


def main():
    parser = argparse.ArgumentParser(description="Verify and Convert PPOCRLabel Annotations")
    parser.add_argument("--label_file", type=str, default="exampledata/Label.txt", help="Path to Label.txt")
    parser.add_argument("--dict_file", type=str, default="configs/rec/keyboard_dict.txt", help="Path to dictionary")
    parser.add_argument("--raw_dir", type=str, default="exampledata", help="Directory of raw images")
    parser.add_argument(
        "--dataset_dirs",
        nargs="*",
        default=None,
        help="Multiple dataset directories containing Label.txt and images (e.g. exampledata data/OCR1 data/OCR2)",
    )
    parser.add_argument("--export_dir", type=str, default=None, help="Directory to export datasets")
    args = parser.parse_args()

    if args.dataset_dirs:
        pairs = [(os.path.join(d, "Label.txt"), d) for d in args.dataset_dirs]
        is_valid, stats, records = verify_multi_annotations(pairs, args.dict_file)
    else:
        is_valid, stats, records = verify_annotations(args.label_file, args.dict_file, args.raw_dir)

    if is_valid and args.export_dir:
        export_datasets(records, args.raw_dir, args.export_dir)

    sys.exit(0 if is_valid else 1)


if __name__ == "__main__":
    main()
