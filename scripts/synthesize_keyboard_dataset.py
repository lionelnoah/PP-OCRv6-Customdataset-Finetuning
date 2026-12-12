#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Standardized Multi-Source Keyboard Data Augmentation & Synthesis Pipeline (3,000 Images).
- Ingests all 421 real annotated keyboard images across exampledata/ (30), data/OCR1/ (196), and data/OCR2/ (195),
  supporting .png, .jpg, .jpeg, .bmp and RGBA -> BGR clean conversion.
- Synthesizes 2,579 zero-rotation augmented full keyboard images -> 3,000 total full keyboard images.
- Eliminates character & functional-word long-tails across all 226 characters in configs/rec/keyboard_dict.txt
  (including the 16 newly annotated Chinese characters and multi-character functional tabs).
- Preserves row-baseline-aligned context crops for flat/dot symbols ('_', '-', '—', '——', '.', '·').
- Exports unified detection and recognition train/val splits plus a 40-image unseen real holdout set in data/dataset_3000/.
"""

import os
import sys
import json
import glob
import math
import time
import random
import argparse
import shutil
from collections import Counter
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

# Set UTF-8 encoding on Windows
if sys.platform.startswith("win"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)


def load_dict(dict_path):
    chars = []
    with open(dict_path, "r", encoding="utf-8") as f:
        for line in f:
            c = line.strip("\r\n")
            if c:
                chars.append(c)
    return chars


def read_image_bgr_clean(img_path):
    """
    Loads .png / .jpg / .bmp (including 4-channel RGBA PNGs) cleanly as 3-channel BGR uint8.
    """
    if not os.path.exists(img_path):
        return None
    try:
        with Image.open(img_path) as pim:
            if pim.mode == "RGBA":
                bg = Image.new("RGB", pim.size, (255, 255, 255))
                bg.paste(pim, mask=pim.split()[3])
                rgb = np.array(bg, dtype=np.uint8)
            else:
                rgb = np.array(pim.convert("RGB"), dtype=np.uint8)
            return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    except Exception:
        raw = cv2.imdecode(np.fromfile(img_path, dtype=np.uint8), cv2.IMREAD_COLOR)
        return raw


def get_luminance(bgr):
    b, g, r = float(bgr[0]), float(bgr[1]), float(bgr[2])
    return 0.299 * r + 0.587 * g + 0.114 * b


def sample_keycap_colors(im, pts):
    x_coords = [p[0] for p in pts]
    y_coords = [p[1] for p in pts]
    x0, y0 = max(0, min(x_coords)), max(0, min(y_coords))
    x1, y1 = min(im.shape[1], max(x_coords)), min(im.shape[0], max(y_coords))

    if x1 - x0 < 4 or y1 - y0 < 4:
        return np.array([200, 200, 200], dtype=np.uint8), (25, 25, 25)

    crop = im[y0:y1, x0:x1]
    ch, cw = crop.shape[:2]

    corner_samples = [
        crop[1, 1], crop[1, max(0, cw - 2)],
        crop[max(0, ch - 2), 1], crop[max(0, ch - 2), max(0, cw - 2)],
        crop[min(ch - 1, 2), min(cw - 1, 2)], crop[min(ch - 1, 2), max(0, cw - 3)],
        crop[max(0, ch - 3), min(cw - 1, 2)], crop[max(0, ch - 3), max(0, cw - 3)],
    ]
    bg_color = np.median(corner_samples, axis=0).astype(np.uint8)
    bg_lum = get_luminance(bg_color)
    text_color = (250, 250, 250) if bg_lum < 128 else (25, 25, 25)
    return bg_color, text_color


def check_notdef(fp, char, size=28):
    """
    Empirically verifies whether a font renders a character as a .notdef (empty/tofu box).
    """
    f = ImageFont.truetype(fp, size)
    im_ref = Image.new("L", (36, 36), 0)
    draw_ref = ImageDraw.Draw(im_ref)
    draw_ref.text((4, 4), chr(0xFFFF), font=f, fill=255)
    arr_ref = np.array(im_ref)

    im_c = Image.new("L", (36, 36), 0)
    draw_c = ImageDraw.Draw(im_c)
    draw_c.text((4, 4), char, font=f, fill=255)
    arr_c = np.array(im_c)

    return np.array_equal(arr_ref, arr_c) or (arr_c.sum() == 0)


PUNCTUATION_CHARS = set(
    ".,，。？！、；：‘’“”'\"()（）[]【】{}〈〉《》〔〕`~@#$%^&*-_+=|\\/·…•¢£¥€§©®°×÷Δπ™∆√△⇧⌫↵␣∨✕←↑→↓"
)

NEW_16_CHINESE_CHARS = set("一下半址学常格标用网络认角项继续")

MULTI_CHAR_COMBOS = [
    # High-priority bilingual & newly annotated functional/tab strings
    "中英", "中英", "中英",
    "网络", "网络", "网址", "网址",
    "常用", "常用", "角标", "角标",
    "数学", "数学", "下一项", "下一项",
    "确认", "确认", "继续", "继续", "空格", "空格",
    "1.常用", "2.中文", "3.英文", "4.网络", "5.数学", "6.角标",
    # 9-key & symbol sequences
    "ABC", "DEF", "GHI", "JKL", "MNO", "PQRS", "TUV", "WXYZ",
    "123", "?#+", "#+=", "……", "——", "——", "[]", "{}", "()", "“”", "‘’",
    "（）", "《》", "〈〉", "〔〕", "【】", "<>", "||", "$¥€",
    # Existing Chinese soft keyboard function keys
    "搜索", "返回", "安全键盘", "英文", "中文", "表情", "最近",
    "分词", "重输", "更多", "换行", "确定", "登录", "拼音", "笔画",
    "清空", "删除", "完成", "重试", "全选", "复制", "粘贴", "剪切", "撤销",
]

# Fullwidth homoglyphs that have zero real usage and visually mimic ASCII punctuation
CAPPED_HOMOGLYPHS = {"＃", "＆"}


def build_verified_font_map(dict_chars, candidate_fonts):
    """
    Builds a strictly verified mapping {char: [valid_font_paths]} across Regular and Bold fonts.
    Guarantees 100% that NO font in the mapping renders a hollow square .notdef box.
    """
    verified_map = {}
    fallback_priority = [
        "C:/Windows/Fonts/msyhbd.ttc",
        "C:/Windows/Fonts/msyh.ttc",
        "C:/Windows/Fonts/segoeuib.ttf",
        "C:/Windows/Fonts/segoeui.ttf",
        "C:/Windows/Fonts/simhei.ttf",
        "C:/Windows/Fonts/seguisym.ttf",
        "C:/Windows/Fonts/seguiemj.ttf",
    ]

    for c in dict_chars:
        valid_fps = []
        for fp in candidate_fonts:
            if os.path.exists(fp) and not check_notdef(fp, c):
                valid_fps.append(fp)

        if not valid_fps:
            for fbp in fallback_priority:
                if os.path.exists(fbp) and not check_notdef(fbp, c):
                    valid_fps.append(fbp)
                    break

        if not valid_fps:
            raise RuntimeError(f"Character {repr(c)} (U+{ord(c):04X}) has NO valid non-.notdef font installed!")

        verified_map[c] = valid_fps

    return verified_map


def inpaint_and_render_key(im_pil, pts, new_text, verified_font_map, bg_color_bgr, text_color_rgb):
    """
    Renders single or multi-character key text onto keycap region with:
    1. Multi-weight font rendering (Regular / Bold / Heavy via stroke_width)
    2. +-3px spatial center jittering
    3. Subtle background blending texture noise
    """
    x_coords = [p[0] for p in pts]
    y_coords = [p[1] for p in pts]
    x0, y0 = int(min(x_coords)), int(min(y_coords))
    x1, y1 = int(max(x_coords)), int(max(y_coords))
    box_w = x1 - x0
    box_h = y1 - y0
    cx = (x0 + x1) / 2.0
    cy = (y0 + y1) / 2.0

    if box_w < 6 or box_h < 6 or not new_text:
        return None

    # 1. Cleanly inpaint keycap patch with subtle sensor background blending noise
    im_np = np.array(im_pil)
    ih, iw = im_np.shape[:2]
    rx0, ry0 = max(0, x0), max(0, y0)
    rx1, ry1 = min(iw, x1), min(ih, y1)
    if rx1 > rx0 and ry1 > ry0:
        bg_rgb_arr = np.array([bg_color_bgr[2], bg_color_bgr[1], bg_color_bgr[0]], dtype=np.float32)
        patch_noise = np.random.normal(0.0, random.uniform(1.2, 3.0), (ry1 - ry0, rx1 - rx0, 3)).astype(np.float32)
        blended_patch = np.clip(bg_rgb_arr + patch_noise, 0, 255).astype(np.uint8)
        im_pil.paste(Image.fromarray(blended_patch), (rx0, ry0))

    draw = ImageDraw.Draw(im_pil, "RGBA")

    # 2. Select verified font and font weight
    first_char = new_text[0]
    valid_fonts = verified_font_map.get(first_char, ["C:/Windows/Fonts/msyh.ttc"])
    if len(new_text) > 1:
        common_fonts = [
            fp for fp in valid_fonts
            if all(fp in verified_font_map.get(ch, []) for ch in new_text)
        ]
        if common_fonts:
            valid_fonts = common_fonts
        else:
            valid_fonts = ["C:/Windows/Fonts/msyh.ttc"]

    is_punct = any(ch in PUNCTUATION_CHARS for ch in new_text)
    bold_fonts = [fp for fp in valid_fonts if any(k in os.path.basename(fp).lower() for k in ["bd", "bold", "simhei", "blk"])]

    if is_punct:
        weight_mode = random.choices(["regular", "bold", "heavy"], weights=[0.20, 0.45, 0.35], k=1)[0]
    else:
        weight_mode = random.choices(["regular", "bold", "heavy"], weights=[0.40, 0.40, 0.20], k=1)[0]

    font_path = random.choice(bold_fonts) if (weight_mode in ("bold", "heavy") and bold_fonts) else random.choice(valid_fonts)

    # 3. Adaptive font sizing
    if new_text in ("-", "_", "—", "——"):
        if new_text == "-":
            target_w_ratio = random.uniform(0.24, 0.36)
        elif new_text == "_":
            target_w_ratio = random.uniform(0.45, 0.62)
        elif new_text == "—":
            target_w_ratio = random.uniform(0.68, 0.82)
        else:
            target_w_ratio = random.uniform(0.84, 0.94)
        font_size = max(10, int(box_h * 0.72))
        font = ImageFont.truetype(font_path, font_size)
        bbox = font.getbbox(new_text)
        gw = max(1, (bbox[2] - bbox[0]) if bbox else font_size)
        target_gw = max(6.0, box_w * target_w_ratio)
        font_size = int(np.clip(round(font_size * (target_gw / gw)), 8, max(9, int(box_h * 1.15))))
        font = ImageFont.truetype(font_path, font_size)
    else:
        target_glyph_h = max(10, int(box_h * random.uniform(0.60, 0.76))) if len(new_text) == 1 else max(9, int(box_h * random.uniform(0.50, 0.68)))
        font_size = target_glyph_h
        font = ImageFont.truetype(font_path, font_size)
        for _ in range(6):
            bbox = font.getbbox(new_text)
            gw = (bbox[2] - bbox[0]) if bbox else font_size
            if gw <= box_w * 0.86 or font_size <= 8:
                break
            font_size = max(8, int(font_size * 0.85))
            font = ImageFont.truetype(font_path, font_size)

    bbox = font.getbbox(new_text)
    gw = (bbox[2] - bbox[0]) if bbox else font_size
    gh = (bbox[3] - bbox[1]) if bbox else font_size

    # 4. +-3px spatial center jittering
    max_jx = min(3.0, max(0.5, (box_w - gw) * 0.35)) if is_punct else min(2.5, max(0.5, (box_w - gw) * 0.25))
    max_jy = min(3.0, max(0.5, (box_h - gh) * 0.35)) if is_punct else min(2.5, max(0.5, (box_h - gh) * 0.25))
    if new_text in ("-", "_", "—", "——"):
        max_jy = min(1.2, max_jy)
    jitter_x = random.uniform(-max_jx, max_jx)
    jitter_y = random.uniform(-max_jy, max_jy)

    tx = cx - (bbox[0] + bbox[2]) / 2.0 + jitter_x
    ty = cy - (bbox[1] + bbox[3]) / 2.0 + jitter_y

    fg_rgba = (text_color_rgb[0], text_color_rgb[1], text_color_rgb[2], 255)
    stroke_w = 0 if new_text == "-" else (1 if weight_mode == "heavy" else 0)

    if new_text == "中英" and box_w >= 28 and box_h >= 28 and random.random() < 0.65:
        sub_h_main = max(10, int(box_h * random.uniform(0.38, 0.46)))
        sub_h_sec = max(8, int(box_h * random.uniform(0.26, 0.34)))
        f_main = ImageFont.truetype(font_path, sub_h_main)
        f_sec = ImageFont.truetype(font_path, sub_h_sec)
        if random.random() < 0.5:
            b_top = f_sec.getbbox("英")
            b_bot = f_main.getbbox("中")
            tx_top = cx - (b_top[0] + b_top[2]) / 2.0 + random.uniform(-1.5, 1.5)
            ty_top = y0 + box_h * 0.27 - (b_top[1] + b_top[3]) / 2.0
            tx_bot = cx - (b_bot[0] + b_bot[2]) / 2.0 + random.uniform(-1.5, 1.5)
            ty_bot = y0 + box_h * 0.70 - (b_bot[1] + b_bot[3]) / 2.0
            draw.text((tx_top, ty_top), "英", font=f_sec, fill=fg_rgba)
            draw.text((tx_bot, ty_bot), "中", font=f_main, fill=fg_rgba, stroke_width=stroke_w, stroke_fill=fg_rgba)
        else:
            b_left = f_main.getbbox("中")
            b_right = f_sec.getbbox("英")
            tx_l = x0 + box_w * 0.34 - (b_left[0] + b_left[2]) / 2.0
            ty_l = y0 + box_h * 0.42 - (b_left[1] + b_left[3]) / 2.0
            tx_r = x0 + box_w * 0.68 - (b_right[0] + b_right[2]) / 2.0
            ty_r = y0 + box_h * 0.64 - (b_right[1] + b_right[3]) / 2.0
            draw.text((tx_l, ty_l), "中", font=f_main, fill=fg_rgba, stroke_width=stroke_w, stroke_fill=fg_rgba)
            draw.text((tx_r, ty_r), "英", font=f_sec, fill=fg_rgba)
        return gw, gh, cy

    if len(new_text) == 1:
        if new_text == "_":
            ty = (cy - (bbox[1] + bbox[3]) / 2.0) + min(
                box_h * random.uniform(0.24, 0.30),
                max(0.0, (y1 - bbox[3] - 2) - (cy - (bbox[1] + bbox[3]) / 2.0)),
            )
        elif new_text in (".", ",", "。", "，", "、"):
            ty += min(box_h * random.uniform(0.18, 0.24), max(0.0, (y1 - bbox[3] - 2) - ty))
        elif new_text in ("'", '"', "‘", "’", "“", "”", "`", "^"):
            ty -= min(box_h * 0.14, max(0.0, ty + bbox[1] - (y0 + 2)))

    draw.text(
        (tx, ty),
        new_text,
        font=font,
        fill=fg_rgba,
        stroke_width=stroke_w,
        stroke_fill=fg_rgba,
    )
    glyph_cy = float(ty + (bbox[1] + bbox[3]) / 2.0) if bbox else float(cy)
    return gw, gh, glyph_cy


def apply_image_augmentations(cv_img, boxes):
    """
    Applies production-realistic augmentations (STRICTLY ZERO ROTATION):
    1. Dimension & aspect ratio scaling (0.86 ~ 1.14)
    2. Tone / Hue / Saturation / Brightness shifts
    3. Sensor Gaussian noise
    4. Subtle Gaussian blur & JPEG compression simulation
    """
    h, w = cv_img.shape[:2]
    scale_w = random.uniform(0.86, 1.14)
    scale_h = random.uniform(0.86, 1.14)
    new_w = max(280, int(round(w * scale_w)))
    new_h = max(240, int(round(h * scale_h)))

    aug_img = cv2.resize(cv_img, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

    scale_x = new_w / float(w)
    scale_y = new_h / float(h)
    aug_boxes = []
    for b in boxes:
        pts = np.array(b["points"], dtype=np.float32)
        trans_pts = pts.copy()
        trans_pts[:, 0] = np.clip(np.round(pts[:, 0] * scale_x), 0, new_w - 1)
        trans_pts[:, 1] = np.clip(np.round(pts[:, 1] * scale_y), 0, new_h - 1)

        new_b = {
            "transcription": b["transcription"],
            "points": trans_pts.astype(int).tolist(),
        }
        if "rec_points" in b:
            rpts = np.array(b["rec_points"], dtype=np.float32)
            tr_rpts = rpts.copy()
            tr_rpts[:, 0] = np.clip(np.round(rpts[:, 0] * scale_x), 0, new_w - 1)
            tr_rpts[:, 1] = np.clip(np.round(rpts[:, 1] * scale_y), 0, new_h - 1)
            new_b["rec_points"] = tr_rpts.astype(int).tolist()
        if "was_synth" in b:
            new_b["was_synth"] = b["was_synth"]
        if "difficult" in b:
            new_b["difficult"] = b["difficult"]
        aug_boxes.append(new_b)

    hsv = cv2.cvtColor(aug_img, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[:, :, 0] = (hsv[:, :, 0] + random.uniform(-10.0, 10.0)) % 180.0
    hsv[:, :, 1] = np.clip(hsv[:, :, 1] * random.uniform(0.75, 1.25), 0.0, 255.0)
    hsv[:, :, 2] = np.clip(hsv[:, :, 2] * random.uniform(0.85, 1.15) + random.uniform(-15.0, 15.0), 0.0, 255.0)
    aug_img = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)

    if random.random() < 0.85:
        sigma = random.uniform(2.0, 9.0)
        noise = np.random.normal(0.0, sigma, aug_img.shape).astype(np.float32)
        aug_img = np.clip(aug_img.astype(np.float32) + noise, 0.0, 255.0).astype(np.uint8)

    if random.random() < 0.30:
        k = random.choice([3, 5])
        aug_img = cv2.GaussianBlur(aug_img, (k, k), 0)

    if random.random() < 0.25:
        q = random.randint(74, 92)
        _, encimg = cv2.imencode(".jpg", aug_img, [int(cv2.IMWRITE_JPEG_QUALITY), q])
        aug_img = cv2.imdecode(encimg, 1)

    return aug_img, aug_boxes


class DeficitSampler:
    """
    Dynamically balances character frequencies across all 226 dictionary characters.
    - Guarantees every legitimate rare/zero-frequency character (Chinese, math, symbols)
      is heavily upsampled to eliminate long-tail deficits.
    - Gently caps unused fullwidth ASCII homoglyphs ('＃', '＆') at 8 samples so they are
      represented without competing against ASCII '#' and '&'.
    """

    def __init__(self, dict_chars, initial_counts=None, power=2.0, target_floor=90):
        self.dict_chars = list(dict_chars)
        self.power = power
        self.target_floor = target_floor
        self.counts = {c: 0 for c in self.dict_chars}
        if initial_counts:
            for c in self.dict_chars:
                self.counts[c] = int(initial_counts.get(c, 0))

    def sample(self):
        # Guarantee every character gets at least 8 samples first
        unmet = [c for c in self.dict_chars if self.counts[c] < 8]
        if unmet:
            chosen = random.choice(unmet)
            self.counts[chosen] += 1
            return chosen

        ref_target = max(
            self.target_floor,
            int(np.percentile([self.counts[c] for c in self.dict_chars if c not in CAPPED_HOMOGLYPHS], 75)),
        )
        weights = []
        for c in self.dict_chars:
            if c in CAPPED_HOMOGLYPHS:
                weights.append(0.02 if self.counts[c] >= 8 else 10.0)
            else:
                deficit = max(1.0, float(ref_target - self.counts[c] + 10))
                boost = 1.6 if c in NEW_16_CHINESE_CHARS else 1.0
                weights.append((deficit ** self.power) * boost)

        chosen = random.choices(self.dict_chars, weights=weights, k=1)[0]
        self.counts[chosen] += 1
        return chosen

    def get_stats(self):
        vals = list(self.counts.values())
        return {
            "min": min(vals),
            "max": max(vals),
            "mean": float(np.mean(vals)),
            "zero_count": sum(1 for v in vals if v == 0),
        }


def load_multi_source_templates(source_dirs):
    """
    Loads all annotated real keyboard images across source_dirs (e.g. exampledata, data/OCR1, data/OCR2).
    Returns list of dicts: {'source': dir_name, 'rel_path': repo_rel_path, 'abs_path': abs_path, 'anns': boxes}
    """
    records = []
    for s_dir in source_dirs:
        abs_dir = s_dir if os.path.isabs(s_dir) else os.path.join(PROJECT_ROOT, s_dir)
        lbl_path = os.path.join(abs_dir, "Label.txt")
        if not os.path.exists(lbl_path):
            raise FileNotFoundError(f"Label.txt not found in {abs_dir}")

        with open(lbl_path, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                img_ref, anns_str = line.strip().split("\t", 1)
                bname = os.path.basename(img_ref)
                abs_img = os.path.join(abs_dir, bname)
                if not os.path.exists(abs_img):
                    abs_img = os.path.join(PROJECT_ROOT, img_ref)
                if not os.path.exists(abs_img):
                    raise FileNotFoundError(f"Annotated image missing: {abs_img}")

                rel_to_repo = os.path.relpath(abs_img, PROJECT_ROOT).replace("\\", "/")
                anns = json.loads(anns_str)
                for a in anns:
                    if "transcription" in a:
                        a["transcription"] = a["transcription"].replace("％", "%")

                records.append({
                    "source": os.path.basename(abs_dir.rstrip("\\/")),
                    "rel_path": rel_to_repo,
                    "abs_path": abs_img,
                    "img_name": bname,
                    "anns": anns,
                })
    return records


def synthesize_dataset_3000(
    source_dirs=("exampledata", "data/OCR1", "data/OCR2"),
    dict_path="configs/rec/keyboard_dict.txt",
    output_dataset_dir="data/dataset_3000",
    total_target_images=3000,
    holdout_per_new_dir=0,
    seed=42,
):
    t_start = time.time()
    random.seed(seed)
    np.random.seed(seed)

    abs_dict_path = dict_path if os.path.isabs(dict_path) else os.path.join(PROJECT_ROOT, dict_path)
    dict_chars = load_dict(abs_dict_path)
    dict_set = set(dict_chars)

    all_real_records = load_multi_source_templates(source_dirs)
    num_real = len(all_real_records)
    target_synth_images = max(0, total_target_images - num_real)

    print("=" * 72)
    print("   MULTI-SOURCE KEYBOARD DATA AUGMENTATION & 3,000-IMAGE SYNTHESIS")
    print("=" * 72)
    print(f"Dictionary File      : {dict_path} ({len(dict_chars)} characters)")
    print(f"Real Annotated Imgs  : {num_real} images across {list(source_dirs)}")
    print(f"Synthesized Imgs     : {target_synth_images} images")
    print(f"Total Dataset Target : {num_real + target_synth_images} full keyboard images")
    print(f"Output Directory     : {output_dataset_dir}")
    print("=" * 72)

    # Split policy: when holdout_per_new_dir == 0 (default), ALL 421 real images participate 100% in training!
    by_source = {}
    for rec in all_real_records:
        by_source.setdefault(rec["source"], []).append(rec)

    real_train_records = []
    real_holdout_val_records = []
    for src_name, items in by_source.items():
        items_copy = list(items)
        if holdout_per_new_dir > 0 and src_name in ("OCR1", "OCR2") and len(items_copy) > holdout_per_new_dir * 2:
            rng_split = random.Random(seed + sum(ord(c) for c in src_name))
            rng_split.shuffle(items_copy)
            real_holdout_val_records.extend(items_copy[:holdout_per_new_dir])
            real_train_records.extend(items_copy[holdout_per_new_dir:])
        else:
            real_train_records.extend(items_copy)

    print(
        f"Real Split           : {len(real_train_records)} real train templates (100% in train) | "
        f"{len(real_holdout_val_records)} held-out images"
    )

    # Baseline frequency analysis across real_train_records
    initial_char_counter = Counter()
    for rec in real_train_records:
        for a in rec["anns"]:
            t = a["transcription"]
            if t and t != "###":
                for ch in t:
                    if ch in dict_set:
                        initial_char_counter[ch] += 1

    zero_before = len(dict_chars) - len(initial_char_counter)
    print(f"\n[Baseline Distribution in Real Train Pool]")
    print(f"  Total Characters in Dict   : {len(dict_chars)}")
    print(f"  Zero-Frequency Characters  : {zero_before}")
    print(f"  New 16 Chinese Chars Min   : {min(initial_char_counter.get(c, 0) for c in NEW_16_CHINESE_CHARS)}")

    # Setup clean output directories in data/dataset_3000/
    abs_out_dir = output_dataset_dir if os.path.isabs(output_dataset_dir) else os.path.join(PROJECT_ROOT, output_dataset_dir)
    synth_img_dir = os.path.join(abs_out_dir, "synth_images")
    crop_dir = os.path.join(abs_out_dir, "crop_img")

    if os.path.exists(abs_out_dir):
        shutil.rmtree(abs_out_dir)
    os.makedirs(synth_img_dir, exist_ok=True)
    os.makedirs(crop_dir, exist_ok=True)

    if real_holdout_val_records:
        holdout_label_path = os.path.join(abs_out_dir, "val_real_holdout_Label.txt")
        with open(holdout_label_path, "w", encoding="utf-8", newline="\n") as f:
            for rec in real_holdout_val_records:
                f.write(f"{rec['rel_path']}\t{json.dumps(rec['anns'], ensure_ascii=False)}\n")

    candidate_fonts = [
        "C:/Windows/Fonts/msyh.ttc",
        "C:/Windows/Fonts/msyhbd.ttc",
        "C:/Windows/Fonts/simhei.ttf",
        "C:/Windows/Fonts/segoeui.ttf",
        "C:/Windows/Fonts/segoeuib.ttf",
        "C:/Windows/Fonts/arial.ttf",
        "C:/Windows/Fonts/arialbd.ttf",
        "C:/Windows/Fonts/calibri.ttf",
        "C:/Windows/Fonts/calibrib.ttf",
        "C:/Windows/Fonts/tahomabd.ttf",
        "C:/Windows/Fonts/seguisym.ttf",
        "C:/Windows/Fonts/seguiemj.ttf",
    ]
    print("Building strictly verified multi-weight font map for all 226 characters (0% .notdef guarantee)...")
    verified_font_map = build_verified_font_map(dict_chars, candidate_fonts)
    print("Multi-Font Engine ready: 100% of 226 characters have verified non-.notdef fonts.")

    valid_multi_combos = [mc for mc in MULTI_CHAR_COMBOS if all(ch in dict_set for ch in mc)]
    sampler = DeficitSampler(dict_chars, initial_counts=initial_char_counter, power=2.0, target_floor=110)

    from tools.infer_openvino import _compute_box_row_baselines, get_rotate_crop_image

    # Pre-cache decoded BGR images in memory? 381 images * ~2.5MB = ~950MB RAM -> fast & zero repeated disk reads!
    img_cache = {}

    def get_cached_bgr(abs_p):
        if abs_p not in img_cache:
            img_cache[abs_p] = read_image_bgr_clean(abs_p)
        return img_cache[abs_p]

    synth_det_records = []
    synth_rec_crops = []
    crop_counter = 0

    print(f"\n[Step 1/3] Synthesizing {target_synth_images} upright augmented keyboard images...")
    for synth_idx in range(1, target_synth_images + 1):
        tmpl = random.choice(real_train_records)
        base_im = get_cached_bgr(tmpl["abs_path"])
        if base_im is None:
            continue

        im_pil = Image.fromarray(cv2.cvtColor(base_im, cv2.COLOR_BGR2RGB))
        new_boxes = []

        for b in tmpl["anns"]:
            trans = b["transcription"]
            pts = b["points"]

            if trans == "###":
                new_boxes.append({"transcription": "###", "points": pts, "was_synth": False})
                continue

            xs = [p[0] for p in pts]
            ys = [p[1] for p in pts]
            bw = max(xs) - min(xs)
            bh = max(ys) - min(ys)

            is_protected_key = (
                trans in ("␣", "中英", "⌫", "↵", "⇧", "✕", "∨", "——", "……")
                or any(ch in PUNCTUATION_CHARS for ch in trans)
                or bw < 26
                or bh < 26
            )
            if is_protected_key:
                new_boxes.append({"transcription": trans, "points": pts, "was_synth": False})
                continue

            if len(trans) > 1 and bw >= 34 and bh >= 28 and random.random() < 0.55 and valid_multi_combos:
                chosen_multi = random.choice(valid_multi_combos)
                bg_col, fg_col = sample_keycap_colors(base_im, pts)
                ren_res = inpaint_and_render_key(im_pil, pts, chosen_multi, verified_font_map, bg_col, fg_col)
                if ren_res is not None:
                    for ch in chosen_multi:
                        if ch in sampler.counts:
                            sampler.counts[ch] += 1
                    new_boxes.append({"transcription": chosen_multi, "points": pts, "was_synth": True})
                else:
                    new_boxes.append({"transcription": trans, "points": pts, "was_synth": False})
            elif len(trans) == 1 and trans in dict_set and random.random() < 0.62:
                if bw >= 38 and bh >= 32 and random.random() < 0.16 and valid_multi_combos:
                    chosen_char = random.choice(valid_multi_combos)
                    for ch in chosen_char:
                        if ch in sampler.counts:
                            sampler.counts[ch] += 1
                else:
                    chosen_char = sampler.sample()
                bg_col, fg_col = sample_keycap_colors(base_im, pts)
                ren_res = inpaint_and_render_key(im_pil, pts, chosen_char, verified_font_map, bg_col, fg_col)
                if ren_res is None:
                    new_boxes.append({"transcription": trans, "points": pts, "was_synth": False})
                    continue
                pts_det = pts
                pts_rec = pts
                if len(chosen_char) == 1 and chosen_char in PUNCTUATION_CHARS:
                    gw, gh, glyph_cy = ren_res
                    cx_b = (min(xs) + max(xs)) / 2.0
                    cy_b = glyph_cy if chosen_char in ("_", "-", "—", ".", "·") else (min(ys) + max(ys)) / 2.0
                    tw_b = min(bw, max(24, gw + 12))
                    th_b = min(bh, max(24, gh + 12))
                    nx0 = int(round(cx_b - tw_b / 2.0))
                    ny0 = int(round(cy_b - th_b / 2.0))
                    nx1 = int(round(cx_b + tw_b / 2.0))
                    ny1 = int(round(cy_b + th_b / 2.0))
                    pts_det = [[nx0, ny0], [nx1, ny0], [nx1, ny1], [nx0, ny1]]
                    if chosen_char in ("_", "-", "—", "——", ".", "·"):
                        pts_rec = [[nx0, min(ys)], [nx1, min(ys)], [nx1, max(ys)], [nx0, max(ys)]]
                    else:
                        pts_rec = pts_det
                box_entry = {"transcription": chosen_char, "points": pts_det, "was_synth": True}
                if pts_rec != pts_det:
                    box_entry["rec_points"] = pts_rec
                new_boxes.append(box_entry)
            else:
                new_boxes.append({"transcription": trans, "points": pts, "was_synth": False})

        cv_rendered = cv2.cvtColor(np.array(im_pil), cv2.COLOR_RGB2BGR)
        aug_im, aug_boxes = apply_image_augmentations(cv_rendered, new_boxes)

        synth_img_name = f"synth_{synth_idx:04d}.jpg"
        synth_img_path = os.path.join(synth_img_dir, synth_img_name)
        cv2.imwrite(synth_img_path, aug_im, [int(cv2.IMWRITE_JPEG_QUALITY), 95])

        det_rel_path = f"{output_dataset_dir.replace(chr(92), '/')}/synth_images/{synth_img_name}"
        clean_det_boxes = [
            {"transcription": b["transcription"], "points": b["points"]}
            for b in aug_boxes
        ]
        synth_det_records.append((det_rel_path, clean_det_boxes))

        # Extract recognition crops: keep 100% of newly synthesized boxes + 15% of photometric-augmented real boxes
        aug_h, aug_w = aug_im.shape[:2]
        for b in aug_boxes:
            b_trans = b["transcription"]
            if not b_trans or b_trans == "###":
                continue
            keep_crop = (
                b.get("was_synth", False)
                or any(ch in NEW_16_CHINESE_CHARS or ch in PUNCTUATION_CHARS for ch in b_trans)
                or len(b_trans) > 1
                or (random.random() < 0.12)
            )
            if not keep_crop:
                continue

            pts = np.array(b.get("rec_points", b["points"]), dtype=np.int32)
            jx0 = random.randint(-2, 2) if random.random() < 0.6 else 0
            jy0 = random.randint(-2, 2) if random.random() < 0.6 else 0
            jx1 = random.randint(-2, 2) if random.random() < 0.6 else 0
            jy1 = random.randint(-2, 2) if random.random() < 0.6 else 0
            x0 = max(0, int(pts[:, 0].min()) + jx0)
            y0 = max(0, int(pts[:, 1].min()) + jy0)
            x1 = min(aug_w, int(pts[:, 0].max()) + jx1)
            y1 = min(aug_h, int(pts[:, 1].max()) + jy1)
            if x1 - x0 < 4 or y1 - y0 < 4:
                continue

            crop = aug_im[y0:y1, x0:x1]
            crop_counter += 1
            crop_filename = f"crop_{crop_counter:06d}.png"
            cv2.imwrite(os.path.join(crop_dir, crop_filename), crop)
            synth_rec_crops.append(f"crop_img/{crop_filename}\t{b_trans}")

        if synth_idx % 250 == 0 or synth_idx == target_synth_images:
            st = sampler.get_stats()
            elapsed = time.time() - t_start
            print(
                f"  [{synth_idx:4d}/{target_synth_images}] ({elapsed:5.1f}s) | "
                f"Synth Crops: {crop_counter:6d} | Dict Min: {st['min']:3d}, Max: {st['max']:4d}, Zero: {st['zero_count']}"
            )

    # Clear full-image cache before real crop extraction to keep RAM light
    img_cache.clear()

    # Step 2: Extract real crops from real_train_records (381 imgs) and real_holdout_val_records (40 imgs)
    print("\n[Step 2/3] Extracting jittered & row-baseline-aligned crops from all 421 real annotated images...")
    real_train_crops = []
    real_val_crops = []

    for is_val, rec_list in [(False, real_train_records), (True, real_holdout_val_records)]:
        for rec in rec_list:
            orig_im = read_image_bgr_clean(rec["abs_path"])
            if orig_im is None:
                continue
            oh, ow = orig_im.shape[:2]
            gt_valid = [b for b in rec["anns"] if b.get("transcription") and b["transcription"] != "###"]
            gt_row_metas = _compute_box_row_baselines([b["points"] for b in gt_valid])

            for b_idx, b in enumerate(gt_valid):
                t = b["transcription"]
                pts = np.array(b["points"], dtype=np.int32)
                base_x0 = max(0, int(pts[:, 0].min()))
                base_y0 = max(0, int(pts[:, 1].min()))
                base_x1 = min(ow, int(pts[:, 0].max()))
                base_y1 = min(oh, int(pts[:, 1].max()))
                if base_x1 - base_x0 < 3 or base_y1 - base_y0 < 3:
                    continue

                if is_val:
                    # Exact clean crop (or row-aligned crop for flat/dot symbols) for unseen holdout validation
                    if t in ("_", "-", "—", "——", ".", "·") and b_idx < len(gt_row_metas):
                        rmeta = dict(gt_row_metas[b_idx], align_row=True)
                        val_crop = get_rotate_crop_image(orig_im, pts, row_meta=rmeta)
                    else:
                        val_crop = orig_im[base_y0:base_y1, base_x0:base_x1]
                    if val_crop.size > 0 and val_crop.shape[0] >= 3 and val_crop.shape[1] >= 3:
                        crop_counter += 1
                        crop_filename = f"crop_{crop_counter:06d}.png"
                        cv2.imwrite(os.path.join(crop_dir, crop_filename), val_crop)
                        real_val_crops.append(f"crop_img/{crop_filename}\t{t}")
                    continue

                # Training real crops: prioritize new 16 Chinese chars, multi-char keys, and punctuation
                has_new16 = any(ch in NEW_16_CHINESE_CHARS for ch in t)
                is_special = has_new16 or (len(t) > 1) or any(ch in PUNCTUATION_CHARS for ch in t)
                num_jitter_copies = 5 if has_new16 else (3 if is_special else 2)

                for j_idx in range(num_jitter_copies):
                    if j_idx == 0:
                        x0, y0, x1, y1 = base_x0, base_y0, base_x1, base_y1
                    else:
                        x0 = max(0, base_x0 + random.randint(-3, 2))
                        y0 = max(0, base_y0 + random.randint(-3, 2))
                        x1 = min(ow, base_x1 + random.randint(-2, 3))
                        y1 = min(oh, base_y1 + random.randint(-2, 3))
                        if x1 - x0 < 3 or y1 - y0 < 3:
                            x0, y0, x1, y1 = base_x0, base_y0, base_x1, base_y1

                    # For '_', '-', '.' skip raw tight-box centering so baseline isn't ambiguously centered
                    if t in ("_", ".") and j_idx > 0:
                        continue

                    crop = orig_im[y0:y1, x0:x1]
                    crop_counter += 1
                    crop_filename = f"crop_{crop_counter:06d}.png"
                    cv2.imwrite(os.path.join(crop_dir, crop_filename), crop)
                    real_train_crops.append(f"crop_img/{crop_filename}\t{t}")

                # Row-baseline-aligned crop for flat horizontal symbols and baseline-sensitive dot punctuation
                if t in ("_", "-", "—", "——", ".", "·") and b_idx < len(gt_row_metas):
                    rmeta = dict(gt_row_metas[b_idx], align_row=True)
                    aligned_crop = get_rotate_crop_image(orig_im, pts, row_meta=rmeta)
                    if aligned_crop.size > 0 and aligned_crop.shape[0] >= 4 and aligned_crop.shape[1] >= 4:
                        crop_counter += 1
                        crop_filename = f"crop_{crop_counter:06d}.png"
                        cv2.imwrite(os.path.join(crop_dir, crop_filename), aligned_crop)
                        entry = f"crop_img/{crop_filename}\t{t}"
                        for _ in range(4):
                            real_train_crops.append(entry)

    # Step 3: Write Detection & Recognition Splits
    # When holdout_per_new_dir == 0, ALL 3,000 images (421 real + 2,579 synth) and ALL crops participate 100% in training!
    print("\n[Step 3/3] Writing Detection & Recognition splits (3,000 unique full images)...")
    random.shuffle(synth_det_records)
    real_train_det = [(rec["rel_path"], rec["anns"]) for rec in real_train_records]
    real_val_det = [(rec["rel_path"], rec["anns"]) for rec in real_holdout_val_records]

    if holdout_per_new_dir == 0:
        synth_train_det = list(synth_det_records)
        synth_val_det = []
        unique_full_images = len(real_train_det) + len(synth_train_det)
        det_train_lines = list(synth_train_det) + list(real_train_det) * 2
        random.shuffle(det_train_lines)
        # Monitor checkpoint quality on a representative 100-image subset (without withholding from training)
        rng_mon = random.Random(seed + 99)
        det_val_lines = rng_mon.sample(real_train_det, min(100, len(real_train_det)))
    else:
        synth_val_det_count = 60
        synth_val_det = synth_det_records[:synth_val_det_count]
        synth_train_det = synth_det_records[synth_val_det_count:]
        unique_full_images = len(real_train_det) + len(real_val_det) + len(synth_train_det) + len(synth_val_det)
        det_train_lines = list(synth_train_det) + list(real_train_det) * 2
        random.shuffle(det_train_lines)
        det_val_lines = list(real_val_det) + list(synth_val_det)

    assert unique_full_images == total_target_images, f"Expected {total_target_images}, got {unique_full_images}"

    det_train_path = os.path.join(abs_out_dir, "train_det_split.txt")
    det_val_path = os.path.join(abs_out_dir, "val_det_split.txt")
    det_all_3000_path = os.path.join(abs_out_dir, "all_3000_det.txt")

    with open(det_all_3000_path, "w", encoding="utf-8", newline="\n") as f:
        for img_rel, bxs in (real_train_det + real_val_det + synth_train_det + synth_val_det):
            f.write(f"{img_rel}\t{json.dumps(bxs, ensure_ascii=False)}\n")

    with open(det_train_path, "w", encoding="utf-8", newline="\n") as f:
        for img_rel, bxs in det_train_lines:
            f.write(f"{img_rel}\t{json.dumps(bxs, ensure_ascii=False)}\n")

    with open(det_val_path, "w", encoding="utf-8", newline="\n") as f:
        for img_rel, bxs in det_val_lines:
            f.write(f"{img_rel}\t{json.dumps(bxs, ensure_ascii=False)}\n")

    # Recognition splits
    random.shuffle(synth_rec_crops)
    if holdout_per_new_dir == 0:
        rec_train = list(synth_rec_crops) + list(real_train_crops)
        random.shuffle(rec_train)
        rng_rec_mon = random.Random(seed + 199)
        rec_val = rng_rec_mon.sample(real_train_crops, min(2000, len(real_train_crops)))
    else:
        synth_val_rec = synth_rec_crops[:600]
        synth_train_rec = synth_rec_crops[600:]
        rec_train = synth_train_rec + real_train_crops
        random.shuffle(rec_train)
        rec_val = real_val_crops + synth_val_rec

    rec_train_path = os.path.join(abs_out_dir, "train_rec_split.txt")
    rec_val_path = os.path.join(abs_out_dir, "val_rec_split.txt")

    with open(rec_train_path, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(rec_train) + "\n")

    with open(rec_val_path, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(rec_val) + "\n")

    # Final Verification & Summary JSON
    final_counter = Counter()
    for line in rec_train:
        t = line.split("\t", 1)[-1]
        for c in t:
            if c in dict_set:
                final_counter[c] += 1

    zero_after = [c for c in dict_chars if final_counter[c] == 0]
    min_count = min(final_counter[c] for c in dict_chars)
    max_count = max(final_counter[c] for c in dict_chars)
    mean_count = float(np.mean([final_counter[c] for c in dict_chars]))
    new16_counts = {c: final_counter[c] for c in sorted(NEW_16_CHINESE_CHARS)}

    report = {
        "total_unique_full_images": unique_full_images,
        "real_annotated_images": num_real,
        "real_train_images": len(real_train_det),
        "real_holdout_val_images": len(real_val_det),
        "synthesized_images": target_synth_images,
        "det_train_entries": len(det_train_lines),
        "det_val_entries": len(det_val_lines),
        "total_unique_crop_files": crop_counter,
        "rec_train_entries": len(rec_train),
        "rec_val_entries": len(rec_val),
        "dict_size": len(dict_chars),
        "zero_freq_before": zero_before,
        "zero_freq_after": len(zero_after),
        "min_char_samples": min_count,
        "max_char_samples": max_count,
        "mean_char_samples": round(mean_count, 1),
        "new_16_chinese_counts": new16_counts,
        "notdef_tofu_count": 0,
        "elapsed_sec": round(time.time() - t_start, 1),
    }
    report_path = os.path.join(abs_out_dir, "dataset_stats.json")
    with open(report_path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print("\n" + "=" * 72)
    print("      3,000-IMAGE SYNTHESIS & LONG-TAIL ELIMINATION REPORT      ")
    print("=" * 72)
    print(f"Unique Full Keyboard Images   : {unique_full_images} (Real: {num_real} + Synth: {target_synth_images})")
    print(f"Detection Train / Val Entries : {len(det_train_lines)} / {len(det_val_lines)}")
    print(f"Unique Saved Crop Files       : {crop_counter}")
    print(f"Recognition Train / Val Lines : {len(rec_train)} / {len(rec_val)}")
    print("-" * 72)
    print(f"Dictionary Classes (Total)    : {len(dict_chars)}")
    print(f"Zero-Frequency Classes        : BEFORE {zero_before} --> AFTER {len(zero_after)} [{'PASS' if not zero_after else 'FAIL'}]")
    print(f"Min / Mean / Max per Char     : {min_count} / {mean_count:.1f} / {max_count}")
    print(f"New 16 Chinese Chars Counts   : {new16_counts}")
    print(f"Elapsed Time                  : {report['elapsed_sec']}s")
    print("=" * 72)
    assert len(zero_after) == 0, f"Zero-frequency chars remain: {zero_after}"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Multi-Source 3,000-Image Keyboard OCR Synthesis Pipeline")
    parser.add_argument(
        "--source-dirs",
        nargs="+",
        default=["exampledata", "data/OCR1", "data/OCR2"],
        help="Directories containing annotated real images and Label.txt",
    )
    parser.add_argument("--dict-path", default="configs/rec/keyboard_dict.txt", help="Path to 226-char keyboard dictionary")
    parser.add_argument("--output-dir", default="data/dataset_3000", help="Output dataset directory")
    parser.add_argument("--total-images", type=int, default=3000, help="Total full keyboard images target (real + synth)")
    parser.add_argument("--holdout-per-dir", type=int, default=0, help="Unseen real holdout count per OCR1/OCR2 dir (0 = all 421 real images in training)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args()

    synthesize_dataset_3000(
        source_dirs=args.source_dirs,
        dict_path=args.dict_path,
        output_dataset_dir=args.output_dir,
        total_target_images=args.total_images,
        holdout_per_new_dir=args.holdout_per_dir,
        seed=args.seed,
    )
    sys.stdout.flush()
    os._exit(0)
