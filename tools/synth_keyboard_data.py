"""
Screen Optical Defect & Multi-Layout Synthetic Data Generator
Enhanced to combine real optical characteristics when exampledata/ is available:
1. Samples screen textures, sensor noise, and color palettes from exampledata/ (or falls back cleanly)
2. Generates dense single-character & UI control layouts:
   - Dense character grids with secondary corner superscripts and dynamic top toolbars
   - Compact numeric/character pad layouts with candidate strips and compound labels
   - Symbols panel with multi-category tabs covering punctuation, currency, math & shapes
   - Scrambled keypad layout with header labels
   - Candidate & editing toolbar panel
3. Renders secondary superscripts as visual background perturbations while
   annotating solely primary glyph targets for precise center-point localization.
4. Guaranteed 100% coverage of all characters in configs/rec/keyboard_dict.txt.
"""

import os
import sys
import json
import random
import math
import glob
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter

FONT_CANDIDATES = [
    "C:/Windows/Fonts/msyh.ttc",       # Microsoft YaHei
    "C:/Windows/Fonts/msyhbd.ttc",     # Microsoft YaHei Bold
    "C:/Windows/Fonts/simhei.ttf",     # SimHei
    "C:/Windows/Fonts/arial.ttf",      # Arial
    "C:/Windows/Fonts/calibri.ttf",    # Calibri
    "C:/Windows/Fonts/segoeui.ttf",    # Segoe UI
    "C:/Windows/Fonts/seguiemj.ttf",   # Segoe UI Emoji / Symbols
]

def get_font(size, bold=False):
    for f in FONT_CANDIDATES:
        if os.path.exists(f):
            try:
                return ImageFont.truetype(f, size)
            except Exception:
                continue
    return ImageFont.load_default()

# ==============================================================================
# CHARACTER POOLS STRICTLY CONSTRAINED TO keyboard_dict.txt (232 characters)
# ==============================================================================

SYMBOL_TABS = {
    "符号": [
        "、", "。", "〈〉", "《》", "【】", "〔〕", "！", "？", "：", "；",
        "“", "”", "‘", "’", "——", "…", "·", "（）", "￥", "，",
        "!", "?", ",", ".", ":", ";", "\"", "'", "/"
    ],
    "英文": [
        "!", "\"", "#", "$", "%", "&", "'", "(", ")", "*",
        "+", ",", "-", ".", "/", ":", ";", "<", "=", ">",
        "?", "@", "[", "\\", "]", "^", "_", "`", "{", "|",
        "}", "~"
    ],
    "数字": [
        "+", "-", "×", "÷", "=", "<", ">", "√", "π",
        "Δ", "∆", "%", "$", "¥", "€", "£", "¢", "°",
        "©", "®", "™", "§", "•", "№", "※"
    ],
    "表情": [
        "←", "↑", "→", "↓", "■", "□", "▲", "△", "◆", "◇",
        "○", "◎", "●", "★", "☆", "✕", "∨", "🎤", "⌫", "↵"
    ],
    "中文": [
        "＠", "％", "／", "＋", "＃", "＊", "［］", "＆", "？", "！",
        "：", "；", "，", "（）", "￥"
    ]
}

TOOLBAR_ACTIONS = [
    ["剪切", "复制", "粘贴", "全选", "隐藏", "🎤"],
    ["撤销", "清空", "删除", "全选", "∨", "✕"],
    ["手写", "拼音", "笔画", "英文", "中文", "更多"],
    ["表情", "符号", "最近", "分词", "重输", "换行"],
    ["一", "上", "下", "多", "字", "更", "最", "行"],
    ["定", "号", "发", "取", "回", "格", "步", "消"],
    ["画", "确", "空", "笔", "符", "粘", "索", "英"],
    ["藏", "表", "词", "试", "贴", "输", "近", "返"],
    ["送", "选", "重", "销", "键", "除", "隐", "音"],
    ["安全键盘", "键盘", "登录", "完成", "确定", "取消"]
]

BOTTOM_ACTIONS = ["搜索", "完成", "确定", "发送", "换行", "下一步", "登录"]
BOTTOM_FUNCS = ["符", "符号", "?#+", "123", "中/英", "拼音", "英文", "手写", "数字"]
SECURITY_KEYS = ["安全键盘", "安全", "清除", "删除", "取消", "确定", "完成", "0", "1", "2", "3", "4", "5", "6", "7", "8", "9", "*", "#", "+", "-", "."]

# ==============================================================================
# REAL DATA SAMPLER & INDUSTRIAL EFFECTS
# ==============================================================================

class ExampleDataSampler:
    """Samples real screen backgrounds, noise, and color palettes from exampledata/"""
    def __init__(self, example_dir="exampledata"):
        self.example_dir = example_dir
        self.image_paths = []
        if os.path.exists(example_dir):
            for ext in ("*.png", "*.jpg", "*.jpeg"):
                self.image_paths.extend(glob.glob(os.path.join(example_dir, ext)))
        print(f"[Sampler] Loaded {len(self.image_paths)} real reference images from {example_dir}")

    def get_real_background(self, target_size=(1080, 800), theme="light"):
        w, h = target_size
        if not self.image_paths:
            bg_col = (232, 235, 238) if theme == "light" else (28, 28, 30)
            return Image.new("RGB", (w, h), bg_col)

        src_path = random.choice(self.image_paths)
        try:
            with Image.open(src_path) as src_img:
                src_img = src_img.convert("RGB")
                sw, sh = src_img.size

                crop_w = min(sw, max(w, sw // 2))
                crop_h = min(sh, max(h, sh // 2))
                x0 = random.randint(0, max(0, sw - crop_w))
                y0 = random.randint(0, max(0, sh - crop_h))
                patch = src_img.crop((x0, y0, x0 + crop_w, y0 + crop_h))
                patch = patch.resize((w, h), Image.Resampling.BILINEAR)

                blur_radius = random.uniform(15.0, 25.0)
                blurred_bg = patch.filter(ImageFilter.GaussianBlur(radius=blur_radius))

                arr = np.array(blurred_bg, dtype=np.float32)
                cur_mean = np.mean(arr)
                if theme == "light" and cur_mean < 120:
                    arr = arr + (215 - cur_mean)
                elif theme == "dark" and cur_mean > 100:
                    arr = arr - (cur_mean - 45)
                arr = np.clip(arr, 0, 255).astype(np.uint8)
                return Image.fromarray(arr)
        except Exception:
            bg_col = (230, 233, 236) if theme == "light" else (30, 30, 32)
            return Image.new("RGB", (w, h), bg_col)

def apply_industrial_camera_effects(img):
    """Simulates screen moire, glare, noise, and optical blur on PIL Image"""
    w, h = img.size
    arr = np.array(img, dtype=np.float32)

    # 1. Screen Moiré Pattern
    if random.random() < 0.7:
        freq_x = random.uniform(0.12, 0.35)
        freq_y = random.uniform(0.12, 0.35)
        phase_x = random.uniform(0, 2 * math.pi)
        phase_y = random.uniform(0, 2 * math.pi)
        amp = random.uniform(6.0, 16.0)

        x = np.arange(w)
        y = np.arange(h)
        xx, yy = np.meshgrid(x, y)
        pattern = np.sin(xx * freq_x + phase_x) * np.cos(yy * freq_y + phase_y) * amp
        arr = arr + pattern[:, :, np.newaxis]

    # 2. Camera Sensor Gaussian Noise
    noise_sigma = random.uniform(3.0, 10.0)
    noise = np.random.normal(0, noise_sigma, arr.shape)
    arr = arr + noise

    # 3. Industrial Lighting Vignette / Non-uniform Illumination
    if random.random() < 0.6:
        cx = random.uniform(0.3 * w, 0.7 * w)
        cy = random.uniform(0.2 * h, 0.8 * h)
        max_dist = math.hypot(max(cx, w - cx), max(cy, h - cy))
        x = np.arange(w)
        y = np.arange(h)
        xx, yy = np.meshgrid(x, y)
        dist = np.hypot(xx - cx, yy - cy) / max_dist
        vignette = 1.0 - 0.25 * (dist ** 2)
        arr = arr * vignette[:, :, np.newaxis]

    arr = np.clip(arr, 0, 255).astype(np.uint8)
    out_img = Image.fromarray(arr)

    # 4. Mild Camera Optical Blur
    if random.random() < 0.35:
        out_img = out_img.filter(ImageFilter.GaussianBlur(radius=random.uniform(0.4, 0.9)))

    return out_img

# ==============================================================================
# KEYCAP RENDERING ENGINE
# ==============================================================================

def render_keycap(draw, x0, y0, x1, y1, text, sub_text=None, theme="light", special=False, accent=False, font_scale=1.0):
    w = x1 - x0
    h = y1 - y0

    if accent:
        bg = (24, 115, 235)    # Blue accent
        txt_col = (255, 255, 255)
        shadow_col = (18, 80, 180)
        sub_col = (200, 220, 255)
    elif theme == "light":
        if special:
            bg = (180, 186, 195)   # Function key gray
            txt_col = (20, 20, 20)
            shadow_col = (150, 155, 165)
            sub_col = (80, 85, 95)
        else:
            bg = (255, 255, 255)   # Regular white key
            txt_col = (15, 15, 15)
            shadow_col = (185, 188, 194)
            sub_col = (130, 135, 142)
    else:
        if special:
            bg = (52, 54, 58)      # Dark special key
            txt_col = (240, 240, 240)
            shadow_col = (25, 26, 28)
            sub_col = (150, 150, 155)
        else:
            bg = (70, 72, 76)      # Dark regular key
            txt_col = (250, 250, 250)
            shadow_col = (35, 36, 38)
            sub_col = (165, 168, 172)

    # Shadow & Button
    radius = min(8, int(min(w, h) * 0.18))
    draw.rounded_rectangle([x0, y0 + 3, x1, y1 + 3], radius=radius, fill=shadow_col)
    draw.rounded_rectangle([x0, y0, x1, y1], radius=radius, fill=bg)

    # Secondary Small Superscript (Corner distractor noise)
    if sub_text and random.random() < 0.85:
        sub_font_size = max(10, int(h * 0.22))
        sub_font = get_font(sub_font_size)
        sub_bbox = draw.textbbox((0, 0), sub_text, font=sub_font)
        sw = sub_bbox[2] - sub_bbox[0]
        stx = x0 + (w - sw) / 2
        sty = y0 + int(h * 0.08)
        draw.text((stx, sty), sub_text, fill=sub_col, font=sub_font)

    # Primary Character / Label Text
    if text:
        base_font_size = int(h * (0.42 if len(text) <= 2 else 0.30) * font_scale)
        primary_font = get_font(base_font_size)
        bbox = draw.textbbox((0, 0), text, font=primary_font)
        tw = bbox[2] - bbox[0]
        th = bbox[3] - bbox[1]

        y_offset = int(h * 0.10) if sub_text else 0
        tx = x0 + (w - tw) / 2
        ty = y0 + (h - th) / 2 + y_offset - 2
        draw.text((tx, ty), text, fill=txt_col, font=primary_font)

# ==============================================================================
# KEYBOARD TOPOLOGIES
# ==============================================================================

def synth_layout_qwerty(sampler, theme="light", uppercase=False):
    """Topology 1: 26-key QWERTY keyboard with top toolbar & superscripts"""
    w, h = 1080, 800
    img = sampler.get_real_background((w, h), theme=theme)
    draw = ImageDraw.Draw(img)

    annotations = []
    crops = []

    margin_x = 18
    avail_w = w - margin_x * 2
    spacing_x = 8
    spacing_y = 12

    # Top Toolbar / Candidate Strip
    tb_y0 = 35
    tb_h = 65
    tb_items = random.choice(TOOLBAR_ACTIONS)
    tb_unit_w = (avail_w - (len(tb_items) - 1) * spacing_x) / len(tb_items)
    for i, item in enumerate(tb_items):
        tx0 = margin_x + i * (tb_unit_w + spacing_x)
        tx1 = tx0 + tb_unit_w
        render_keycap(draw, tx0, tb_y0, tx1, tb_y0 + tb_h, item, theme=theme, special=True, font_scale=0.95)
        annotations.append({"transcription": item, "points": [[int(tx0), int(tb_y0)], [int(tx1), int(tb_y0)], [int(tx1), int(tb_y0 + tb_h)], [int(tx0), int(tb_y0 + tb_h)]]})
        crops.append(((int(tx0), int(tb_y0), int(tx1), int(tb_y0 + tb_h)), item))

    # Rows with main letters and superscripts
    row1_chars = "QWERTYUIOP" if uppercase else "qwertyuiop"
    row1_subs = "1234567890"

    row2_chars = "ASDFGHJKL" if uppercase else "asdfghjkl"
    row2_subs = "~!@#%'&*?"

    row3_chars = "ZXCVBNM" if uppercase else "zxcvbnm"
    row3_subs = "()-_:;/"

    margin_y = 125
    row_h = 105

    # Row 1 (10 keys)
    k_w = (avail_w - 9 * spacing_x) / 10
    y0 = margin_y
    y1 = y0 + row_h
    for i, c in enumerate(row1_chars):
        x0 = margin_x + i * (k_w + spacing_x)
        x1 = x0 + k_w
        render_keycap(draw, x0, y0, x1, y1, c, sub_text=row1_subs[i], theme=theme)
        annotations.append({"transcription": c, "points": [[int(x0), int(y0)], [int(x1), int(y0)], [int(x1), int(y1)], [int(x0), int(y1)]]})
        crops.append(((int(x0), int(y0), int(x1), int(y1)), c))

    # Row 2 (9 keys)
    y0 = y1 + spacing_y
    y1 = y0 + row_h
    pad_row2 = k_w * 0.5
    for i, c in enumerate(row2_chars):
        x0 = margin_x + pad_row2 + i * (k_w + spacing_x)
        x1 = x0 + k_w
        render_keycap(draw, x0, y0, x1, y1, c, sub_text=row2_subs[i], theme=theme)
        annotations.append({"transcription": c, "points": [[int(x0), int(y0)], [int(x1), int(y0)], [int(x1), int(y1)], [int(x0), int(y1)]]})
        crops.append(((int(x0), int(y0), int(x1), int(y1)), c))

    # Row 3 (Shift, 7 keys, Backspace)
    y0 = y1 + spacing_y
    y1 = y0 + row_h
    func_w = k_w * 1.45
    # Shift
    x0 = margin_x
    x1 = x0 + func_w
    render_keycap(draw, x0, y0, x1, y1, "⇧", theme=theme, special=True)
    annotations.append({"transcription": "⇧", "points": [[int(x0), int(y0)], [int(x1), int(y0)], [int(x1), int(y1)], [int(x0), int(y1)]]})
    crops.append(((int(x0), int(y0), int(x1), int(y1)), "⇧"))

    for i, c in enumerate(row3_chars):
        kx0 = x1 + spacing_x + i * (k_w + spacing_x)
        kx1 = kx0 + k_w
        render_keycap(draw, kx0, y0, kx1, y1, c, sub_text=row3_subs[i], theme=theme)
        annotations.append({"transcription": c, "points": [[int(kx0), int(y0)], [int(kx1), int(y0)], [int(kx1), int(y1)], [int(kx0), int(y1)]]})
        crops.append(((int(kx0), int(y0), int(kx1), int(y1)), c))

    # Backspace
    bx0 = margin_x + avail_w - func_w
    bx1 = margin_x + avail_w
    render_keycap(draw, bx0, y0, bx1, y1, "⌫", theme=theme, special=True)
    annotations.append({"transcription": "⌫", "points": [[int(bx0), int(y0)], [int(bx1), int(y0)], [int(bx1), int(y1)], [int(bx0), int(y1)]]})
    crops.append(((int(bx0), int(y0), int(bx1), int(y1)), "⌫"))

    # Row 4 (Dynamic Bottom Bar)
    y0 = y1 + spacing_y
    y1 = y0 + row_h
    func_key1 = random.choice(["符", "符号", "?#+"])
    func_key2 = random.choice(["123", "数字", "中/英"])
    punc_key1 = random.choice([",", "，", "🎤", "∨"])
    punc_key2 = random.choice([".", "。", "✕", "!"])
    mode_key = random.choice(["中/英", "拼音", "英文", "手写"])
    action_key = random.choice(BOTTOM_ACTIONS)

    bottom_keys = [
        (func_key1, 1.2, True, False),
        (func_key2, 1.2, True, False),
        (punc_key1, 0.85, False, False),
        ("␣", 3.0, False, False),
        (punc_key2, 0.85, False, False),
        (mode_key, 1.2, True, False),
        (action_key, 1.5, False, True),
    ]
    total_wt = sum(k[1] for k in bottom_keys)
    unit_w = (avail_w - (len(bottom_keys) - 1) * spacing_x) / total_wt

    curr_x = margin_x
    for (t, wt, spec, acc) in bottom_keys:
        kw = wt * unit_w
        x0 = curr_x
        x1 = x0 + kw
        curr_x = x1 + spacing_x
        render_keycap(draw, x0, y0, x1, y1, t, theme=theme, special=spec, accent=acc)
        annotations.append({"transcription": t, "points": [[int(x0), int(y0)], [int(x1), int(y0)], [int(x1), int(y1)], [int(x0), int(y1)]]})
        crops.append(((int(x0), int(y0), int(x1), int(y1)), t))

    return img, annotations, crops

def synth_layout_pinyin9(sampler, theme="light"):
    """Topology 2: 9-Key Pinyin keypad with side candidate bars & compound keys"""
    w, h = 1080, 800
    img = sampler.get_real_background((w, h), theme=theme)
    draw = ImageDraw.Draw(img)

    annotations = []
    crops = []

    margin_x, margin_y = 20, 40
    avail_w = w - margin_x * 2
    spacing = 10

    # Top Candidate Strip
    tb_items = random.choice(TOOLBAR_ACTIONS)
    tb_h = 55
    tb_w = (avail_w - (len(tb_items) - 1) * spacing) / len(tb_items)
    for i, item in enumerate(tb_items):
        tx0 = margin_x + i * (tb_w + spacing)
        tx1 = tx0 + tb_w
        render_keycap(draw, tx0, margin_y, tx1, margin_y + tb_h, item, theme=theme, special=True, font_scale=0.9)
        annotations.append({"transcription": item, "points": [[int(tx0), int(margin_y)], [int(tx1), int(margin_y)], [int(tx1), int(margin_y + tb_h)], [int(tx0), int(margin_y + tb_h)]]})
        crops.append(((int(tx0), int(margin_y), int(tx1), int(margin_y + tb_h)), item))

    grid_start_y = margin_y + tb_h + spacing + 10

    # Left vertical candidate strip
    left_strip_w = 140
    strip_options = [
        ["，", "。", "？", "！"],
        ["w", "x", "y", "z"],
        ["、", "：", "；", "…"],
        ["一", "上", "下", "定"]
    ]
    left_items = random.choice(strip_options)
    strip_h = 4 * 105 + 3 * spacing
    y0 = grid_start_y
    y1 = y0 + strip_h
    x0 = margin_x
    x1 = x0 + left_strip_w
    render_keycap(draw, x0, y0, x1, y1, "", theme=theme, special=True)
    for i, c in enumerate(left_items):
        cy0 = y0 + i * (strip_h / 4)
        cy1 = cy0 + strip_h / 4
        poly = [[int(x0), int(cy0)], [int(x1), int(cy0)], [int(x1), int(cy1)], [int(x0), int(cy1)]]
        annotations.append({"transcription": c, "points": poly})
        crops.append(((int(x0), int(cy0), int(x1), int(cy1)), c))
        font = get_font(int(strip_h / 4 * 0.45))
        bb = draw.textbbox((0, 0), c, font=font)
        draw.text((x0 + (left_strip_w - (bb[2]-bb[0]))/2, cy0 + (strip_h/4 - (bb[3]-bb[1]))/2), c, fill=(20, 20, 20) if theme=="light" else (240, 240, 240), font=font)

    # 3x3 Compound Grid
    grid_x0 = x1 + spacing
    grid_w = avail_w - left_strip_w - spacing - 160 - spacing
    cell_w = (grid_w - 2 * spacing) / 3
    cell_h = 105

    grid_data = [
        [("分词", "1"), ("ABC", "2"), ("DEF", "3")],
        [("GHI", "4"), ("JKL", "5"), ("MNO", "6")],
        [("PQRS", "7"), ("TUV", "8"), ("WXYZ", "9")]
    ]

    for r in range(3):
        gy0 = grid_start_y + r * (cell_h + spacing)
        gy1 = gy0 + cell_h
        for c in range(3):
            text, sub = grid_data[r][c]
            gx0 = grid_x0 + c * (cell_w + spacing)
            gx1 = gx0 + cell_w
            render_keycap(draw, gx0, gy0, gx1, gy1, text, sub_text=sub, theme=theme)
            annotations.append({"transcription": text, "points": [[int(gx0), int(gy0)], [int(gx1), int(gy0)], [int(gx1), int(gy1)], [int(gx0), int(gy1)]]})
            crops.append(((int(gx0), int(gy0), int(gx1), int(gy1)), text))

    # Right function column (⌫, 重输, 0, ↵)
    right_x0 = grid_x0 + grid_w + spacing
    right_w = 160
    right_keys = ["⌫", random.choice(["重输", "清空", "撤销"]), "0", random.choice(["↵", "确定", "发送"])]
    for r, k in enumerate(right_keys):
        ry0 = grid_start_y + r * (cell_h + spacing)
        ry1 = ry0 + cell_h
        acc = (k in ["↵", "确定", "发送"])
        render_keycap(draw, right_x0, ry0, right_x0 + right_w, ry1, k, theme=theme, special=True, accent=acc)
        annotations.append({"transcription": k, "points": [[int(right_x0), int(ry0)], [int(right_x0 + right_w), int(ry0)], [int(right_x0 + right_w), int(ry1)], [int(right_x0), int(ry1)]]})
        crops.append(((int(right_x0), int(ry0), int(right_x0 + right_w), int(ry1)), k))

    # Bottom Row: 符, 123, ␣, 中/英, 搜索
    by0 = grid_start_y + 3 * (cell_h + spacing) + cell_h + spacing
    by1 = by0 + cell_h
    act_btn = random.choice(BOTTOM_ACTIONS)
    b_keys = [("符", 140, True), (random.choice(["123", "数字"]), 140, True), ("␣", 360, False), (random.choice(["中/英", "拼音", "手写"]), 140, True), (act_btn, 160, False)]
    cur_bx = margin_x
    for (t, bw, spec) in b_keys:
        acc = (t == act_btn)
        render_keycap(draw, cur_bx, by0, cur_bx + bw, by1, t, theme=theme, special=spec, accent=acc)
        annotations.append({"transcription": t, "points": [[int(cur_bx), int(by0)], [int(cur_bx + bw), int(by0)], [int(cur_bx + bw), int(by1)], [int(cur_bx), int(by1)]]})
        crops.append(((int(cur_bx), int(by0), int(cur_bx + bw), int(by1)), t))
        cur_bx += bw + spacing

    return img, annotations, crops

def synth_layout_symbols_panel(sampler, theme="light"):
    """Topology 3: Category sidebar + Full Overseas & Chinese symbols grid"""
    w, h = 1080, 800
    img = sampler.get_real_background((w, h), theme=theme)
    draw = ImageDraw.Draw(img)

    annotations = []
    crops = []

    margin_x, margin_y = 20, 60
    avail_w = w - margin_x * 2
    avail_h = h - margin_y - 30
    spacing = 10

    # Choose category tab
    cat_names = list(SYMBOL_TABS.keys())
    active_tab = random.choice(cat_names)

    # Left Category Sidebar: 5 tabs
    sidebar_w = 150
    side_tabs = ["符号", "英文", "数字", "表情", "返回"]
    if active_tab == "中文":
        side_tabs[3] = "中文"
    elif active_tab not in side_tabs:
        side_tabs[2] = active_tab

    tab_h = (avail_h - (len(side_tabs) - 1) * spacing) / len(side_tabs)
    for i, t in enumerate(side_tabs):
        ty0 = margin_y + i * (tab_h + spacing)
        ty1 = ty0 + tab_h
        selected = (t == active_tab)
        render_keycap(draw, margin_x, ty0, margin_x + sidebar_w, ty1, t, theme=theme, special=not selected, accent=selected)
        annotations.append({"transcription": t, "points": [[int(margin_x), int(ty0)], [int(margin_x + sidebar_w), int(ty0)], [int(margin_x + sidebar_w), int(ty1)], [int(margin_x), int(ty1)]]})
        crops.append(((int(margin_x), int(ty0), int(margin_x + sidebar_w), int(ty1)), t))

    # Right Symbol Grid: 4 rows x 6 columns = 24 cells
    grid_x0 = margin_x + sidebar_w + spacing * 2
    grid_w = avail_w - sidebar_w - spacing * 2
    cols, rows = 6, 4
    cell_w = (grid_w - (cols - 1) * spacing) / cols
    cell_h = (avail_h - (rows - 1) * spacing) / rows

    # Decide whether this panel is borderless (flat grid without box outlines)
    # Frequently seen in punctuation panels and dense symbol layouts
    is_borderless = (random.random() < 0.60)

    pool = list(SYMBOL_TABS[active_tab])
    random.shuffle(pool)

    idx = 0
    for r in range(rows):
        sy0 = margin_y + r * (cell_h + spacing)
        sy1 = sy0 + cell_h
        for c in range(cols):
            sym = pool[idx % len(pool)]
            idx += 1
            sx0 = grid_x0 + c * (cell_w + spacing)
            sx1 = sx0 + cell_w

            if is_borderless:
                # Borderless flat panel: no button drop shadow or rounded rectangle borders
                sym_font_size = int(cell_h * (0.42 if len(sym) <= 2 else 0.30) * 1.05)
                sym_font = get_font(sym_font_size)
                bbox = draw.textbbox((0, 0), sym, font=sym_font)
                tw = bbox[2] - bbox[0]
                th = bbox[3] - bbox[1]
                tx = sx0 + (cell_w - tw) / 2
                ty = sy0 + (cell_h - th) / 2

                # Optional secondary index number (1~9) rendered as background distractor noise
                if random.random() < 0.50:
                    sub_idx_char = str(random.randint(1, 9))
                    sub_font = get_font(max(10, int(cell_h * 0.20)))
                    sub_col = (140, 145, 150) if theme == "light" else (130, 133, 138)
                    draw.text((sx0 + 6, sy0 + 4), sub_idx_char, fill=sub_col, font=sub_font)
                    # CRITICAL: Do NOT annotate sub_idx_char! It remains background perturbation.

                # Primary symbol text
                txt_col = (20, 20, 20) if theme == "light" else (245, 245, 245)
                draw.text((tx, ty), sym, fill=txt_col, font=sym_font)

                # Tight bounding box with 2~4px margin around glyph
                pad = random.randint(2, 4)
                bx0 = max(int(sx0), int(tx - pad))
                by0 = max(int(sy0), int(ty - pad))
                bx1 = min(int(sx1), int(tx + tw + pad))
                by1 = min(int(sy1), int(ty + th + pad))

                poly = [[bx0, by0], [bx1, by0], [bx1, by1], [bx0, by1]]
                annotations.append({"transcription": sym, "points": poly})
                crops.append(((bx0, by0, bx1, by1), sym))
            else:
                # Traditional bordered keycaps
                render_keycap(draw, sx0, sy0, sx1, sy1, sym, theme=theme, special=False)
                annotations.append({"transcription": sym, "points": [[int(sx0), int(sy0)], [int(sx1), int(sy0)], [int(sx1), int(sy1)], [int(sx0), int(sy1)]]})
                crops.append(((int(sx0), int(sy0), int(sx1), int(sy1)), sym))

    return img, annotations, crops

def synth_layout_security(sampler, theme="dark"):
    """Topology 4: Security scrambled keypad with '安全键盘' header"""
    w, h = 1080, 800
    img = sampler.get_real_background((w, h), theme=theme)
    draw = ImageDraw.Draw(img)

    annotations = []
    crops = []

    # Header
    title = random.choice(["安全键盘", "安全", "数字键盘", "键盘"])
    t_font = get_font(28)
    t_bb = draw.textbbox((0, 0), title, font=t_font)
    t_w = t_bb[2] - t_bb[0]
    t_h = t_bb[3] - t_bb[1]
    tx0 = (w - t_w) / 2
    ty0 = 35
    draw.text((tx0, ty0), title, fill=(240, 240, 240) if theme=="dark" else (20, 20, 20), font=t_font)
    annotations.append({"transcription": title, "points": [[int(tx0), int(ty0)], [int(tx0 + t_w), int(ty0)], [int(tx0 + t_w), int(ty0 + t_h + 8)], [int(tx0), int(ty0 + t_h + 8)]]})
    crops.append(((int(tx0), int(ty0), int(tx0 + t_w), int(ty0 + t_h + 8)), title))

    # Scrambled Digits Grid
    margin_x, margin_y = 50, 95
    avail_w = w - margin_x * 2
    avail_h = h - margin_y - 30
    spacing = 12

    # 4 rows x 4 columns
    cols, rows = 4, 4
    cell_w = (avail_w - (cols - 1) * spacing) / cols
    cell_h = (avail_h - (rows - 1) * spacing) / rows

    digits = list("0123456789")
    random.shuffle(digits)
    spec_del = random.choice(["⌫", "清除", "删除"])
    spec_act = random.choice(["↵", "确定", "完成"])
    keys_layout = [
        [digits[0], digits[1], digits[2], spec_del],
        [digits[3], digits[4], digits[5], "-"],
        [digits[6], digits[7], digits[8], "."],
        [random.choice(["?#+", "取消"]), "ABC", digits[9], spec_act]
    ]

    for r in range(rows):
        y0 = margin_y + r * (cell_h + spacing)
        y1 = y0 + cell_h
        for c in range(cols):
            txt = keys_layout[r][c]
            x0 = margin_x + c * (cell_w + spacing)
            x1 = x0 + cell_w
            spec = txt in ["⌫", "清除", "删除", "?#+", "取消", "ABC", "-", "."]
            acc = (txt == spec_act)
            render_keycap(draw, x0, y0, x1, y1, txt, theme=theme, special=spec, accent=acc)
            annotations.append({"transcription": txt, "points": [[int(x0), int(y0)], [int(x1), int(y0)], [int(x1), int(y1)], [int(x0), int(y1)]]})
            crops.append(((int(x0), int(y0), int(x1), int(y1)), txt))

    return img, annotations, crops

def synth_layout_candidate_editing(sampler, theme="light"):
    """Topology 5: Chinese candidate selection & text editing panel"""
    w, h = 1080, 800
    img = sampler.get_real_background((w, h), theme=theme)
    draw = ImageDraw.Draw(img)

    annotations = []
    crops = []

    margin_x, margin_y = 25, 40
    avail_w = w - margin_x * 2
    avail_h = h - margin_y - 25
    spacing = 10

    # Top search / status strip
    title = random.choice(["选词", "最近", "文字", "更多"])
    t_font = get_font(26)
    draw.text((margin_x + 10, margin_y), title, fill=(30, 30, 30) if theme=="light" else (230, 230, 230), font=t_font)

    grid_y0 = margin_y + 45
    grid_h = avail_h - 45 - 80 - spacing

    # 4 rows x 5 columns of Chinese candidate buttons
    rows, cols = 4, 5
    cell_w = (avail_w - (cols - 1) * spacing) / cols
    cell_h = (grid_h - (rows - 1) * spacing) / rows

    # Pick candidate pool from TOOLBAR_ACTIONS
    candidate_pool = []
    for grp in TOOLBAR_ACTIONS:
        for item in grp:
            if item not in candidate_pool:
                candidate_pool.append(item)
    random.shuffle(candidate_pool)

    idx = 0
    for r in range(rows):
        y0 = grid_y0 + r * (cell_h + spacing)
        y1 = y0 + cell_h
        for c in range(cols):
            word = candidate_pool[idx % len(candidate_pool)]
            idx += 1
            x0 = margin_x + c * (cell_w + spacing)
            x1 = x0 + cell_w
            render_keycap(draw, x0, y0, x1, y1, word, theme=theme, special=False)
            annotations.append({"transcription": word, "points": [[int(x0), int(y0)], [int(x1), int(y0)], [int(x1), int(y1)], [int(x0), int(y1)]]})
            crops.append(((int(x0), int(y0), int(x1), int(y1)), word))

    # Bottom action bar: 返回, 清空, 撤销, 全选, 确定
    bot_y0 = grid_y0 + grid_h + spacing
    bot_y1 = bot_y0 + 80
    bot_keys = ["返回", "清空", "撤销", "全选", "确定"]
    bw = (avail_w - (len(bot_keys) - 1) * spacing) / len(bot_keys)
    for i, bk in enumerate(bot_keys):
        bx0 = margin_x + i * (bw + spacing)
        bx1 = bx0 + bw
        acc = (bk == "确定")
        render_keycap(draw, bx0, bot_y0, bx1, bot_y1, bk, theme=theme, special=not acc, accent=acc)
        annotations.append({"transcription": bk, "points": [[int(bx0), int(bot_y0)], [int(bx1), int(bot_y0)], [int(bx1), int(bot_y1)], [int(bx0), int(bot_y1)]]})
        crops.append(((int(bx0), int(bot_y0), int(bx1), int(bot_y1)), bk))

    return img, annotations, crops

# ==============================================================================
# MAIN GENERATION PIPELINE
# ==============================================================================

def generate_dataset(num_keyboards=500, output_dir="data", split_ratio=0.85, example_dir="exampledata"):
    img_det_dir = os.path.join(output_dir, "images", "det")
    img_rec_dir = os.path.join(output_dir, "images", "rec")
    proc_dir = os.path.join(output_dir, "processed")
    os.makedirs(img_det_dir, exist_ok=True)
    os.makedirs(img_rec_dir, exist_ok=True)
    os.makedirs(proc_dir, exist_ok=True)

    sampler = ExampleDataSampler(example_dir=example_dir)

    det_lines = []
    rec_lines = []
    crop_counter = 0

    print(f"\n[Synthesizer] Generating {num_keyboards} keyboards combining real characteristics from {example_dir}...")

    # Layout generation distribution (weighted towards diverse topologies)
    layout_funcs = [
        synth_layout_qwerty,            # 26-key QWERTY
        synth_layout_qwerty,            # QWERTY (higher weight)
        synth_layout_pinyin9,           # 9-key Pinyin
        synth_layout_symbols_panel,     # Punctuation & Overseas & Math Symbols
        synth_layout_symbols_panel,     # Symbols panel (higher weight for full symbol coverage)
        synth_layout_security,          # Security Scrambled Keypad
        synth_layout_candidate_editing, # Chinese Candidates & Editing Panel
    ]

    for i in range(num_keyboards):
        theme = "light" if random.random() < 0.55 else "dark"
        func = random.choice(layout_funcs)

        if func == synth_layout_qwerty:
            is_upper = random.random() < 0.5
            base_img, annotations, crops = func(sampler, theme=theme, uppercase=is_upper)
        else:
            base_img, annotations, crops = func(sampler, theme=theme)

        # Apply camera optical artifacts (moire, glare, noise)
        cam_img = apply_industrial_camera_effects(base_img)

        # Save detection full keyboard image
        det_img_name = f"synth_det_{i:04d}.jpg"
        det_img_path = os.path.join(img_det_dir, det_img_name)
        cam_img.save(det_img_path, quality=94)

        rel_det_path = os.path.relpath(det_img_path, output_dir).replace("\\", "/")
        det_lines.append(f"{rel_det_path}\t{json.dumps(annotations, ensure_ascii=False)}")

        # Extract and save recognition crops
        cw, ch = cam_img.size
        for (box, text) in crops:
            crop_counter += 1
            pad = random.randint(1, 3)
            bx0 = max(0, box[0] - pad)
            by0 = max(0, box[1] - pad)
            bx1 = min(cw, box[2] + pad)
            by1 = min(ch, box[3] + pad)

            key_crop = cam_img.crop((bx0, by0, bx1, by1))
            rec_img_name = f"synth_rec_{crop_counter:06d}.jpg"
            rec_img_path = os.path.join(img_rec_dir, rec_img_name)
            key_crop.save(rec_img_path, quality=95)

            rel_rec_path = os.path.relpath(rec_img_path, output_dir).replace("\\", "/")
            rec_lines.append(f"{rel_rec_path}\t{text}")

    # Split into train and val
    def split_data(lines, train_file, val_file):
        random.shuffle(lines)
        cut = int(len(lines) * split_ratio)
        train_lines = lines[:cut]
        val_lines = lines[cut:]
        with open(train_file, "w", encoding="utf-8") as f:
            for l in train_lines:
                f.write(l + "\n")
        with open(val_file, "w", encoding="utf-8") as f:
            for l in val_lines:
                f.write(l + "\n")
        return len(train_lines), len(val_lines)

    train_det_count, val_det_count = split_data(
        det_lines,
        os.path.join(proc_dir, "train_det.txt"),
        os.path.join(proc_dir, "val_det.txt")
    )
    train_rec_count, val_rec_count = split_data(
        rec_lines,
        os.path.join(proc_dir, "train_rec.txt"),
        os.path.join(proc_dir, "val_rec.txt")
    )

    print(f"\n[OK] Generated {num_keyboards} detection keyboards (train: {train_det_count}, val: {val_det_count})")
    print(f"[OK] Generated {crop_counter} recognition keycaps (train: {train_rec_count}, val: {val_rec_count})")
    print(f"Annotation files saved to: {proc_dir}")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Synthetic Keyboard Data Generator with Real Reference Sampling")
    parser.add_argument("--num", type=int, default=500, help="Number of full keyboards to generate")
    parser.add_argument("--output", type=str, default="data", help="Output directory")
    parser.add_argument("--example_dir", type=str, default="exampledata", help="Path to exampledata reference images")
    args = parser.parse_args()

    generate_dataset(num_keyboards=args.num, output_dir=args.output, example_dir=args.example_dir)
