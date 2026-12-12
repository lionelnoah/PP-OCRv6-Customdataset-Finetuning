#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Generate Pure Prediction Visualizations for Keyboard OCR.
Only annotates model predictions (detection boxes, center click points, recognized text labels)
without any Ground Truth comparison markings.
"""

import os
import sys
import glob
import time
import argparse
import cv2
import numpy as np
import openvino as ov
from PIL import Image, ImageDraw, ImageFont

project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from ppocr.postprocess.db_postprocess import DBPostProcess
from tools.infer_openvino import (
    load_and_validate_rec_dictionary,
    _compute_keyboard_geometry,
    _compute_box_row_baselines,
    get_rotate_crop_image,
    calibrate_flat_and_dot_symbol,
    merge_split_zhongying_boxes,
    normalize_keycap_boxes,
    filter_keycap_superscripts_and_noise,
)


def load_dict(dict_path):
    chars = []
    with open(dict_path, "r", encoding="utf-8") as f:
        for line in f:
            c = line.strip("\r\n")
            if c:
                chars.append(c)
    chars.append(" ")
    return chars


def preprocess_rec(img_crop, target_shape=(3, 48, 80)):
    c, th, tw = target_shape
    cr_h, cr_w = img_crop.shape[:2]
    ratio = cr_w / float(cr_h)
    resized_w = int(th * ratio)
    if resized_w > tw:
        resized_w = tw
    resized_img = cv2.resize(img_crop, (resized_w, th))
    resized_img = resized_img.astype(np.float32) / 255.0
    resized_img -= 0.5
    resized_img /= 0.5
    padded_img = np.zeros((th, tw, c), dtype=np.float32)
    padded_img[:, :resized_w, :] = resized_img
    transposed = np.transpose(padded_img, (2, 0, 1))
    return np.expand_dims(transposed, axis=0)


PUNCT_PEAK_WHITELIST = set(".,。，、:;'\"‘’“”-—_…·()")


def decode_ctc(preds, chars, min_peak_prob=0.35):
    preds_idx = preds.argmax(axis=2)
    preds_prob = preds.max(axis=2)
    text = ""
    conf_list = []
    last_idx = -1
    for t in range(len(preds_idx[0])):
        idx = preds_idx[0][t]
        prob = preds_prob[0][t]
        if idx > 0 and idx != last_idx and (idx - 1) < len(chars):
            text += chars[idx - 1]
            conf_list.append(prob)
        last_idx = idx

    # Punctuation-whitelist CTC non-blank peak recovery:
    # Only recover tiny punctuation characters whose small pixel area causes greedy CTC blank collapse.
    if not text.strip():
        non_blank_probs = preds[0, :, 1:]
        max_t, max_c = np.unravel_index(non_blank_probs.argmax(), non_blank_probs.shape)
        peak_prob = float(non_blank_probs[max_t, max_c])
        if peak_prob >= min_peak_prob and max_c < len(chars):
            cand = chars[max_c]
            if cand in PUNCT_PEAK_WHITELIST:
                text = cand
                conf_list = [peak_prob]

    conf = float(np.mean(conf_list)) if conf_list else 0.0
    return text.strip(), conf


def draw_pure_predictions(image_cv, preds, font_path, out_path):
    """
    Renders pure model predictions onto the image.
    - Detection Box: Crisp Bright Green
    - Center Point: Red Dot with White Border
    - Text Label: Dark Green pill tag with crisp White Text
    - Multi-font fallback: Segoe UI Symbol for ⌫, ↵, ⇧, ␣, ✕; Microsoft YaHei for standard text
    """
    img_rgb = cv2.cvtColor(image_cv, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(img_rgb)
    draw = ImageDraw.Draw(pil_img, "RGBA")

    try:
        font_msyh = ImageFont.truetype("C:/Windows/Fonts/msyh.ttc", 15)
    except Exception:
        font_msyh = ImageFont.load_default()

    try:
        font_symbol = ImageFont.truetype("C:/Windows/Fonts/seguisym.ttf", 15)
    except Exception:
        font_symbol = font_msyh

    special_syms = set("⌫↵⇧␣✕")

    def measure_text(text):
        tw = 0
        th = 0
        for ch in text:
            f = font_symbol if ch in special_syms else font_msyh
            bbox = f.getbbox(ch)
            cw = (bbox[2] - bbox[0]) if bbox else 10
            ch_h = (bbox[3] - bbox[1]) if bbox else 16
            tw += max(cw, 8) + 1
            if ch_h > th:
                th = ch_h
        return max(tw, 10), max(th, 14)

    def draw_text_clean(draw_obj, pos, text, box_h=14, fill_color=(255, 255, 255, 255)):
        x, y = pos
        cur_x = x
        for ch in text:
            f = font_symbol if ch in special_syms else font_msyh
            bbox = f.getbbox(ch)
            if bbox:
                cw = bbox[2] - bbox[0]
                ch_h = bbox[3] - bbox[1]
                draw_x = cur_x - bbox[0]
                off_y = max(0, box_h - ch_h - 2) if ch in {"_", "␣", ",", "，", ".", "。"} else max(0, (box_h - ch_h) // 2)
                draw_y = y - bbox[1] + off_y
            else:
                cw = 10
                draw_x, draw_y = cur_x, y
            draw_obj.text((draw_x, draw_y), ch, font=f, fill=fill_color)
            cur_x += max(cw, 8) + 1

    box_color = (0, 230, 80, 255)       # Bright Green
    tag_bg = (10, 100, 45, 230)         # Dark Green Pill Tag
    text_color = (255, 255, 255, 255)   # White
    dot_color = (255, 20, 20, 255)      # Red Center
    dot_outline = (255, 255, 255, 255)  # White Outline

    for pred in preds:
        pts = [tuple(p) for p in pred["points"]]
        pts_line = pts + [pts[0]]

        # 1. Draw detection bounding box
        draw.line(pts_line, fill=box_color, width=2)

        # 2. Draw click target center dot
        cx, cy = pred["center"]
        r = 3
        draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=dot_color, outline=dot_outline)

        # 3. Draw text label
        txt = pred.get("text", "").strip()
        if not txt:
            continue

        min_x = min(p[0] for p in pred["points"])
        min_y = min(p[1] for p in pred["points"])

        tw, th = measure_text(txt)

        # Put tag above the box; if too close to top edge, place inside the box
        tag_x = max(2, min_x)
        tag_y = min_y - th - 5
        if tag_y < 2:
            tag_y = min_y + 2

        pad_x = 3
        pad_y = 2
        draw.rectangle(
            [tag_x - pad_x, tag_y - pad_y, tag_x + tw + pad_x, tag_y + th + pad_y],
            fill=tag_bg,
            outline=box_color,
            width=1,
        )
        draw_text_clean(draw, (tag_x, tag_y), txt, box_h=th, fill_color=text_color)

    # Save image
    out_bgr = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
    cv2.imwrite(out_path, out_bgr)


def main():
    parser = argparse.ArgumentParser(description="Generate pure prediction visualizations for keyboard OCR")
    parser.add_argument("--det-xml", type=str, default="output/inference_v2/det/det_openvino.xml", help="Path to detection OpenVINO XML")
    parser.add_argument("--rec-xml", type=str, default="output/inference_v2/rec/rec_openvino.xml", help="Path to recognition OpenVINO XML")
    parser.add_argument("--dict-path", type=str, default=None, help="Dictionary path (defaults to auto-verified configs/rec/keyboard_dict.txt or co-located dict)")
    parser.add_argument("--input-dir", type=str, default="exampledata", help="Input directory containing keyboard images")
    parser.add_argument("--out-dir", type=str, default="output/evaluation_results_v2/vis_preds_only", help="Output directory for pure prediction visualizations")
    args = parser.parse_args()

    dict_path = args.dict_path
    det_xml = args.det_xml
    rec_xml = args.rec_xml
    input_dir = args.input_dir
    out_vis_dir = args.out_dir

    os.makedirs(out_vis_dir, exist_ok=True)

    font_candidates = [
        "C:/Windows/Fonts/msyh.ttc",
        "C:/Windows/Fonts/simhei.ttf",
        "C:/Windows/Fonts/seguiemj.ttf",
    ]
    font_path = "C:/Windows/Fonts/msyh.ttc"
    for fp in font_candidates:
        if os.path.exists(fp):
            font_path = fp
            break

    core = ov.Core()
    det_compiled = core.compile_model(core.read_model(det_xml), "CPU")
    det_inp_shape = det_compiled.input(0).partial_shape
    det_target_h = det_inp_shape[2].get_length() if det_inp_shape[2].is_static else 800
    det_target_w = det_inp_shape[3].get_length() if det_inp_shape[3].is_static else 800

    rec_model_ov = core.read_model(rec_xml)
    rec_inp_pshape = rec_model_ov.input(0).partial_shape
    rec_target_w = rec_inp_pshape[3].get_length() if rec_inp_pshape[3].is_static else 160
    try:
        rec_model_ov.reshape({0: ov.PartialShape([-1, 3, 48, rec_target_w])})
    except Exception:
        pass
    rec_compiled = core.compile_model(rec_model_ov, "CPU")
    rec_output_layer = rec_compiled.output(0)

    dict_chars, resolved_dict_path = load_and_validate_rec_dictionary(
        rec_model_path=rec_xml,
        compiled_rec=rec_compiled,
        dict_path=dict_path,
        strict_explicit=(dict_path is not None),
    )

    print("=" * 70)
    print("   GENERATING PURE PREDICTION VISUALIZATIONS (DETECTION + RECOGNITION)")
    print("=" * 70)
    print(f"Detection Model   : {det_xml}")
    print(f"Recognition Model : {rec_xml}")
    print(f"Dictionary Path   : {resolved_dict_path} ({len(dict_chars) - 1} chars, C={len(dict_chars) + 1})")
    print(f"Input Directory   : {input_dir}")
    print(f"Output Directory  : {out_vis_dir}")
    print(f"Font Used         : {font_path}")
    print("=" * 70)

    post_db = DBPostProcess(thresh=0.30, box_thresh=0.45, unclip_ratio=1.15)

    # Gather images in natural numerical order
    cand_files = [
        os.path.join(input_dir, f)
        for f in os.listdir(input_dir)
        if f.lower().endswith((".png", ".jpg", ".jpeg", ".bmp")) and not f.startswith("synth_")
    ]
    image_paths = sorted(
        cand_files,
        key=lambda x: (0, int(os.path.splitext(os.path.basename(x))[0])) if os.path.splitext(os.path.basename(x))[0].isdigit() else (1, x),
    )

    print(f"\nFound {len(image_paths)} images to process.\n")

    for idx, im_path in enumerate(image_paths, 1):
        filename = os.path.basename(im_path)
        im = cv2.imread(im_path)
        if im is None:
            continue

        h, w = im.shape[:2]
        t0 = time.time()

        # 1. Detection
        target_h, target_w = det_target_h, det_target_w
        resized = cv2.resize(im, (target_w, target_h)).astype(np.float32) / 255.0
        resized -= np.array([0.485, 0.456, 0.406])
        resized /= np.array([0.229, 0.224, 0.225])
        det_inp = np.expand_dims(np.transpose(resized, (2, 0, 1)), 0)

        det_out = det_compiled([det_inp])[det_compiled.output(0)]
        boxes = post_db({"maps": det_out}, shape_list=[(h, w, target_h / h, target_w / w)])[0]["points"]
        row_metas = _compute_box_row_baselines(boxes)

        def _rec_fn(crop_img):
            b_inp = preprocess_rec(crop_img, target_shape=(3, 48, rec_target_w))
            r_out = rec_compiled([b_inp])[rec_output_layer]
            return decode_ctc(r_out, dict_chars)

        # 2. Recognition
        preds = []
        for idx_b, box in enumerate(boxes):
            pts = np.array(box, dtype=np.int32)
            cx = int((pts[:, 0].min() + pts[:, 0].max()) / 2)
            cy = int((pts[:, 1].min() + pts[:, 1].max()) / 2)
            rmeta = row_metas[idx_b] if idx_b < len(row_metas) else None

            crop = get_rotate_crop_image(im, box, row_meta=rmeta)
            if crop.size == 0 or crop.shape[0] < 2 or crop.shape[1] < 2:
                continue

            text, conf = _rec_fn(crop)
            text, conf = calibrate_flat_and_dot_symbol(
                text, conf, im, pts, rmeta, rec_predict_fn=_rec_fn
            )

            preds.append({
                "points": [p.tolist() for p in pts],
                "center": (cx, cy),
                "text": text,
                "confidence": round(conf, 4)
            })

        preds = merge_split_zhongying_boxes(preds)
        preds = filter_keycap_superscripts_and_noise(preds)

        latency = (time.time() - t0) * 1000
        out_vis_path = os.path.join(out_vis_dir, filename)
        draw_pure_predictions(im, preds, font_path, out_vis_path)

        print(f"[{idx:2d}/{len(image_paths)}] Processed {filename:10s} -> {len(preds):2d} keys detected & recognized in {latency:5.1f} ms")

    print("\n" + "=" * 70)
    print(f"[SUCCESS] All pure prediction visualizations saved to:")
    print(f"          {os.path.abspath(out_vis_dir)}")
    print("=" * 70)


if __name__ == "__main__":
    main()
    sys.stdout.flush()
    os._exit(0)
