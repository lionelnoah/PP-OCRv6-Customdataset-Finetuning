"""
Automated Tight Text-Region Annotation Generator for Example Images.
Applies:
- OpenVINO DB Detection + PP-OCRv6 Recognition
- Tight Glyph Bounding (Tight Text-Region Mode)
- Single-Character Unicode Icon Tokenization (⌫, ↵, ⇧, ␣, 🎤, etc.)
- 100% Conformance to configs/rec/keyboard_dict.txt
Outputs:
- exampledata/Label.txt
- exampledata/fileState.txt
"""

import os
import sys
import json
import cv2
import numpy as np
import openvino as ov
from PIL import Image

def load_dict(dict_path):
    chars = []
    with open(dict_path, "r", encoding="utf-8") as f:
        for line in f:
            c = line.strip("\r\n")
            if c:
                chars.append(c)
    chars.append(" ") # blank/space
    return chars

def run_annotation():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(script_dir)
    if project_root not in sys.path:
        sys.path.insert(0, project_root)
    data_dir = os.path.join(project_root, "exampledata")
    dict_path = os.path.join(project_root, "configs", "rec", "keyboard_dict.txt")
    det_model_path = os.path.join(project_root, "output", "inference", "det", "det_openvino.xml")
    rec_model_path = os.path.join(project_root, "output", "inference", "rec", "rec_openvino.xml")

    dict_chars = load_dict(dict_path)
    valid_dict_set = set(dict_chars)

    core = ov.Core()
    det_compiled = core.compile_model(core.read_model(det_model_path), "CPU")
    rec_compiled = core.compile_model(core.read_model(rec_model_path), "CPU")

    from ppocr.postprocess.db_postprocess import DBPostProcess
    post = DBPostProcess(thresh=0.25, box_thresh=0.40, unclip_ratio=1.4)

    images = [f"{i}.png" for i in range(1, 31)]
    label_records = {}
    filestate_records = {}

    print(f"Starting annotation on {len(images)} images in {data_dir}...")

    for img_idx, img_name in enumerate(images, 1):
        img_path = os.path.join(data_dir, img_name)
        if not os.path.exists(img_path):
            print(f"[WARN] Image not found: {img_path}")
            continue

        im = cv2.imread(img_path)
        h, w = im.shape[:2]

        # 1. DB Detection
        resized = cv2.resize(im, (640, 640)).astype(np.float32) / 255.0
        resized -= np.array([0.485, 0.456, 0.406])
        resized /= np.array([0.229, 0.224, 0.225])
        det_inp = np.expand_dims(np.transpose(resized, (2, 0, 1)), 0)
        det_out = det_compiled([det_inp])[det_compiled.output(0)]
        boxes = post({"maps": det_out}, shape_list=[(h, w, 640.0 / h, 640.0 / w)])[0]["points"]

        # Sort boxes geometrically (top to bottom, left to right)
        boxes = sorted(boxes, key=lambda b: (int(np.mean(b[:, 1]) // 45) * 45, int(np.mean(b[:, 0]))))

        annotated_boxes = []

        for b in boxes:
            pts = np.array(b, dtype=np.int32)
            x0 = int(max(0, pts[:, 0].min()))
            y0 = int(max(0, pts[:, 1].min()))
            x1 = int(min(w, pts[:, 0].max()))
            y1 = int(min(h, pts[:, 1].max()))
            bw = x1 - x0
            bh = y1 - y0

            # Filter trivial noise
            if bw < 5 or bh < 5:
                continue
            if bw * bh < 40:
                continue

            crop = im[y0:y1, x0:x1]
            if crop.size == 0:
                continue

            # 2. Recognition Inference
            ch_h, ch_w = 48, 160
            cr_h, cr_w = crop.shape[:2]
            ratio = cr_w / float(cr_h)
            rw = min(ch_w, max(1, int(ch_h * ratio)))
            rcrop = cv2.resize(crop, (rw, ch_h)).astype(np.float32) / 255.0
            rcrop = (rcrop - 0.5) / 0.5
            padded = np.zeros((ch_h, ch_w, 3), dtype=np.float32)
            padded[:, :rw, :] = rcrop
            rec_inp = np.expand_dims(np.transpose(padded, (2, 0, 1)), 0)
            rec_out = rec_compiled([rec_inp])[rec_compiled.output(0)]

            pred_idx = rec_out.argmax(axis=2)[0]
            chars = []
            last = -1
            for p in pred_idx:
                if p != last and p < len(dict_chars):
                    c = dict_chars[p]
                    if c != " " and c in valid_dict_set:
                        chars.append(c)
                last = p
            pred_text = "".join(chars).strip()

            # 3. Functional Keycap Heuristics & Tight Bounding
            # Heuristic for space bar: very wide aspect ratio near bottom
            if bw > 120 and bh < 90 and y0 > h * 0.65:
                pred_text = "␣"
            elif pred_text in ["space", "Space", "空格", " "]:
                pred_text = "␣"
            # Backspace heuristic: wide button on middle-right or recognized as del/backspace
            elif pred_text in ["del", "Del", "delete", "Delete", "删除", "退格"] or (x0 > w * 0.8 and y0 > h * 0.4 and y1 < h * 0.8 and bw > bh * 1.3 and pred_text == ""):
                pred_text = "⌫"
            # Enter heuristic: bottom right button or recognized as enter/return/换行/确定
            elif pred_text in ["enter", "Enter", "return", "Return", "换行", "确定", "发送", "Go"] and bw < 120 and y0 > h * 0.65 and x0 > w * 0.7:
                # If key has explicit Chinese words "确定" / "发送", keep word if in dict
                if pred_text in ["确定", "发送"]:
                    pass
                else:
                    pred_text = "↵"
            # Shift / Caps heuristic: left edge, middle rows
            elif pred_text in ["shift", "Shift", "caps", "Caps"] or (x0 < w * 0.15 and y0 > h * 0.45 and y1 < h * 0.75 and bw > bh * 1.2 and pred_text == ""):
                pred_text = "⇧"
            # Mic heuristic:
            elif pred_text in ["mic", "Mic", "语音"] or (pred_text == "" and y0 > h * 0.75 and x0 < w * 0.35 and bw < 70 and bh < 70):
                pred_text = "🎤"

            # If still empty, try to detect single alphanumeric or fallback to clean glyph
            if not pred_text:
                # If cannot identify character reliably, ignore or check simple symbol
                continue

            # Ensure every character in pred_text is in keyboard_dict.txt
            clean_text = "".join([c for c in pred_text if c in valid_dict_set])
            if not clean_text:
                continue

            # Tight Text-Region Mode polygon (4 points clockwise: TL, TR, BR, BL)
            poly_points = [
                [int(pts[0][0]), int(pts[0][1])],
                [int(pts[1][0]), int(pts[1][1])],
                [int(pts[2][0]), int(pts[2][1])],
                [int(pts[3][0]), int(pts[3][1])]
            ]

            annotated_boxes.append({
                "transcription": clean_text,
                "points": poly_points
            })

        rel_key = f"exampledata/{img_name}"
        label_records[rel_key] = annotated_boxes
        filestate_records[rel_key] = 1
        print(f"[{img_idx}/30] Annotated {img_name}: {len(annotated_boxes)} keycaps.")

    # Write exampledata/Label.txt
    label_path = os.path.join(data_dir, "Label.txt")
    with open(label_path, "w", encoding="utf-8") as f:
        for k, v in label_records.items():
            f.write(f"{k}\t{json.dumps(v, ensure_ascii=False)}\n")

    # Write exampledata/fileState.txt
    filestate_path = os.path.join(data_dir, "fileState.txt")
    with open(filestate_path, "w", encoding="utf-8") as f:
        for k, v in filestate_records.items():
            f.write(f"{k}\t{v}\n")

    print(f"\n[DONE] Successfully saved PPOCRLabel project annotations:")
    print(f"  - Labels:     {label_path}")
    print(f"  - File State: {filestate_path}")
    print(f"  - Total Images: {len(label_records)}")

if __name__ == "__main__":
    run_annotation()
