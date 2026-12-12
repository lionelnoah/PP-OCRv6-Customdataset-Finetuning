"""
Comprehensive Evaluation & Visualization Pipeline for Keyboard OCR Models.
Evaluates fine-tuned DBNet detection + PP-OCRv6 recognition on all 30 annotated keyboard images.
Calculates Detection (Precision/Recall/Hmean), Recognition (Acc/EditDistance), and End-to-End Key Accuracy.
Generates full visual inspection images with Chinese/Unicode key labels and click targets.
"""

import os
import sys
import glob
import json
import time
import argparse
import cv2
import numpy as np
import openvino as ov
from PIL import Image, ImageDraw, ImageFont
from shapely.geometry import Polygon

# Ensure project root is in sys.path
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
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

def calculate_iou(box1, box2):
    try:
        p1 = Polygon(box1)
        p2 = Polygon(box2)
        if not p1.is_valid or not p2.is_valid:
            return 0.0
        inter = p1.intersection(p2).area
        union = p1.union(p2).area
        return inter / union if union > 0 else 0.0
    except Exception:
        return 0.0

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

def decode_ctc_batch(preds, chars, min_peak_prob=0.35):
    preds_idx = preds.argmax(axis=2)
    preds_prob = preds.max(axis=2)
    out = []
    for b in range(len(preds_idx)):
        text = ""
        conf_list = []
        last_idx = -1
        for t in range(len(preds_idx[b])):
            idx = int(preds_idx[b][t])
            prob = float(preds_prob[b][t])
            if idx > 0 and idx != last_idx and (idx - 1) < len(chars):
                text += chars[idx - 1]
                conf_list.append(prob)
            last_idx = idx

        if not text.strip():
            non_blank_probs = preds[b, :, 1:]
            max_t, max_c = np.unravel_index(non_blank_probs.argmax(), non_blank_probs.shape)
            peak_prob = float(non_blank_probs[max_t, max_c])
            if peak_prob >= min_peak_prob and max_c < len(chars) and chars[max_c] in PUNCT_PEAK_WHITELIST:
                text = chars[max_c]
                conf_list = [peak_prob]

        conf = float(np.mean(conf_list)) if conf_list else 0.0
        out.append((text.strip(), conf))
    return out


def decode_ctc(preds, chars, min_peak_prob=0.35):
    return decode_ctc_batch(preds, chars, min_peak_prob=min_peak_prob)[0]


def draw_visual_result(image_cv, preds, font_path, out_path):
    """
    Renders pure blind model predictions onto the image WITHOUT any Ground Truth annotations.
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

        # 2. Draw center click target
        cx, cy = pred["center"]
        r = 3
        draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=dot_color, outline=dot_outline)

        # 3. Draw text banner
        txt = pred.get("text", "").strip()
        if not txt:
            continue

        min_x = min(p[0] for p in pred["points"])
        min_y = min(p[1] for p in pred["points"])

        tw, th = measure_text(txt)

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

    out_bgr = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
    cv2.imwrite(out_path, out_bgr)

def main():
    parser = argparse.ArgumentParser(description="Evaluate and visualize keyboard OCR models")
    parser.add_argument("--det-xml", type=str, default="output/inference_v2/det/det_openvino.xml", help="Path to detection OpenVINO XML")
    parser.add_argument("--rec-xml", type=str, default="output/inference_v2/rec/rec_openvino.xml", help="Path to recognition OpenVINO XML")
    parser.add_argument("--out-dir", type=str, default="output/evaluation_results_v2", help="Output directory for evaluation reports and visualizations")
    parser.add_argument("--dict-path", type=str, default=None, help="Character dictionary path (defaults to auto-verified configs/rec/keyboard_dict.txt or co-located dict)")
    parser.add_argument("--label-path", type=str, default="exampledata/Label.txt", help="Ground truth annotation file")
    parser.add_argument("--img-dir", type=str, default="exampledata", help="Directory containing test images (blind inference)")
    args = parser.parse_args()

    dict_path = args.dict_path
    label_path = args.label_path
    img_dir = args.img_dir
    det_xml = args.det_xml
    rec_xml = args.rec_xml
    out_report_dir = args.out_dir
    out_vis_dir = os.path.join(out_report_dir, "vis")

    os.makedirs(out_vis_dir, exist_ok=True)
    os.makedirs(out_report_dir, exist_ok=True)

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
    print("      KEYBOARD OCR END-TO-END MODEL EVALUATION & VISUALIZATION")
    print("=" * 70)
    print(f"Detection Model   : {det_xml}")
    print(f"Recognition Model : {rec_xml}")
    print(f"Dictionary Path   : {resolved_dict_path} ({len(dict_chars) - 1} chars, C={len(dict_chars) + 1})")
    print(f"Image Dir (Blind) : {img_dir}")
    print(f"Annotation Labels : {label_path} (loaded ONLY in Stage 2 verification)")
    print(f"Visualization Dir : {out_vis_dir}")
    print("=" * 70)

    post_db = DBPostProcess(thresh=0.30, box_thresh=0.45, unclip_ratio=1.15)

    # =========================================================================
    # STAGE 1: BLIND DETECTION, RECOGNITION, POST-PROCESSING & VISUAL DRAWING
    # (No ground-truth box annotations are read or used in this stage)
    # =========================================================================
    img_dir_abs = os.path.join(project_root, img_dir) if not os.path.exists(img_dir) else img_dir
    img_entries = []
    if os.path.isdir(img_dir_abs):
        cand_files = [
            f for f in os.listdir(img_dir_abs)
            if f.lower().endswith((".png", ".jpg", ".jpeg", ".bmp")) and not f.startswith("synth_")
        ]
        if cand_files:
            cand_files = sorted(
                cand_files,
                key=lambda x: (0, int(os.path.splitext(x)[0])) if os.path.splitext(x)[0].isdigit() else (1, x),
            )
            img_entries = [(f, os.path.join(img_dir_abs, f)) for f in cand_files]

    if not img_entries and os.path.exists(label_path):
        # Discover image filenames only (zero box/label inspection) when evaluating multi-dir holdout list
        with open(label_path, "r", encoding="utf-8") as lf:
            for l in lf:
                if not l.strip():
                    continue
                img_ref = l.strip().split("\t", 1)[0]
                bname = os.path.basename(img_ref)
                p_cand = img_ref if os.path.exists(img_ref) else os.path.join(img_dir_abs, bname)
                if not os.path.exists(p_cand):
                    p_cand = os.path.join(project_root, img_ref)
                img_entries.append((bname, p_cand))

    print(f"\n[Stage 1] Running blind detection, recognition & visualization on {len(img_entries)} unlabeled images...")

    blind_results = {}
    latencies = []
    det_latencies = []
    rec_latencies = []

    for img_idx, (vis_filename, im_path) in enumerate(img_entries, 1):
        im = cv2.imdecode(np.fromfile(im_path, dtype=np.uint8), cv2.IMREAD_COLOR) if os.path.exists(im_path) else None
        if im is None:
            print(f"[WARN] Cannot read image: {im_path}")
            continue

        h, w = im.shape[:2]

        t0 = time.time()
        # 1. Blind Detection
        target_h, target_w = det_target_h, det_target_w
        resized = cv2.resize(im, (target_w, target_h)).astype(np.float32) / 255.0
        resized -= np.array([0.485, 0.456, 0.406])
        resized /= np.array([0.229, 0.224, 0.225])
        det_inp = np.expand_dims(np.transpose(resized, (2, 0, 1)), 0)

        det_out = det_compiled([det_inp])[det_compiled.output(0)]
        boxes = post_db({"maps": det_out}, shape_list=[(h, w, target_h / h, target_w / w)])[0]["points"]
        row_metas = _compute_box_row_baselines(boxes)
        t_det = time.time()
        det_latency_ms = (t_det - t0) * 1000
        det_latencies.append(det_latency_ms)

        def _rec_fn(crop_img):
            b_inp = preprocess_rec(crop_img, target_shape=(3, 48, rec_target_w))
            r_out = rec_compiled([b_inp])[rec_output_layer]
            return decode_ctc(r_out, dict_chars)

        # 2. Blind Batched Recognition
        valid_items = []
        crop_blobs = []
        for idx_b, box in enumerate(boxes):
            pts = np.array(box, dtype=np.int32)
            cx = int((pts[:, 0].min() + pts[:, 0].max()) / 2)
            cy = int((pts[:, 1].min() + pts[:, 1].max()) / 2)
            rmeta = row_metas[idx_b] if idx_b < len(row_metas) else None

            crop = get_rotate_crop_image(im, box, row_meta=rmeta)
            if crop.size == 0 or crop.shape[0] < 2 or crop.shape[1] < 2:
                continue
            valid_items.append((pts, (cx, cy), rmeta))
            crop_blobs.append(preprocess_rec(crop, target_shape=(3, 48, rec_target_w))[0])

        preds = []
        if crop_blobs:
            batch_out = rec_compiled([np.stack(crop_blobs, axis=0)])[rec_output_layer]
            decoded_list = decode_ctc_batch(batch_out, dict_chars)
            for (pts, center_xy, rmeta), (text, conf) in zip(valid_items, decoded_list):
                text, conf = calibrate_flat_and_dot_symbol(
                    text, conf, im, pts, rmeta, rec_predict_fn=_rec_fn
                )
                preds.append({
                    "points": [p.tolist() for p in pts],
                    "center": center_xy,
                    "text": text,
                    "confidence": round(conf, 4)
                })

        # 3. Blind Post-Processing (Merge split '中英' + Suppress keycap superscripts & noise)
        preds = merge_split_zhongying_boxes(preds)
        preds = filter_keycap_superscripts_and_noise(preds)

        t_end = time.time()
        rec_latency_ms = (t_end - t_det) * 1000
        rec_latencies.append(rec_latency_ms)
        latency_ms = (t_end - t0) * 1000
        latencies.append(latency_ms)

        # 4. Blind Visualization Drawing (strictly without reading any GT labels)
        out_vis_path = os.path.join(out_vis_dir, vis_filename)
        draw_visual_result(im, preds, font_path, out_vis_path)

        blind_results[vis_filename] = {
            "preds": preds,
            "latency_ms": latency_ms,
        }

    # =========================================================================
    # STAGE 2: GROUND-TRUTH VERIFICATION & ACCURACY / FALSE-POSITIVE METRICS
    # (Now and only now do we read Label.txt to verify the blind predictions)
    # =========================================================================
    print(f"[Stage 2] Loading {label_path} for ground-truth accuracy & false-positive verification...\n")
    with open(label_path, "r", encoding="utf-8") as f:
        lines = [l.strip() for l in f if l.strip()]

    total_gt_valid = 0
    total_gt_ignore = 0
    total_preds = 0
    total_tp_det = 0
    total_fp_det = 0
    total_ign_match = 0
    total_fn_det = 0
    total_rec_correct = 0
    total_matched_pairs = 0

    per_image_results = []

    for img_idx, line in enumerate(lines, 1):
        img_name, anns_str = line.split("\t", 1)
        gt_anns = json.loads(anns_str)
        vis_filename = os.path.basename(img_name)

        if vis_filename not in blind_results:
            print(f"[WARN] No blind prediction found for {vis_filename}")
            continue

        preds = blind_results[vis_filename]["preds"]
        latency_ms = blind_results[vis_filename]["latency_ms"]

        gt_valid = [g for g in gt_anns if g["transcription"] != "###"]
        gt_ignore = [g for g in gt_anns if g["transcription"] == "###"]

        total_gt_valid += len(gt_valid)
        total_gt_ignore += len(gt_ignore)
        total_preds += len(preds)

        matched_gt_indices = set()
        matched_pred_indices = set()

        img_tp = 0
        img_ign_match = 0
        img_rec_correct = 0

        # Pairwise IoU matrix
        for p_idx, p in enumerate(preds):
            best_iou = 0.0
            best_gt_idx = -1
            best_is_ignore = False

            # Check valid GT
            for g_idx, g in enumerate(gt_valid):
                if g_idx in matched_gt_indices:
                    continue
                iou = calculate_iou(p["points"], g["points"])
                if iou > best_iou:
                    best_iou = iou
                    best_gt_idx = g_idx
                    best_is_ignore = False

            # Check ignore GT ("###")
            for ig_idx, ig in enumerate(gt_ignore):
                iou = calculate_iou(p["points"], ig["points"])
                if iou > best_iou:
                    best_iou = iou
                    best_gt_idx = ig_idx
                    best_is_ignore = True

            if best_iou >= 0.5:
                matched_pred_indices.add(p_idx)
                if best_is_ignore:
                    p["match_status"] = "IGNORE_MATCH"
                    img_ign_match += 1
                else:
                    matched_gt_indices.add(best_gt_idx)
                    gt_obj = gt_valid[best_gt_idx]
                    p["gt_text"] = gt_obj["transcription"]
                    img_tp += 1
                    total_matched_pairs += 1

                    gt_norm = gt_obj["transcription"].replace("％", "%")
                    pred_norm = p["text"].replace("％", "%")
                    if pred_norm == gt_norm:
                        p["match_status"] = "CORRECT"
                        img_rec_correct += 1
                        total_rec_correct += 1
                    else:
                        p["match_status"] = "MISMATCH"
            else:
                p["match_status"] = "FP"

        img_fp = len([p_idx for p_idx in range(len(preds)) if p_idx not in matched_pred_indices])
        img_fn = len(gt_valid) - len(matched_gt_indices)
        img_false_alarms = img_fp + img_ign_match

        total_tp_det += img_tp
        total_fp_det += img_fp
        total_ign_match += img_ign_match
        total_fn_det += img_fn

        rec_acc = (img_rec_correct / img_tp * 100) if img_tp > 0 else 0.0
        det_f1 = (2 * img_tp / (2 * img_tp + img_fp + img_fn) * 100) if (2 * img_tp + img_fp + img_fn) > 0 else 0.0
        strict_det_f1 = (2 * img_tp / (2 * img_tp + img_false_alarms + img_fn) * 100) if (2 * img_tp + img_false_alarms + img_fn) > 0 else 0.0
        e2e_acc = (img_rec_correct / len(gt_valid) * 100) if len(gt_valid) > 0 else 0.0

        per_image_results.append({
            "image": vis_filename,
            "gt_valid": len(gt_valid),
            "gt_ignore": len(gt_ignore),
            "detected": len(preds),
            "tp": img_tp,
            "fp": img_fp,
            "ignore_match": img_ign_match,
            "total_false_alarms": img_false_alarms,
            "fn": img_fn,
            "rec_correct": img_rec_correct,
            "det_f1": round(det_f1, 2),
            "strict_det_f1": round(strict_det_f1, 2),
            "rec_acc": round(rec_acc, 2),
            "e2e_acc": round(e2e_acc, 2),
            "latency_ms": round(latency_ms, 1)
        })

        print(f"[{img_idx:2d}/30] {vis_filename:10s} | GT: {len(gt_valid):2d} (Ign:{len(gt_ignore):2d}) | Det: {len(preds):2d} (TP:{img_tp:2d}, FP:{img_fp:2d}, IgnHit:{img_ign_match:2d}, FN:{img_fn:2d}) | Rec: {img_rec_correct:2d}/{img_tp:2d} ({rec_acc:5.1f}%) | {latency_ms:4.1f}ms")

    # Global Metrics Calculation
    total_false_alarms = total_fp_det + total_ign_match
    det_precision = (total_tp_det / (total_tp_det + total_fp_det) * 100) if (total_tp_det + total_fp_det) > 0 else 0.0
    strict_det_precision = (total_tp_det / (total_tp_det + total_false_alarms) * 100) if (total_tp_det + total_false_alarms) > 0 else 0.0
    false_alarm_rate = (total_false_alarms / total_preds * 100) if total_preds > 0 else 0.0
    det_recall = (total_tp_det / (total_tp_det + total_fn_det) * 100) if (total_tp_det + total_fn_det) > 0 else 0.0
    det_hmean = (2 * det_precision * det_recall / (det_precision + det_recall)) if (det_precision + det_recall) > 0 else 0.0
    strict_det_hmean = (2 * strict_det_precision * det_recall / (strict_det_precision + det_recall)) if (strict_det_precision + det_recall) > 0 else 0.0
    rec_acc = (total_rec_correct / total_matched_pairs * 100) if total_matched_pairs > 0 else 0.0
    e2e_acc = (total_rec_correct / total_gt_valid * 100) if total_gt_valid > 0 else 0.0
    avg_latency = float(np.mean(latencies))
    avg_det_latency = float(np.mean(det_latencies)) if det_latencies else 0.0
    avg_rec_latency = float(np.mean(rec_latencies)) if rec_latencies else 0.0
    avg_rec_per_key_ms = (float(np.sum(rec_latencies)) / total_preds) if total_preds > 0 else 0.0

    summary = {
        "total_images": len(lines),
        "total_gt_valid": total_gt_valid,
        "total_gt_ignore": total_gt_ignore,
        "total_detected_boxes": total_preds,
        "det_tp": total_tp_det,
        "det_fp": total_fp_det,
        "det_ignore_match": total_ign_match,
        "det_total_false_alarms": total_false_alarms,
        "det_fn": total_fn_det,
        "det_precision": round(det_precision, 2),
        "strict_det_precision": round(strict_det_precision, 2),
        "false_alarm_rate": round(false_alarm_rate, 2),
        "det_recall": round(det_recall, 2),
        "det_hmean": round(det_hmean, 2),
        "strict_det_hmean": round(strict_det_hmean, 2),
        "total_matched_pairs": total_matched_pairs,
        "total_rec_correct": total_rec_correct,
        "rec_accuracy": round(rec_acc, 2),
        "e2e_key_accuracy": round(e2e_acc, 2),
        "avg_latency_ms": round(avg_latency, 1),
        "avg_det_latency_ms": round(avg_det_latency, 1),
        "avg_rec_latency_ms": round(avg_rec_latency, 1),
        "avg_rec_per_key_ms": round(avg_rec_per_key_ms, 2),
        "per_image": per_image_results
    }

    report_json_path = os.path.join(out_report_dir, "eval_report.json")
    with open(report_json_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    summary_txt_path = os.path.join(out_report_dir, "summary.txt")
    with open(summary_txt_path, "w", encoding="utf-8") as f:
        f.write("======================================================================\n")
        f.write("               KEYBOARD OCR EVALUATION SUMMARY REPORT                 \n")
        f.write("======================================================================\n")
        f.write(f"Total Images Evaluated        : {len(lines)}\n")
        f.write(f"Total Valid Target Keys (GT)  : {total_gt_valid}\n")
        f.write(f"Total Ignored Sub-keys (###)  : {total_gt_ignore}\n")
        f.write(f"Total Detected Bounding Boxes : {total_preds}\n")
        f.write("----------------------------------------------------------------------\n")
        f.write("1. 按键检测与误检指标 (Detection & False-Positive Metrics - DBNet):\n")
        f.write(f"   - True Positives (TP)       : {total_tp_det}\n")
        f.write(f"   - Background False Pos (FP) : {total_fp_det}\n")
        f.write(f"   - Ignored '###' Hits        : {total_ign_match}\n")
        f.write(f"   - Total Non-Target Boxes    : {total_false_alarms} (FP + IGNORE_MATCH, {false_alarm_rate:.2f}% of detections)\n")
        f.write(f"   - Missed Keys (FN)          : {total_fn_det}\n")
        f.write(f"   - Standard Precision        : {det_precision:.2f}% (TP / [TP + FP])\n")
        f.write(f"   - Strict Precision          : {strict_det_precision:.2f}% (TP / [TP + FP + IGNORE_MATCH])\n")
        f.write(f"   - Recall (召回率)           : {det_recall:.2f}%\n")
        f.write(f"   - Standard Hmean / F1       : {det_hmean:.2f}%\n")
        f.write(f"   - Strict Hmean / F1         : {strict_det_hmean:.2f}%\n")
        f.write("----------------------------------------------------------------------\n")
        f.write("2. 按键识别指标 (Recognition Metrics - PP-OCRv6):\n")
        f.write(f"   - Matched Key Pairs         : {total_matched_pairs}\n")
        f.write(f"   - 100% Exactly Correct Keys : {total_rec_correct}\n")
        f.write(f"   - Key Recognition Accuracy  : {rec_acc:.2f}%\n")
        f.write("----------------------------------------------------------------------\n")
        f.write("3. 端到端按键识别率 (End-to-End Accuracy - IoU>=0.5 & Text Match):\n")
        f.write(f"   - End-to-End Key Accuracy   : {e2e_acc:.2f}%\n")
        f.write(f"   - Average Pipeline Latency  : {avg_latency:.1f} ms / image (CPU OpenVINO)\n")
        f.write(f"     * Detection Latency       : {avg_det_latency:.1f} ms / image\n")
        f.write(f"     * Recognition Latency     : {avg_rec_latency:.1f} ms / image ({avg_rec_per_key_ms:.2f} ms / key)\n")
        f.write("======================================================================\n")

    print("\n" + "=" * 70)
    print("                 FINAL EVALUATION SUMMARY REPORT                      ")
    print("=" * 70)
    print(f"Total Images Evaluated        : {len(lines)}")
    print(f"Total Valid Target Keys (GT)  : {total_gt_valid}")
    print(f"Total Ignored Sub-keys (###)  : {total_gt_ignore}")
    print(f"Total Detected Bounding Boxes : {total_preds}")
    print("----------------------------------------------------------------------")
    print(f"True Positives (TP)           : {total_tp_det}")
    print(f"Background False Pos (FP)     : {total_fp_det}")
    print(f"Ignored '###' Hits (IgnMatch) : {total_ign_match}")
    print(f"Total Non-Target False Alarms : {total_false_alarms} ({false_alarm_rate:.2f}% of detections)")
    print(f"Missed Valid Keys (FN)        : {total_fn_det}")
    print(f"Standard Precision (no ###)   : {det_precision:.2f}%")
    print(f"Strict Precision (with ###)   : {strict_det_precision:.2f}%")
    print(f"Detection Recall              : {det_recall:.2f}%")
    print(f"Standard Hmean / Strict Hmean : {det_hmean:.2f}% / {strict_det_hmean:.2f}%")
    print("----------------------------------------------------------------------")
    print(f"Key Recognition Accuracy      : {rec_acc:.2f}% ({total_rec_correct}/{total_matched_pairs})")
    print(f"End-to-End Key Accuracy       : {e2e_acc:.2f}% ({total_rec_correct}/{total_gt_valid})")
    print(f"Average Pipeline Latency      : {avg_latency:.1f} ms / image (Det: {avg_det_latency:.1f}ms, Rec: {avg_rec_latency:.1f}ms [{avg_rec_per_key_ms:.2f}ms/key])")
    print("=" * 70)
    print(f"[OK] Visualized test images saved to: {out_vis_dir}")
    print(f"[OK] Full JSON report saved to      : {report_json_path}")
    print(f"[OK] Summary report saved to        : {summary_txt_path}")

if __name__ == "__main__":
    main()
    sys.stdout.flush()
    os._exit(0)
