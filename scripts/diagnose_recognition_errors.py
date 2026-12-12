import os
import sys
import json
import argparse
import cv2
import numpy as np
import openvino as ov
from collections import Counter, defaultdict

project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from ppocr.postprocess.db_postprocess import DBPostProcess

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
    resized_w = max(1, int(th * ratio))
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

def decode_ctc(preds, chars, enable_peak_recovery=True):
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

    # Single-key CTC non-blank peak recovery:
    if enable_peak_recovery and not text.strip():
        non_blank_probs = preds[0, :, 1:]
        max_t, max_c = np.unravel_index(non_blank_probs.argmax(), non_blank_probs.shape)
        peak_prob = float(non_blank_probs[max_t, max_c])
        if max_c < len(chars):
            text = chars[max_c]
            conf_list = [peak_prob]

    conf = float(np.mean(conf_list)) if conf_list else 0.0
    return text.strip(), conf

def calculate_iou(box1, box2):
    pts1 = np.array(box1, dtype=np.int32)
    pts2 = np.array(box2, dtype=np.int32)
    x1_min, y1_min = pts1[:, 0].min(), pts1[:, 1].min()
    x1_max, y1_max = pts1[:, 0].max(), pts1[:, 1].max()
    x2_min, y2_min = pts2[:, 0].min(), pts2[:, 1].min()
    x2_max, y2_max = pts2[:, 0].max(), pts2[:, 1].max()
    inter_xmin = max(x1_min, x2_min)
    inter_ymin = max(y1_min, y2_min)
    inter_xmax = min(x1_max, x2_max)
    inter_ymax = min(y1_max, y2_max)
    inter_w = max(0, inter_xmax - inter_xmin)
    inter_h = max(0, inter_ymax - inter_ymin)
    inter_area = inter_w * inter_h
    area1 = (x1_max - x1_min) * (y1_max - y1_min)
    area2 = (x2_max - x2_min) * (y2_max - y2_min)
    union_area = area1 + area2 - inter_area
    return float(inter_area) / float(union_area) if union_area > 0 else 0.0

def main():
    parser = argparse.ArgumentParser(description="Diagnose isolated GT crop recognition errors")
    parser.add_argument("--det-xml", type=str, default="output/inference/det/det_openvino.xml", help="Path to detection OpenVINO XML")
    parser.add_argument("--rec-xml", type=str, default="output/inference/rec/rec_openvino.xml", help="Path to recognition OpenVINO XML")
    parser.add_argument("--out-file", type=str, default="", help="Optional path to save diagnostic report")
    args = parser.parse_args()

    dict_chars = load_dict("configs/rec/keyboard_dict.txt")
    label_path = "exampledata/Label.txt"
    det_xml = args.det_xml
    rec_xml = args.rec_xml

    core = ov.Core()
    det_compiled = core.compile_model(core.read_model(det_xml), "CPU")
    rec_compiled = core.compile_model(core.read_model(rec_xml), "CPU")
    rec_output_layer = rec_compiled.output(0)
    rec_inp_shape = rec_compiled.input(0).partial_shape
    rec_target_w = rec_inp_shape[3].get_length() if rec_inp_shape[3].is_static else 160
    post_db = DBPostProcess(thresh=0.30, box_thresh=0.45, unclip_ratio=1.10)

    with open(label_path, "r", encoding="utf-8") as f:
        lines = [l.strip() for l in f if l.strip()]

    # We also evaluate pure crop recognition directly on Ground Truth crop boxes
    # to isolate recognition accuracy from detection IoU mismatch!
    gt_crop_correct = 0
    gt_crop_total = 0
    gt_crop_errors = []

    e2e_correct = 0
    e2e_total = 0
    e2e_errors = []

    punctuation_set = set("，。？！、；：‘’“”'\"()（）[]【】{}〈〉《》`~@#$%^&*-_+=|\\/·…•¢£¥©®™∆")
    error_by_category = defaultdict(list)

    for line in lines:
        img_name, anns_str = line.split("\t", 1)
        im = cv2.imread(img_name)
        if im is None:
            continue
        h, w = im.shape[:2]
        anns = json.loads(anns_str)

        # 1. Direct GT Crop Recognition (isolated recognition capability test)
        for a in anns:
            gt_t = a["transcription"]
            if gt_t == "###":
                continue
            pts = np.array(a["points"], dtype=np.int32)
            x0, y0 = max(0, min(pts[:, 0])), max(0, min(pts[:, 1]))
            x1, y1 = min(w, max(pts[:, 0])), min(h, max(pts[:, 1]))
            if x1 - x0 < 3 or y1 - y0 < 3:
                continue
            crop = im[y0:y1, x0:x1]
            blob = preprocess_rec(crop, target_shape=(3, 48, rec_target_w))
            res = rec_compiled([blob])[rec_output_layer]
            pred_t, conf = decode_ctc(res, dict_chars)

            gt_crop_total += 1
            if pred_t == gt_t:
                gt_crop_correct += 1
            else:
                gt_crop_errors.append((gt_t, pred_t, conf))
                if any(c in punctuation_set for c in gt_t):
                    error_by_category["Punctuation / Math Symbol"].append((gt_t, pred_t))
                elif gt_t in ["⌫", "↵", "⇧", "␣", "✕", "∨", "🎤"]:
                    error_by_category["Functional Icon Symbol"].append((gt_t, pred_t))
                elif gt_t.isalpha():
                    error_by_category["Alphabet Letter"].append((gt_t, pred_t))
                elif gt_t.isdigit():
                    error_by_category["Number Digit"].append((gt_t, pred_t))
                elif any('\u4e00' <= c <= '\u9fa5' for c in gt_t):
                    error_by_category["Chinese Hanzi"].append((gt_t, pred_t))
                else:
                    error_by_category["Other"].append((gt_t, pred_t))

    report_lines = [
        "=" * 70,
        "      DIAGNOSTIC RECOGNITION REPORT (ISOLATED ON GT BOXES)      ",
        "=" * 70,
        f"Recognition Model      : {rec_xml}",
        f"Total Target Key Crops : {gt_crop_total}",
        f"Correct Recognized     : {gt_crop_correct}",
        f"Isolated Rec Accuracy  : {gt_crop_correct / gt_crop_total * 100:.2f}%",
        "-" * 70,
        "[Error Breakdown by Category]",
    ]
    for cat, errs in error_by_category.items():
        report_lines.append(f"  * {cat.ljust(26)}: {len(errs)} errors")
        top_errs = Counter(errs).most_common(8)
        for (g, p), count in top_errs:
            report_lines.append(f"      - '{g}' -> '{p}' (count: {count})")
    report_lines.append("=" * 70)
    report_text = "\n".join(report_lines)
    print(report_text)
    if args.out_file:
        os.makedirs(os.path.dirname(os.path.abspath(args.out_file)), exist_ok=True)
        with open(args.out_file, "w", encoding="utf-8") as f:
            f.write(report_text + "\n")

if __name__ == "__main__":
    main()
    sys.stdout.flush()
    os._exit(0)
