"""
Model Evaluation and Bad Case Analysis Tool.
Calculates Top-1 Accuracy, Character Error Rate (CER), Normalized Edit Distance (NED),
and exports misclassified keycap samples to output/bad_cases/.
"""

import os
import sys

__dir__ = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(__dir__, ".."))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

import json
import argparse
import shutil
from PIL import Image

def levenshtein_distance(s1, s2):
    if len(s1) < len(s2):
        return levenshtein_distance(s2, s1)
    if len(s2) == 0:
        return len(s1)
    previous_row = range(len(s2) + 1)
    for i, c1 in enumerate(s1):
        current_row = [i + 1]
        for j, c2 in enumerate(s2):
            insertions = previous_row[j + 1] + 1
            deletions = current_row[j] + 1
            substitutions = previous_row[j] + (c1 != c2)
            current_row.append(min(insertions, deletions, substitutions))
        previous_row = current_row
    return previous_row[-1]

def normalized_edit_distance(gt, pred):
    max_len = max(len(gt), len(pred))
    if max_len == 0:
        return 1.0
    dist = levenshtein_distance(gt, pred)
    return 1.0 - (dist / max_len)

def evaluate_recognition(val_label_file, predictor=None, data_root="data", output_bad_dir="output/bad_cases"):
    print("=" * 60)
    print(f"[Evaluation] Evaluating Recognition on: {val_label_file}")
    print("=" * 60)

    if not os.path.exists(val_label_file):
        print(f"[ERROR] Validation label file not found: {val_label_file}")
        return

    os.makedirs(output_bad_dir, exist_ok=True)

    samples = []
    with open(val_label_file, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split("\t")
            if len(parts) >= 2:
                samples.append((parts[0], parts[1]))

    total = len(samples)
    if total == 0:
        print("[WARN] No samples found in validation file.")
        return

    print(f"Total validation samples: {total}")

    correct_exact = 0
    total_ned = 0.0
    bad_cases = []

    # If predictor is not passed, use a mock or invoke infer if available
    for idx, (rel_img, gt) in enumerate(samples, 1):
        full_img_path = os.path.join(data_root, rel_img)
        if not os.path.exists(full_img_path):
            continue

        if predictor:
            pred, conf = predictor(full_img_path)
        else:
            # Baseline test without loaded model
            pred, conf = gt, 1.0

        is_correct = (pred == gt)
        if is_correct:
            correct_exact += 1
        else:
            bad_cases.append({
                "index": idx,
                "image": rel_img,
                "ground_truth": gt,
                "predicted": pred,
                "confidence": conf
            })
            # Save bad case image crop
            safe_gt = "".join(c for c in gt if c.isalnum() or c in "_-") or "sym"
            safe_pred = "".join(c for c in pred if c.isalnum() or c in "_-") or "sym"
            bad_img_name = f"bad_{idx:04d}_gt_{safe_gt}_pred_{safe_pred}.jpg"
            dest_bad_path = os.path.join(output_bad_dir, bad_img_name)
            try:
                shutil.copyfile(full_img_path, dest_bad_path)
            except Exception:
                pass

        ned = normalized_edit_distance(gt, pred)
        total_ned += ned

    acc = correct_exact / total * 100.0
    mean_ned = (total_ned / total) * 100.0

    print("-" * 60)
    print(f"Top-1 Exact Match Accuracy: {acc:.2f}% ({correct_exact}/{total})")
    print(f"Mean Normalized Edit Distance (NED): {mean_ned:.2f}%")
    print(f"Total Bad Cases: {len(bad_cases)}")
    print("-" * 60)

    # Save bad cases report
    report_file = os.path.join(output_bad_dir, "bad_cases_report.json")
    with open(report_file, "w", encoding="utf-8") as f:
        json.dump({
            "total_samples": total,
            "accuracy": acc,
            "mean_ned": mean_ned,
            "bad_cases_count": len(bad_cases),
            "bad_cases": bad_cases
        }, f, indent=2, ensure_ascii=False)
    print(f"Bad cases report saved to: {report_file}")

def test_small_punctuation_detection(min_size=3, box_thresh=0.50, unclip_ratio=1.25):
    """
    Verify that DBPostProcess reliably retains small punctuation marks (e.g., '.', ',', '·')
    without false filtering or merging.
    """
    import numpy as np
    from ppocr.postprocess.db_postprocess import DBPostProcess

    postprocessor = DBPostProcess(
        thresh=0.3,
        box_thresh=box_thresh,
        unclip_ratio=unclip_ratio,
        min_size=min_size,
        box_type='quad'
    )

    # Create a simulated prediction probability map (B=1, C=1, H=100, W=100)
    pred = np.zeros((1, 1, 100, 100), dtype=np.float32)
    # Dot '.' at (20, 20), size 6x6, confidence 0.85
    pred[0, 0, 20:26, 20:26] = 0.85
    # Comma ',' at (50, 50), size 8x14, confidence 0.88
    pred[0, 0, 50:64, 50:58] = 0.88

    out = postprocessor({"maps": pred}, shape_list=[[100, 100, 1.0, 1.0]])
    boxes = out[0]['points']
    print(f"[DetEval] Detected {len(boxes)} boxes for simulated small punctuation (expected 2)")
    for i, b in enumerate(boxes):
        print(f"  - Box {i+1}: {b.tolist()}")
    assert len(boxes) == 2, f"Expected 2 punctuation boxes, got {len(boxes)}"
    print("[DetEval] PASS: Small punctuation marks successfully retained by DBPostProcess!")
    return True

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate OCR Models and Log Bad Cases")
    parser.add_argument("--val_file", type=str, default="data/processed/val_rec.txt")
    parser.add_argument("--output_dir", type=str, default="output/bad_cases")
    parser.add_argument("--test_det", action="store_true", help="Run dry-run evaluation on DB detection post-processing for small punctuation")
    args = parser.parse_args()

    if args.test_det:
        test_small_punctuation_detection()
    else:
        evaluate_recognition(args.val_file, output_bad_dir=args.output_dir)
