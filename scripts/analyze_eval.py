import json
from collections import Counter

with open("output/evaluation_results/eval_report.json", "r", encoding="utf-8") as f:
    data = json.load(f)

mismatches = []
corrects = []
for img in data["per_image"]:
    for m in img["matched_details"]:
        if m["is_correct"]:
            corrects.append(m["gt_text"])
        else:
            mismatches.append((m["gt_text"], m["pred_text"]))

print(f"Total Matched: {len(corrects) + len(mismatches)}, Correct: {len(corrects)}, Mismatch: {len(mismatches)}")
mismatch_counts = Counter(mismatches)
print("\nTop 25 mismatches (GT -> Pred):")
for (gt, pred), cnt in mismatch_counts.most_common(25):
    print(f"  GT: '{gt}' -> Pred: '{pred}' (Count: {cnt})")
