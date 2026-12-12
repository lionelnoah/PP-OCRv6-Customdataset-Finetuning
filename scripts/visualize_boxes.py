import json
import os
import cv2
import numpy as np

os.makedirs('debug_boxes', exist_ok=True)

with open('exampledata/Label.txt', 'r', encoding='utf-8') as f:
    lines = [l.strip() for l in f if l.strip()]

for line in lines:
    img_path, anns_str = line.split('\t', 1)
    anns = json.loads(anns_str)
    img = cv2.imread(img_path)
    if img is None:
        continue
    
    vis = img.copy()
    for i, a in enumerate(anns):
        pts = np.array(a['points'], dtype=np.int32)
        cv2.polylines(vis, [pts], isClosed=True, color=(0, 255, 0), thickness=2)
        # Put index text near top-left of box
        x_min = int(min(p[0] for p in a['points']))
        y_min = int(min(p[1] for p in a['points']))
        cv2.putText(vis, str(i), (x_min, max(12, y_min - 2)), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 255), 1)

    out_name = os.path.basename(img_path)
    cv2.imwrite(os.path.join('debug_boxes', out_name), vis)

print("Saved annotated box visualizations to debug_boxes/")
