import json
from PIL import Image

with open('exampledata/Label.txt', 'r', encoding='utf-8') as f:
    lines = [l.strip() for l in f if l.strip()]

img_path, anns_str = lines[0].split('\t', 1)
anns = json.loads(anns_str)
print(f"Image: {img_path}")
for i, a in enumerate(anns):
    pts = a['points']
    # Calculate bounding box center and width/height
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    cx = (min(xs) + max(xs)) / 2
    cy = (min(ys) + max(ys)) / 2
    w = max(xs) - min(xs)
    h = max(ys) - min(ys)
    print(f"[{i:2d}] center=({cx:5.1f}, {cy:5.1f}), size=({w:4.1f}x{h:4.1f}), curr_transcription='{a['transcription']}'")
