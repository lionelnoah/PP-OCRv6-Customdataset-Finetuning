import json

with open('exampledata/Label.txt', 'r', encoding='utf-8') as f:
    lines = [l.strip() for l in f if l.strip()]

print(f"Total entries: {len(lines)}")
for idx, line in enumerate(lines):
    img_path, anns_str = line.split('\t', 1)
    anns = json.loads(anns_str)
    print(f"[{idx+1}] {img_path}: {len(anns)} boxes")
