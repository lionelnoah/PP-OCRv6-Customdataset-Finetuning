import json

with open('exampledata/Label.txt', 'r', encoding='utf-8') as f:
    lines = [l.strip() for l in f if l.strip()]

def dump_img(idx):
    img_name, anns_str = lines[idx].split('\t', 1)
    anns = json.loads(anns_str)
    print(f'=== [{idx+1}] {img_name} ({len(anns)} boxes) ===')
    for i, a in enumerate(anns):
        pts = a['points']
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        cx = (min(xs) + max(xs)) / 2
        cy = (min(ys) + max(ys)) / 2
        w = max(xs) - min(xs)
        h = max(ys) - min(ys)
        t = a['transcription']
        print(f'{i:2d}: ({cx:4.0f}, {cy:4.0f}) {w:3.0f}x{h:2.0f} | {t}')

if __name__ == '__main__':
    import sys
    indices = [int(x) - 1 for x in sys.argv[1:]] if len(sys.argv) > 1 else range(len(lines))
    for idx in indices:
        dump_img(idx)
