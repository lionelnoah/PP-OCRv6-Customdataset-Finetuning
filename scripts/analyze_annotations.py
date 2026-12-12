import json
import os
import sys
from collections import Counter

def main():
    dict_path = "configs/rec/keyboard_dict.txt"
    label_path = "exampledata/Label.txt"

    if not os.path.exists(dict_path):
        print(f"[ERROR] Dictionary file not found: {dict_path}")
        return

    if not os.path.exists(label_path):
        print(f"[ERROR] Label file not found: {label_path}")
        return

    dict_chars = set()
    dict_list = []
    with open(dict_path, "r", encoding="utf-8") as f:
        for line in f:
            c = line.strip("\r\n")
            if c:
                dict_chars.add(c)
                dict_list.append(c)

    print("=" * 60)
    print(f"1. 字典文件概况 ({dict_path})")
    print("=" * 60)
    print(f"字典字符总数: {len(dict_chars)} (行数: {len(dict_list)})")
    # Check duplicate lines in dict
    dup_counter = Counter(dict_list)
    dups = {k: v for k, v in dup_counter.items() if v > 1}
    if dups:
        print(f"[提示] 字典中存在重复字符: {dups}")
    else:
        print("字典中无重复字符。")

    with open(label_path, "r", encoding="utf-8") as f:
        lines = [l.strip() for l in f if l.strip()]

    print("\n" + "=" * 60)
    print(f"2. 标注文件概况 ({label_path})")
    print("=" * 60)
    print(f"图像总数: {len(lines)}")

    total_boxes = 0
    valid_boxes = 0
    ignored_boxes = 0
    empty_trans_boxes = []
    oov_chars = {}
    char_counts = Counter()
    degenerate_boxes = []
    image_stats = []

    for line_idx, line in enumerate(lines, 1):
        parts = line.split("\t", 1)
        if len(parts) < 2:
            print(f"[警告] 第 {line_idx} 行格式异常: {line[:50]}")
            continue
        img_name, anns_str = parts[0], parts[1]
        try:
            anns = json.loads(anns_str)
        except Exception as e:
            print(f"[错误] 第 {line_idx} 行 JSON 解析失败 ({img_name}): {e}")
            continue

        img_valid = 0
        img_ignore = 0
        img_oov = 0

        for b_idx, a in enumerate(anns):
            total_boxes += 1
            trans = a.get("transcription", "")
            pts = a.get("points", [])

            # Check geometry
            if len(pts) == 4:
                xs = [p[0] for p in pts]
                ys = [p[1] for p in pts]
                w = max(xs) - min(xs)
                h = max(ys) - min(ys)
                if w < 2 or h < 2:
                    degenerate_boxes.append((img_name, b_idx, w, h, trans))

            if trans == "" or trans is None:
                empty_trans_boxes.append((img_name, b_idx))
                img_ignore += 1
                ignored_boxes += 1
                continue

            if trans == "###":
                ignored_boxes += 1
                img_ignore += 1
                continue

            valid_boxes += 1
            img_valid += 1
            for char in trans:
                if char not in dict_chars:
                    img_oov += 1
                    if char not in oov_chars:
                        oov_chars[char] = []
                    oov_chars[char].append({
                        "image": img_name,
                        "box_idx": b_idx,
                        "transcription": trans,
                        "codepoint": f"U+{ord(char):04X}"
                    })
                else:
                    char_counts[char] += 1

        image_stats.append({
            "img": img_name,
            "total": len(anns),
            "valid": img_valid,
            "ignore": img_ignore,
            "oov": img_oov
        })

    print(f"标注框总数:          {total_boxes}")
    print(f"有效训练文本框:      {valid_boxes}")
    print(f"忽略标记框 (###):    {ignored_boxes}")
    if empty_trans_boxes:
        print(f"空白文本框 (建议填###): {len(empty_trans_boxes)}")
    print(f"标注中出现的独立字符数: {len(char_counts)}")
    print(f"未包含在字典里的字符数 (OOV): {len(oov_chars)}")

    print("\n" + "=" * 60)
    print("3. 字典与标注内容匹配性分析结论")
    print("=" * 60)

    if oov_chars:
        print(f"[FAIL] 发现 {len(oov_chars)} 个字符未包含在 keyboard_dict.txt 中：\n")
        for char, occurrences in oov_chars.items():
            cp = occurrences[0]["codepoint"]
            char_display = repr(char) if char.isspace() or ord(char) < 32 else f"'{char}'"
            print(f"• 缺失字符: {char_display} ({cp}) | 出现频次: {len(occurrences)}")
            for occ in occurrences[:5]:
                print(f"    - 图像: {occ['image']} | 框 #{occ['box_idx']} | 完整标注: \"{occ['transcription']}\"")
            if len(occurrences) > 5:
                print(f"    - ... 及其余 {len(occurrences) - 5} 处")
            print()
    else:
        print("[PASS] 完美匹配！所有有效标注字符（共 30 张图、全部有效文本框）均已 100% 包含在 configs/rec/keyboard_dict.txt 中！")

    # Functional icons check
    print("\n" + "=" * 60)
    print("4. 键盘专用功能符号统计 (按键语义覆盖)")
    print("=" * 60)
    special_icons = ["⌫", "↵", "⇧", "␣", "🎤", "∨", "✕", "←", "↑", "→", "↓"]
    for icon in special_icons:
        count = char_counts.get(icon, 0)
        in_dict = icon in dict_chars
        print(f"  {icon} (U+{ord(icon):04X}): 标注出现 {count:3d} 次 | 字典状态: {'已收录' if in_dict else '未收录'}")

    # Top annotated characters
    print("\n" + "=" * 60)
    print("5. 标注中频次最高的字符 (Top 20)")
    print("=" * 60)
    for c, cnt in char_counts.most_common(20):
        print(f"  '{c}': {cnt} 次")

    # Dict characters never annotated
    unused_dict = dict_chars - set(char_counts.keys())
    print("\n" + "=" * 60)
    print(f"6. 字典中存在但本次 30 张图未出现的字符 ({len(unused_dict)} 个)")
    print("=" * 60)
    sorted_unused = sorted(list(unused_dict), key=lambda x: ord(x))
    print("".join(sorted_unused))

if __name__ == "__main__":
    main()
