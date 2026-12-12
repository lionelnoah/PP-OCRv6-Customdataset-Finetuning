import os
import random

def split_rec():
    rec_file = "exampledata/dataset/train_rec.txt"
    if not os.path.exists(rec_file):
        print(f"[ERROR] {rec_file} not found")
        return

    with open(rec_file, "r", encoding="utf-8") as f:
        lines = [l.strip() for l in f if l.strip()]

    print(f"Total recognition samples: {len(lines)}")
    random.seed(42)
    random.shuffle(lines)

    split_idx = int(len(lines) * 0.85)
    train_lines = lines[:split_idx]
    val_lines = lines[split_idx:]

    train_out = "exampledata/dataset/train_rec_split.txt"
    val_out = "exampledata/dataset/val_rec_split.txt"

    with open(train_out, "w", encoding="utf-8") as f:
        f.write("\n".join(train_lines) + "\n")

    with open(val_out, "w", encoding="utf-8") as f:
        f.write("\n".join(val_lines) + "\n")

    print(f"Saved {len(train_lines)} train samples -> {train_out}")
    print(f"Saved {len(val_lines)} val samples -> {val_out}")

def split_det():
    det_file = "exampledata/dataset/train_det.txt"
    if not os.path.exists(det_file):
        print(f"[ERROR] {det_file} not found")
        return

    with open(det_file, "r", encoding="utf-8") as f:
        lines = [l.strip() for l in f if l.strip()]

    print(f"Total detection samples: {len(lines)}")
    random.seed(42)
    random.shuffle(lines)

    split_idx = max(1, int(len(lines) * 0.85))
    train_lines = lines[:split_idx]
    val_lines = lines[split_idx:]

    train_out = "exampledata/dataset/train_det_split.txt"
    val_out = "exampledata/dataset/val_det_split.txt"

    with open(train_out, "w", encoding="utf-8") as f:
        f.write("\n".join(train_lines) + "\n")

    with open(val_out, "w", encoding="utf-8") as f:
        f.write("\n".join(val_lines) + "\n")

    print(f"Saved {len(train_lines)} train images -> {train_out}")
    print(f"Saved {len(val_lines)} val images -> {val_out}")

if __name__ == "__main__":
    split_rec()
    split_det()
