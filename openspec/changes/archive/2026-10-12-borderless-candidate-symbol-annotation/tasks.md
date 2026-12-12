## 1. Documentation & Guidelines Update

- [x] 1.1 Update `docs/annotation_guide.md` with a dedicated section on "Borderless Candidate and Symbol Panel Annotation Rules", specifying tight glyph-level bounding, 2~4px padding margins, and strict omission of secondary characters/index numbers, and verify markdown rendering.
- [x] 1.2 Add paired symbol conventions (`“”`, `《》`, `【】`) vs. single symbols and click centroid calculation examples to `docs/annotation_guide.md`, and verify documentation clarity.

## 2. Detection Configuration Tuning for Small Punctuation

- [x] 2.1 Update DB text detection configuration files (`configs/det/ch_PP-OCRv4_det_student.yml` and `configs/det/*.yml`) to configure `min_size: 3`, `box_thresh: 0.50`, and `unclip_ratio: 1.6` for isolated tiny punctuation marks, and verify yaml syntax.
- [x] 2.2 Run a dry-run test using `tools/evaluate.py` or detection evaluation on sample images containing punctuation panels to verify small symbols are retained.

## 3. Dataset Preparation & Synthetic Generator Integration

- [x] 3.1 Update `tools/prepare_dataset.py` validation routines to accept tight small punctuation polygons (width/height >= 3px) without triggering false outlier/corrupt box warnings, and verify with unit check.
- [x] 3.2 Update `tools/synth_keyboard_data.py` to simulate borderless punctuation grid layouts with background secondary index numbers, and verify synthetic crop output.

## 4. End-to-End Pipeline Validation

- [x] 4.1 Execute `tools/prepare_dataset.py --validate` against a sample dataset containing borderless punctuation annotations and verify zero OOV errors and zero dropped valid boxes.