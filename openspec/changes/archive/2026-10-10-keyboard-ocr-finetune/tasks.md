## 1. Local Virtual Environment and Packaging Setup

- [x] 1.1 Create project directory structure (`configs/`, `data/`, `scripts/`, `tools/`, `weights/`) and `requirements.txt` targeting Python 3.10 with paddlepaddle-gpu, PP-OCRv6 dependencies, and OpenVINO 2024+.
- [x] 1.2 Implement `scripts/setup_env.bat` and `scripts/verify_env.py` to create `.venv`, install dependencies, and verify GPU/CUDA acceleration and OpenVINO runtime initialization.
- [x] 1.3 Implement offline packaging scripts `scripts/bundle_env.bat` and `scripts/install_offline.bat` to cache wheel packages into `packages/` for zero-internet deployment on other machines (including 8GB+ GPU laptops).

## 2. Keyboard Dictionary and Configuration for DB + REC

- [x] 2.1 Implement `scripts/build_dict.py` to generate the deduplicated `configs/rec/keyboard_dict.txt` containing English letters, digits, punctuation, and keyboard function keys.
- [x] 2.2 Create `configs/rec/PP-OCRv6_keyboard_5g.yml` (for 5GB GPU, Small profile) and `configs/rec/PP-OCRv6_keyboard_8g.yml` (for 8GB+ GPU, high-throughput Small/Medium profile).
- [x] 2.3 Create `configs/det/PP-OCRv6_det_keyboard.yml` for DB text detection with tuned parameters (`box_thresh`, `unclip_ratio`, `min_size`) preventing single-key dropouts and neighboring-key merges.

## 3. Dataset Pipeline and Camera Simulation (Detection & Recognition)

- [x] 3.1 Implement `tools/synth_keyboard_data.py` to generate synthetic full keyboard and keycap images with industrial camera effects (screen moiré, glare, blur, perspective, light/dark themes), outputting both detection annotations (`train_det.txt`) and recognition crop labels (`train_rec.txt`).
- [x] 3.2 Implement `tools/prepare_dataset.py` to validate label characters against `keyboard_dict.txt`, format real camera annotations from PPOCRLabel, and generate split dataset files.

## 4. PP-OCRv6 Transfer Training Implementation

- [x] 4.1 Implement `tools/download_pretrained.py` to automatically download and extract official `PP-OCRv6_rec` and `PP-OCRv6_det` pre-trained weights.
- [x] 4.2 Implement `tools/train_rec.py` and `run_train_rec.bat` to train the PP-OCRv6 recognition model with custom dictionary head adaptation, loss logging, and checkpoint resumption.
- [x] 4.3 Implement `tools/train_det.py` and `run_train_det.bat` to support fine-tuning the DB text detector on keyboard layout images.

## 5. Evaluation, OpenVINO Export and Production Pipeline

- [x] 5.1 Implement `tools/evaluate.py` to compute keycap top-1 accuracy, normalized edit distance (NED), detection precision/recall, and save misclassified samples with confidence scores to `output/bad_cases/`.
- [x] 5.2 Implement `tools/export_model.py` to export dynamic checkpoints to Paddle inference format and automatically invoke `ovc` to compile both detection and recognition models into OpenVINO IR (`det_openvino.xml`, `rec_openvino.xml` and `.bin` files).
- [x] 5.3 Implement `tools/infer_openvino.py` as an end-to-end production pipeline: input full camera image -> OpenVINO DB detection -> keycap cropping (bypassing CLS to prevent symmetric flips) -> OpenVINO PP-OCRv6 recognition -> output key texts, confidence scores, and center click coordinates `(x, y)`.

## 6. Documentation and Multi-Machine Migration

- [x] 6.1 Create `README.md` documenting end-to-end steps: environment setup, data pipeline, PP-OCRv6 training, migrating to 8GB+ GPU, DB/REC/CLS strategy, OpenVINO IR export, and production deployment integration.
