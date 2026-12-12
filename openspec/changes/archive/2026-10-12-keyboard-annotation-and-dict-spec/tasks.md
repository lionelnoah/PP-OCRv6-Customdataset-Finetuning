## 1. Character Dictionary Expansion and Validation Tooling

- [x] 1.1 Update `scripts/build_dict.py` to include missing currency signs (`€`, `£`), brackets (`〈〉`, `〔〕`, `“”`), punctuation marks (`•`, `——`, `×`, `÷`), Chinese panel labels (`最近`, `中文`, `表情`, `重输`, `分词`, `换行`, `安整图`, `登录`), and Unicode functional icons (`⌫`, `⇧`, `↵`, `␣`, `∨`, `✕`), and verify generation of `configs/rec/keyboard_dict.txt`.
- [x] 1.2 Implement dictionary character coverage validator in `tools/prepare_dataset.py` to report missing characters with exact Unicode code points and verify it exits cleanly when all characters match.

## 2. Annotation Protocol and Pipeline Integration

- [x] 2.1 Create comprehensive keyboard annotation specification document in `docs/annotation_guide.md` covering Tight Text-Region Mode bounding box rules, small superscript handling, PPOCRLabel/AnyLabeling workflows, and icon tagging standards.
- [x] 2.2 Enhance `tools/prepare_dataset.py` with semantic tag translation (mapping `<del>`, `<shift>`, `<enter>`, `<space>`, `<mic>` to single Unicode characters) and polygon crop extraction into `data/images/rec/`.

## 3. Synthetic Generator and Training Config Synchronization

- [x] 3.1 Update `tools/synth_keyboard_data.py` to inject corner superscripts as background perturbations and render new functional icons and currency symbols, verifying synthetic output image quality.
- [x] 3.2 Update `configs/rec/PP-OCRv6_keyboard_5g.yml` and `configs/rec/PP-OCRv6_keyboard_8g.yml` to match the expanded dictionary character count and verify head dimension alignment.

## 4. Benchmark Verification on Example Data

- [x] 4.1 Annotate sample keycaps from representative images in `exampledata/` (e.g., `1.png`, `2.png`, `5.png`, `8.png`, `25.png`, `30.png`) and verify zero out-of-vocabulary errors via `python tools/prepare_dataset.py --validate`.
- [x] 4.2 Run configuration and dictionary shape verification via `python scripts/verify_env.py` to ensure training pipeline integrity before full model training.
