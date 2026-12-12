## MODIFIED Requirements

### Requirement: Keyboard Character Dictionary Management
The system SHALL maintain a dedicated keyboard character dictionary that includes uppercase/lowercase English letters, numeric digits, standard ASCII and full-width punctuation (eliminating zero-frequency visual homoglyphs such as full-width percent `％` `U+FF05` in favor of ASCII percent `%` `U+0025`), multi-character bracket pairs, currency symbols (`¥`, `€`, `£`, `$`), Chinese function key and category tab labels (including `网络`, `网址`, `常用`, `半`, `角标`, `数学`, `下一项`, `确认`, `继续`, `空格`), and standardized icon tokens.

#### Scenario: Dictionary generation and validation
- **WHEN** the dictionary builder is executed against all annotated datasets
- **THEN** the system generates a deduplicated `keyboard_dict.txt` file sorted consistently (226 unique characters), containing no blank lines, no carriage returns (`\r`), and ending with a single trailing newline (`\n`), excludes unedited annotation tool placeholder characters (`待`, `识`, `别`), retains only half-width `%` (`U+0025`) rather than duplicating full-width `％` (`U+FF05`), and validates that 100% of valid training, validation, and real-image keycap characters exist in the dictionary.

#### Scenario: Handling out-of-vocabulary characters
- **WHEN** label verification encounters characters missing from `keyboard_dict.txt` or unedited annotation tool placeholders (`待识别` or empty transcriptions)
- **THEN** the system reports the missing character or anomalous placeholder transcription, Unicode hexadecimal code point, and source image filename, normalizes full-width `％` (`U+FF05`) to `%` (`U+0025`), and halts dataset compilation before model training starts until placeholders are resolved or valid new characters are added.

#### Scenario: Model head dimension synchronization
- **WHEN** characters are added to or removed from `keyboard_dict.txt`
- **THEN** the system detects the updated character count \(N\) and ensures that model head classification channels (`N + 2` for CTC including blank and trailing space, and `N + 5` for NRTR auxiliary decoding) are matched automatically during training and model export, preventing tensor shape mismatches.

### Requirement: Keyboard Dataset Preparation and Camera Simulation
The system SHALL provide both synthetic data generation simulating target scene captures and a multi-source pipeline to format real camera annotations (`exampledata`, `data/OCR1`, and `data/OCR2`, totaling 421 real images across `.png`, `.jpg`, and `.bmp` formats as well as RGB and RGBA color modes) into DB detection and PP-OCRv6 recognition datasets adhering to standardized small character, multi-character keycaps, and icon handling rules, scaling the combined dataset to 3,000 full keyboard images (421 real annotated images plus 2,579 augmented/synthesized images). The synthetic dataset generation SHALL support multi-weight font rendering (Regular, Bold, Heavy), bounded center jittering ($\pm 3\text{px}$) for punctuation, zero-rotation upright geometry, and deficit-weighted balanced generation across all dictionary characters and multi-character functional keys.

#### Scenario: Synthetic keyboard keycap generation
- **WHEN** the data synthesis pipeline is executed
- **THEN** the system outputs keycap image patches and full keyboard images containing simulated screen color/brightness variations, sensor Gaussian noise, subtle blur/JPEG compression, and multi-weight fonts (Regular, Bold, Heavy) with spatial center jittering ($\pm 3\text{px}$) and zero rotation, and writes corresponding recognition annotations with zero `.notdef` tofu boxes.

#### Scenario: Multi-character keyboard key synthesis
- **WHEN** synthesizing 9-key multi-character sequences (such as `"ABC"`, `"PQRS"`, `"MNO"`, `"TUV"`, `"GHI"`, `"WXYZ"`) and Chinese functional/category keys (such as `"网络"`, `"网址"`, `"常用"`, `"角标"`, `"数学"`, `"下一项"`, `"确认"`, `"继续"`, `"空格"`, `"中英"`)
- **THEN** the synthesis engine produces wide crops formatted for wider temporal sequence models (`image_shape: [3, 48, 160]`, $T=20$) without horizontal clipping or character omission.

#### Scenario: Real camera annotation conversion
- **WHEN** exported PPOCRLabel or AnyLabeling annotation files from `exampledata/`, `data/OCR1/`, and `data/OCR2/` are processed by the dataset formatter
- **THEN** the system normalizes paths across `.png`/`.jpg`/`.bmp` and RGBA/RGB inputs, produces polygon labels for DB detection, extracts both tight jittered keycap crops and row-baseline-aligned context crops for flat/dot symbols (`_`, `-`, `—`, `——`, `.`, `·`) for recognition, resolves icon tokens, filters `"###"` ignored regions, and creates stratified training and validation splits.

#### Scenario: Borderless candidate and symbol panel annotation conversion
- **WHEN** real camera annotations containing borderless symbol panels or candidate word bars are processed
- **THEN** the system extracts tight character bounding polygons without requiring artificial button boundaries, excludes omitted secondary sub-characters, and crops individual symbol patches for recognition training.

#### Scenario: Scaling 421 multi-source real annotations to 3,000 full keyboard images
- **WHEN** the full dataset augmentation run is triggered across all 421 annotated real images (`exampledata/` 30 + `data/OCR1/` 196 + `data/OCR2/` 195)
- **THEN** the system synthesizes 2,579 upright augmented full keyboard images using deficit-weighted character sampling so that the combined dataset totals exactly 3,000 full keyboard images and every character in the 226-character `keyboard_dict.txt` has non-zero balanced representation.

### Requirement: Dataset Annotation Verification and Export Pipeline
The system SHALL provide an automated multi-directory validation and conversion pipeline that checks all 421 annotated images across `exampledata/`, `data/OCR1/`, and `data/OCR2/` (including the 30 benchmark images in `exampledata/`) for annotation completeness, detects unedited tool placeholders (`待识别` or empty labels), enforces the Tight Glyph Bounding Principle (Tight Text-Region Mode), verifies 100% dictionary membership against `configs/rec/keyboard_dict.txt`, and exports standard PaddleOCR DB detection and PP-OCRv6 recognition training formats.

#### Scenario: Automated OOV detection and verification
- **WHEN** the annotation verification command is executed against `exampledata/Label.txt`, `data/OCR1/Label.txt`, and `data/OCR2/Label.txt`
- **THEN** the tool scans every bounding box text label across all 421 images, flags any empty labels or `"待识别"` placeholders, checks all non-ignored (`!= "###"`) characters against `configs/rec/keyboard_dict.txt`, and reports 0 OOV errors before allowing dataset generation.

#### Scenario: Exporting standardized detection and recognition datasets
- **WHEN** verification succeeds and export is triggered
- **THEN** the tool produces polygon labels formatted for DB text detection (`train_det.txt`), crops individual character and keycap image patches into a target directory, and produces line-by-line recognition labels (`train_rec.txt`).

#### Scenario: Annotation completeness on 30 example images
- **WHEN** the benchmark set of 30 images in `exampledata/` is processed
- **THEN** every image has at least one valid annotated bounding box in `Label.txt`, with all keycaps adhering to the tight glyph boundary rule.

#### Scenario: Annotation completeness across all 421 real images
- **WHEN** the full multi-directory set of 421 images across `exampledata/` (30), `data/OCR1/` (196), and `data/OCR2/` (195) is processed
- **THEN** every image on disk has a valid entry in its corresponding `Label.txt` with non-degenerate 4-point polygons and valid dictionary-compliant transcriptions or `"###"` ignore markers.

## ADDED Requirements

### Requirement: Dictionary Evolution Training and Inference Compatibility
The system SHALL preserve backward and forward compatibility across recognition model training, static/OpenVINO model export, and test/production inference whenever `configs/rec/keyboard_dict.txt` is expanded or deduplicated.

#### Scenario: Character-mapped warm-start weight transfer during recognition fine-tuning
- **WHEN** recognition fine-tuning starts with an updated `keyboard_dict.txt` whose character count or ordering differs from the pretrained checkpoint's dictionary
- **THEN** the training pipeline transfers 100% of matching Backbone and Neck parameters and remaps existing classification head weights/biases (`CTCHead` and `NRTRHead`, including CTC blank at index 0 and trailing space) by character identity from the old dictionary indices to the new dictionary indices, initializing only newly introduced characters without discarding learned representations of existing characters.

#### Scenario: Co-located dictionary and symbol mapping export with OpenVINO IR
- **WHEN** a trained recognition checkpoint is exported to OpenVINO IR (`rec_openvino.xml` / `.bin`)
- **THEN** the export pipeline writes the exact matching `keyboard_dict.txt` and dynamically regenerated `special_symbol_mapping.json` (including updated CTC class count and punctuation peak-recovery whitelist indices) into the exported recognition model directory alongside `rec_openvino.xml`.

#### Scenario: Runtime model-dictionary dimension verification and auto-alignment
- **WHEN** an evaluation, visualization, or production OpenVINO inference script loads `rec_openvino.xml` and a character dictionary
- **THEN** the runtime inspects the model's static output channel dimension \(C_{\text{model}}\), automatically falls back to the co-located `<rec_model_dir>/keyboard_dict.txt` when the default dictionary's expected channel count (\(N + 2\)) disagrees with \(C_{\text{model}}\), and raises an explicit diagnostic error if an explicitly supplied dictionary does not match \(C_{\text{model}}\), preventing silent character index shifting.

#### Scenario: Test and evaluation normalization for unified percent sign
- **WHEN** evaluation or inference compares predicted key text against ground-truth annotations after unifying full-width `％` (`U+FF05`) into ASCII `%` (`U+0025`)
- **THEN** any `％` (`U+FF05`) in ground-truth or external test labels is normalized to `%` (`U+0025`) prior to exact-match comparison so legacy and new test sets remain 100% compatible.
