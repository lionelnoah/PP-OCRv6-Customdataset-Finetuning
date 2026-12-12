# Keyboard Recognition Training Specification

## Purpose

提供基于最新 PP-OCRv6 识别与 DB 检测架构的垂类密集目标检测、识别迁移微调、方向分类策略、跨机便携部署以及面向 OpenVINO 生产环境的全流程模型导出与部署验证能力。

## Requirements

### Requirement: Local Virtual Environment Management
The system SHALL support initializing, validating, self-healing, and activating an isolated Python 3.10 virtual environment directly inside the project root directory without relying on system-wide Python packages, including automatically detecting and rebuilding broken `.venv` directories copied from another machine or drive path.

#### Scenario: Virtual environment creation
- **WHEN** the user executes the environment setup script in a clean project directory
- **THEN** the system creates a `.venv` directory in the project root with Python 3.10, installs PaddlePaddle with GPU acceleration support, PaddleOCR dependencies, and the OpenVINO runtime toolkit.

#### Scenario: Self-healing a copied or relocated virtual environment
- **WHEN** the environment setup script (`scripts\setup_env.bat` or `scripts\install_offline.bat`) is executed in a directory where `.venv` was manually copied from a different path or machine (e.g., `<LOCAL_PROJECT_DIR>` copied to `<REMOTE_PROJECT_DIR>`), or when `--recreate` is passed
- **THEN** the system detects that the hardcoded `VIRTUAL_ENV` path in `.venv\Scripts\activate.bat` or `home` interpreter in `.venv\pyvenv.cfg` is invalid for the current directory/machine, removes the stale `.venv`, and rebuilds a clean virtual environment bound to the current project root.

#### Scenario: Virtual environment validation
- **WHEN** the environment verification script is executed
- **THEN** the system outputs the Python version, verifies that `sys.executable` resides inside the current project directory, checks PaddlePaddle version, CUDA driver/runtime status, OpenVINO runtime version, and runs a dummy tensor check on GPU.

### Requirement: Portable Packaging and Distribution
The system SHALL provide a bundle mechanism to package training scripts, configuration files, pretrained weights, and package dependencies into a relocatable format deployable to other target machines (e.g., `<REMOTE_IP>` 8GB+ GPU training workstation or offline servers).

#### Scenario: Generating offline deployment package
- **WHEN** the packaging script is triggered
- **THEN** the system gathers all required wheel packages (including `paddlepaddle-gpu`, `paddleocr`, `openvino`, and build tools) into the `packages\` offline cache directory and verifies that the cache is non-empty.

#### Scenario: Deploying onto a target machine
- **WHEN** the offline installation script (`scripts\install_offline.bat`) is executed on a target machine without direct internet access (including when `.venv` was accidentally copied along with the project folder)
- **THEN** the system validates `packages\`, cleans any invalid copied `.venv`, recreates the matching virtual environment at the target path, and verifies that the training pipeline can be invoked successfully.

### Requirement: Keyboard Character Dictionary Management
The system SHALL maintain a dedicated keyboard character dictionary that includes uppercase/lowercase English letters, numeric digits, standard ASCII and full-width punctuation, multi-character bracket pairs, currency symbols (`¥`, `€`, `£`, `$`), Chinese function key labels, and standardized icon tokens.

#### Scenario: Dictionary generation and validation
- **WHEN** the dictionary builder script is executed
- **THEN** the system generates a deduplicated `keyboard_dict.txt` file sorted consistently, containing no blank lines, no carriage returns (`\r`), and ending with a single trailing newline (`\n`), and validates that all training, validation, and real-image keycap characters exist in the dictionary.

#### Scenario: Handling out-of-vocabulary characters
- **WHEN** label verification encounters characters or symbols missing from `keyboard_dict.txt`
- **THEN** the system reports the missing character, Unicode hexadecimal code point, and source image filename, and halts dataset compilation before model training starts.

#### Scenario: Model head dimension synchronization
- **WHEN** characters are added or removed from `keyboard_dict.txt`
- **THEN** the system detects the updated character count \(N\) and ensures that model head classification channels (`out_channels: N + 1` or `N + 2` for blank and CTC tokens) are matched in training configuration files, preventing tensor shape mismatches.

### Requirement: Keyboard Dataset Preparation and Camera Simulation
The system SHALL provide both synthetic data generation simulating target scene captures and a pipeline to format real camera annotations into DB detection and PP-OCRv6 recognition datasets adhering to standardized small character, multi-character keycaps, and icon handling rules, supporting both physical button keycaps and borderless candidate/symbol panels. The synthetic dataset generation SHALL support multi-weight font rendering (Regular, Bold, Heavy), bounded center jittering ($\pm 3\text{px}$) for punctuation, and balanced generation for multi-character keyboard sequences.

#### Scenario: Synthetic keyboard keycap generation
- **WHEN** the data synthesis script (`scripts/synthesize_keyboard_dataset.py`) is executed
- **THEN** the system outputs keycap image patches containing simulated screen moiré, perspective distortion, glare, blur, and dual-layer compound characters, renders thin punctuation with randomized multi-weight fonts (Regular, Bold, Heavy) and spatial center jittering ($\pm 3\text{px}$), and writes corresponding line annotations in `train_rec.txt`.

#### Scenario: Multi-character keyboard key synthesis
- **WHEN** synthesizing 9-key multi-character sequences (such as "ABC", "PQRS", "MNO", "TUV", "GHI", "WXYZ")
- **THEN** the synthesis engine produces wide crops formatted for wider temporal sequence models without horizontal clipping or character omission.

#### Scenario: Real camera annotation conversion
- **WHEN** exported PPOCRLabel or AnyLabeling annotation files are processed by the dataset formatter
- **THEN** the system normalizes paths, crops text regions according to 4-point bounding polygons, produces polygon labels for DB detection (`train_det.txt`), crops single keycaps for recognition (`train_rec.txt`), resolves icon tokens, filters ignored regions, and splits training and validation sets.

#### Scenario: Borderless candidate and symbol panel annotation conversion
- **WHEN** real camera annotations containing borderless symbol panels or candidate word bars are processed
- **THEN** the system extracts tight character bounding polygons without requiring artificial button boundaries, excludes omitted secondary sub-characters, and crops individual symbol patches for recognition training.

### Requirement: DB Text Detection Tuning and Fine-Tuning
The system SHALL support configuring, post-processing tuning, and fine-tuning DB text detection models specifically for isolated keycaps, borderless symbol panels, and small isolated punctuation marks, maintaining tight bounding polygon alignment with ground truth annotations to prevent missed detections, merged bounding boxes, and IoU threshold penalties.

#### Scenario: Tuning DB post-processing parameters for keycaps
- **WHEN** evaluating detection on full keyboard images
- **THEN** the system configures `min_size: 3`, `box_thresh: 0.45` ~ `0.50`, and tunes `unclip_ratio` to `1.10` ~ `1.15` to match tight character bounding boxes, achieving a detection match rate $\ge 90\%$ on valid keyboard ground truth targets.

#### Scenario: Tuning DB detection for small punctuation on borderless panels
- **WHEN** evaluating detection on borderless symbol selector pages containing tiny punctuation (，, 。, 、, ·, ', )
- **THEN** the system configures DB post-processing thresholds (min_size reduced to 3-5 pixels, box_thresh adjusted between 0.45 and 0.50) so that small isolated punctuation marks are successfully retained without false filtering or merging adjacent symbols.

#### Scenario: Fine-tuning DB detection model
- **WHEN** detection fine-tuning is triggered on annotated keyboard image datasets
- **THEN** the system trains the DB detector to adapt to complex screen backgrounds and outputs updated detection checkpoints.

### Requirement: PP-OCRv6 Model Transfer Fine-Tuning
The system SHALL support transfer learning fine-tuning based on the latest PP-OCRv6 text recognition architecture with an extended horizontal input resolution `image_shape: [3, 48, 160]`, providing 20 temporal feature steps ($T=20$) to eliminate character truncation on multi-letter keycaps across 5GB and 8GB VRAM hardware profiles with automatic GPU VRAM profile detection.

#### Scenario: Starting transfer training on 8GB+ GPU
- **WHEN** training is started with the 8GB profile (`run_train_rec.bat 8g` or auto-detected via `run_train_rec.bat` on an 8GB+ 8GB+ GPU machine, PP-OCRv6 Small/Medium, batch size 64~128, `image_shape: [3, 48, 160]`)
- **THEN** the system trains with 20 temporal sequence steps, resolves multi-character sequences ("ABC", "PQRS") without truncation, and keeps memory usage within the 8GB VRAM envelope.

#### Scenario: Starting transfer training on 5GB GPU
- **WHEN** training is started with `run_train_rec.bat 5g` or on a 5GB VRAM machine
- **THEN** the system loads the pretrained `PP-OCRv6_rec` backbone with `configs\rec\PP-OCRv6_keyboard_5g.yml` (batch size 64, `image_shape: [3, 48, 160]`), matches the custom dictionary head dimension, keeps memory usage under 4GB, and logs evaluation metrics periodically.

#### Scenario: Resuming training from checkpoint
- **WHEN** training is interrupted and restarted with the `--resume` flag
- **THEN** the system restores model weights, optimizer states, and epoch counters from the latest saved checkpoint and continues training.

### Requirement: Text Direction Classification Strategy
The system SHALL support both bypassing the direction classifier for fixed camera rigs to eliminate symmetrical character flipping errors, and configuring/fine-tuning CLS models when orientation variations occur.

#### Scenario: Bypassing CLS in fixed camera fixture
- **WHEN** inference is configured with `--use_angle_cls False`
- **THEN** keycap crops are directly fed to recognition without rotation checks, avoiding false 180-degree flips on symmetric characters ('O', '0', '+', '-', 'X', 'I', '8').

#### Scenario: Enabling CLS for orientation correction
- **WHEN** orientation correction is required and `--use_angle_cls True` is set
- **THEN** the system classifies orientation and rotates flipped keycaps before recognition.

### Requirement: OpenVINO Production Pipeline Export and Deployment
The system SHALL export the fine-tuned DB detection and PP-OCRv6 recognition models into OpenVINO Intermediate Representation (IR), integrate CTC Non-Blank Peak Recovery decoding into the runtime pipeline, and achieve an end-to-end full key recognition accuracy $\ge 90\%$ on the standard benchmark dataset within target cycle times.

#### Scenario: Exporting full pipeline to OpenVINO IR
- **WHEN** the export script is run with `--to-openvino`
- **THEN** the system compiles both DB detection and PP-OCRv6 recognition models into OpenVINO IR (`det_openvino.xml` / `rec_openvino.xml` and corresponding `.bin` files) supporting `[1, 3, 48, 160]` recognition inputs.

#### Scenario: Validating end-to-end OpenVINO runtime inference
- **WHEN** the OpenVINO pipeline processes full target scene images using CTC Non-Blank Peak Recovery decoding
- **THEN** the system executes detection, crops detected keycaps, performs recognition using the custom dictionary with peak recovery fallback, and outputs key text, bounding box coordinates, and confidence scores, achieving $\ge 90\%$ end-to-end key recognition accuracy across 906 benchmark targets within 300 ms per image.

### Requirement: Multi-Character and Superscript Keycap Annotation Strategy
The system SHALL support three distinct annotation policies for keyboard and panel layouts:
1. **Tight Text-Region Mode (Recommended Standard)**: Annotate each key or symbol strictly according to the Tight Glyph Bounding Principle with a 2~4px padding margin, explicitly omitting keycap physical/virtual boundaries (不框选键帽，拒绝虚构键帽). Each bounding box is labeled solely with its primary key value (e.g., label as `q` or `Q`, ignoring the small superscript `1`), producing a tight bounding box whose geometric center corresponds directly to the target center.
2. **Fine-Grained Dual-Target Mode**: Annotate the primary character and the superscript character as two separate bounding boxes if downstream application logic requires distinct recognition of long-press shortcut targets.
3. **Borderless Candidate and Symbol Panel Mode**: For candidate word lines and symbol selector panels lacking physical key borders, annotators SHALL draw tight bounding boxes enclosing only the primary glyph/character area (with a small margin of padding). Secondary small characters (such as candidate index numbers `1~5`, superscript hotkeys, or sub-labels) SHALL NOT be annotated and SHALL NOT be concatenated into text labels. The geometric center of the tight character box serves directly as the target geometric center for downstream coordinate localization.

#### Scenario: Tight Text-Region Mode annotation parsing
- **WHEN** raw target scene images are annotated under Tight Text-Region Mode
- **THEN** each polygon bounds the tight text or symbol glyph with padding rather than the physical/virtual keycap, its label records the primary key character, and secondary superscripts are excluded from the recognition label to avoid multi-character CTC confusion.

#### Scenario: Fine-Grained Dual-Target Mode annotation parsing
- **WHEN** raw target scene images are annotated under Fine-Grained Dual-Target Mode
- **THEN** separate bounding boxes are created for the primary character and the secondary superscript, and cropped patches for each are fed independently into the recognition training pipeline.

#### Scenario: Borderless Candidate and Symbol Panel Mode annotation parsing
- **WHEN** raw industrial camera images of borderless candidate bars or symbol panels are annotated under Borderless Mode
- **THEN** each bounding box tightly wraps only the individual symbol or candidate word glyphs without inventing virtual key borders, auxiliary index numbers/superscripts are omitted from the label, and the calculated geometric center maps accurately to the target touch coordinate.

### Requirement: Non-Text Symbol and Functional Icon Tokenization
The system SHALL support mapping non-text visual icons (including Shift, Backspace/Delete, Enter/Return, Space bar, Microphone, Settings, and Lock) into standardized dictionary tokens.

#### Scenario: Unicode-based icon tokenization
- **WHEN** an icon key is annotated using standard Unicode glyphs (`⇧` for Shift, `⌫` for Backspace, `↵` for Enter, `␣` for Space)
- **THEN** the dictionary builder includes the exact Unicode code point and the recognition pipeline maps the icon patch to this character.

#### Scenario: Tag-based icon tokenization
- **WHEN** an icon key is annotated using semantic bracketed tags (`<shift>`, `<del>`, `<enter>`, `<space>`, `<mic>`)
- **THEN** the dataset converter replaces the tag with a dedicated mapped private-use Unicode character or single-character code point prior to dictionary lookup, ensuring compatibility with character-level CTC loss.

### Requirement: Local PPOCRLabel Tool Deployment and Launcher
The system SHALL provide a local deployment of PaddleOCR's official graphical annotation tool PPOCRLabel inside the project's Python virtual environment (`.venv`), along with a Windows one-click launcher script that pre-configures project paths, display fonts, and candidate character sets.

#### Scenario: Installing annotation tool dependencies
- **WHEN** the user executes the annotation environment installation step
- **THEN** the system installs `PPOCRLabel` and `PyQt5` into the project `.venv` without corrupting existing `paddlepaddle-gpu`, `paddleocr`, or `paddlex` packages.

#### Scenario: Launching PPOCRLabel with project configuration
- **WHEN** the user runs `scripts\run_label.bat`
- **THEN** the system launches PPOCRLabel in graphical mode, automatically points to or configures default image and label output directories, and loads `configs\rec\keyboard_dict.txt` as the reference dictionary.

### Requirement: Non-Text Special Symbol Annotation Standardization
The system SHALL enforce standardized single-character Unicode mappings for non-text keyboard visual icons, geometric marks, and functional keys during annotation, ensuring that every annotated label strictly matches characters defined in `configs/rec/keyboard_dict.txt`.

#### Scenario: Standard mapping for functional key icons
- **WHEN** the annotator labels non-text functional keys on soft keyboards
- **THEN** Shift/Caps is labeled as `⇧`, Backspace/Delete is labeled as `⌫`, Enter/Return is labeled as `↵`, Space bar is labeled as `␣`, Microphone/Voice is labeled as `🎤`, Hide/Dismiss keyboard is labeled as `∨`, and Clear/Close is labeled as `✕`.

#### Scenario: Standard mapping for directional and geometric symbols
- **WHEN** the annotator labels directional arrows or geometric indicator symbols
- **THEN** arrow keys are labeled with standard Unicode arrows (`←`, `↑`, `→`, `↓`), and geometric shapes are labeled using exact matching symbols (`■`, `□`, `▲`, `△`, `◆`, `◇`, `○`, `◎`, `●`, `★`, `☆`).

#### Scenario: Strict conformance to dictionary vocabulary
- **WHEN** an annotation contains any character or symbol outside the 232 characters defined in `configs/rec/keyboard_dict.txt`
- **THEN** the validation system detects the out-of-vocabulary character, reports its Unicode code point, image filename, and box coordinates, and rejects dataset export until resolved.

### Requirement: Dataset Annotation Verification and Export Pipeline
The system SHALL provide an automated validation and conversion tool (`scripts/verify_and_convert_annotations.py`) that checks the 30 images in `exampledata/` for annotation completeness, enforces the Tight Glyph Bounding Principle (Tight Text-Region Mode), verifies 100% dictionary membership, and exports standard PaddleOCR DB detection and PP-OCRv6 recognition training formats.

#### Scenario: Automated OOV detection and verification
- **WHEN** the annotation verification command is executed against `exampledata/Label.txt`
- **THEN** the script scans every bounding box text label, checks against `configs/rec/keyboard_dict.txt`, and reports 0 OOV errors before allowing dataset generation.

#### Scenario: Exporting standardized detection and recognition datasets
- **WHEN** verification succeeds and export is triggered
- **THEN** the tool produces polygon labels formatted for DB text detection (`train_det.txt`), crops individual character and keycap image patches into a target directory, and produces line-by-line recognition labels (`train_rec.txt`).

#### Scenario: Annotation completeness on 30 example images
- **WHEN** the full set of 30 images in `exampledata/` is processed
- **THEN** every image has at least one valid annotated bounding box in `Label.txt`, with all keycaps adhering to the tight glyph boundary rule.

### Requirement: CTC Non-Blank Peak Recovery Decoding
The system SHALL provide a standardized CTC Non-Blank Peak Recovery post-processing mechanism across all evaluation, visualization, and production inference scripts to eliminate blank collapse on small isolated characters and punctuation.

#### Scenario: Recovering empty blank CTC predictions on single-character keys
- **WHEN** standard CTC greedy decoding (`argmax` over time steps) produces an empty string for an isolated keycap crop
- **THEN** the decoder searches the temporal sequence matrix across non-blank class indices (\(c > 0\)), finds the maximum activation $\hat{c} = \arg\max_{c > 0} \max_t P(c, t)$, and outputs the corresponding character token if the peak probability exceeds the activation threshold (0.005), restoring valid punctuation and symbol recognition.

#### Scenario: Preserving standard sequence decoding on multi-character keys
- **WHEN** standard CTC greedy decoding produces a non-empty sequence containing one or more characters
- **THEN** the decoder preserves the greedy collapsed sequence unchanged, ensuring multi-character words and combinations are not altered by the single-character fallback.
