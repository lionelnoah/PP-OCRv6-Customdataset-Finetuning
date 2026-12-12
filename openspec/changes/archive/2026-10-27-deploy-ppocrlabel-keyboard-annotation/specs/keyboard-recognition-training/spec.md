## ADDED Requirements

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
