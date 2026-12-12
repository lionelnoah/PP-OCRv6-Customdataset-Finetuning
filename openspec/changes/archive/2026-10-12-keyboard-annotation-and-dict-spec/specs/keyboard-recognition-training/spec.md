## MODIFIED Requirements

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
The system SHALL provide both synthetic data generation simulating target scene captures and a pipeline to format real camera annotations into DB detection and PP-OCRv6 recognition datasets adhering to standardized small character and icon handling rules.

#### Scenario: Synthetic keyboard keycap generation
- **WHEN** the data synthesis script is executed with target character counts and background styles
- **THEN** the system outputs keycap image patches containing simulated screen moiré, perspective distortion, glare, blur, and dual-layer compound characters, along with corresponding line annotations in `train_rec.txt`.

#### Scenario: Real camera annotation conversion
- **WHEN** exported PPOCRLabel or AnyLabeling annotation files are processed by the dataset formatter
- **THEN** the system normalizes paths, crops text regions according to 4-point bounding polygons, produces polygon labels for DB detection (`train_det.txt`), crops single keycaps for recognition (`train_rec.txt`), resolves icon tokens, and splits training and validation sets.

## ADDED Requirements

### Requirement: Multi-Character and Superscript Keycap Annotation Strategy
The system SHALL support two distinct annotation policies for keycaps containing both a primary character and secondary small superscripts/sub-labels:
1. **Tight Text-Region Mode (Recommended for Automation)**: Annotate each keycap as a single cohesive unit labeled solely with its primary key value (e.g., label as `q` or `Q`, ignoring the small superscript `1`), producing a single bounding box whose geometric center corresponds directly to the physical target center.
2. **Fine-Grained Dual-Target Mode**: Annotate the primary character and the superscript character as two separate bounding boxes if downstream application logic requires distinct recognition of long-press shortcut targets.

#### Scenario: Tight Text-Region Mode annotation parsing
- **WHEN** raw target scene images are annotated under Tight Text-Region Mode
- **THEN** each keycap polygon bounds the complete physical button, its label records the primary key character, and secondary superscripts are excluded from the recognition label to avoid multi-character CTC confusion.

#### Scenario: Fine-Grained Dual-Target Mode annotation parsing
- **WHEN** raw target scene images are annotated under Fine-Grained Dual-Target Mode
- **THEN** separate bounding boxes are created for the primary character and the secondary superscript, and cropped patches for each are fed independently into the recognition training pipeline.

### Requirement: Non-Text Symbol and Functional Icon Tokenization
The system SHALL support mapping non-text visual icons (including Shift, Backspace/Delete, Enter/Return, Space bar, Microphone, Settings, and Lock) into standardized dictionary tokens.

#### Scenario: Unicode-based icon tokenization
- **WHEN** an icon key is annotated using standard Unicode glyphs (`⇧` for Shift, `⌫` for Backspace, `↵` for Enter, `␣` for Space)
- **THEN** the dictionary builder includes the exact Unicode code point and the recognition pipeline maps the icon patch to this character.

#### Scenario: Tag-based icon tokenization
- **WHEN** an icon key is annotated using semantic bracketed tags (`<shift>`, `<del>`, `<enter>`, `<space>`, `<mic>`)
- **THEN** the dataset converter replaces the tag with a dedicated mapped private-use Unicode character or single-character code point prior to dictionary lookup, ensuring compatibility with character-level CTC loss.
