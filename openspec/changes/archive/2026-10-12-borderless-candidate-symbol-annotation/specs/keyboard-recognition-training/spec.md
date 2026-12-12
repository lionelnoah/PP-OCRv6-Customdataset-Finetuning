## MODIFIED Requirements

### Requirement: Keyboard Dataset Preparation and Camera Simulation
The system SHALL provide both synthetic data generation simulating target scene captures and a pipeline to format real camera annotations into DB detection and PP-OCRv6 recognition datasets adhering to standardized small character and icon handling rules, supporting both physical button keycaps and borderless candidate/symbol panels.

#### Scenario: Synthetic keyboard keycap generation
- **WHEN** the data synthesis script is executed with target character counts and background styles
- **THEN** the system outputs keycap image patches containing simulated screen moiré, perspective distortion, glare, blur, and dual-layer compound characters, along with corresponding line annotations in 	rain_rec.txt.

#### Scenario: Real camera annotation conversion
- **WHEN** exported PPOCRLabel or AnyLabeling annotation files are processed by the dataset formatter
- **THEN** the system normalizes paths, crops text regions according to 4-point bounding polygons, produces polygon labels for DB detection (	rain_det.txt), crops single keycaps for recognition (	rain_rec.txt), resolves icon tokens, filters ignored regions, and splits training and validation sets.

#### Scenario: Borderless candidate and symbol panel annotation conversion
- **WHEN** real camera annotations containing borderless symbol panels or candidate word bars are processed
- **THEN** the system extracts tight character bounding polygons without requiring artificial button boundaries, excludes omitted secondary sub-characters, and crops individual symbol patches for recognition training.

### Requirement: DB Text Detection Tuning and Fine-Tuning
The system SHALL support configuring, post-processing tuning, and fine-tuning DB text detection models specifically for isolated keycaps, borderless symbol panels, and small isolated punctuation marks to prevent missed detections and merged bounding boxes.

#### Scenario: Tuning DB post-processing parameters for keycaps
- **WHEN** evaluating detection on full keyboard images
- **THEN** the system adjusts min_size, ox_thresh, and unclip_ratio parameters to accurately isolate individual key boundaries.

#### Scenario: Tuning DB detection for small punctuation on borderless panels
- **WHEN** evaluating detection on borderless symbol selector pages containing tiny punctuation (，, 。, 、, ·, ', )
- **THEN** the system configures DB post-processing thresholds (min_size reduced to 3-5 pixels, ox_thresh adjusted between 0.50 and 0.55) so that small isolated punctuation marks are successfully retained without false filtering or merging adjacent symbols.

#### Scenario: Fine-tuning DB detection model
- **WHEN** detection fine-tuning is triggered on annotated keyboard image datasets
- **THEN** the system trains the DB detector to adapt to complex screen backgrounds and outputs updated detection checkpoints.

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
