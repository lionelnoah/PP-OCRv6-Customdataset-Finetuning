## MODIFIED Requirements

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

### Requirement: OpenVINO Production Pipeline Export and Deployment
The system SHALL export the fine-tuned DB detection and PP-OCRv6 recognition models into OpenVINO Intermediate Representation (IR), integrate CTC Non-Blank Peak Recovery decoding into the runtime pipeline, and achieve an end-to-end full key recognition accuracy $\ge 90\%$ on the standard benchmark dataset within target cycle times.

#### Scenario: Exporting full pipeline to OpenVINO IR
- **WHEN** the export script is run with `--to-openvino`
- **THEN** the system compiles both DB detection and PP-OCRv6 recognition models into OpenVINO IR (`det_openvino.xml` / `rec_openvino.xml` and corresponding `.bin` files) supporting `[1, 3, 48, 160]` recognition inputs.

#### Scenario: Validating end-to-end OpenVINO runtime inference
- **WHEN** the OpenVINO pipeline processes full target scene images using CTC Non-Blank Peak Recovery decoding
- **THEN** the system executes detection, crops detected keycaps, performs recognition using the custom dictionary with peak recovery fallback, and outputs key text, bounding box coordinates, and confidence scores, achieving $\ge 90\%$ end-to-end key recognition accuracy across 906 benchmark targets within 300 ms per image.

## ADDED Requirements

### Requirement: CTC Non-Blank Peak Recovery Decoding
The system SHALL provide a standardized CTC Non-Blank Peak Recovery post-processing mechanism across all evaluation, visualization, and production inference scripts to eliminate blank collapse on small isolated characters and punctuation.

#### Scenario: Recovering empty blank CTC predictions on single-character keys
- **WHEN** standard CTC greedy decoding (`argmax` over time steps) produces an empty string for an isolated keycap crop
- **THEN** the decoder searches the temporal sequence matrix across non-blank class indices (\(c > 0\)), finds the maximum activation $\hat{c} = \arg\max_{c > 0} \max_t P(c, t)$, and outputs the corresponding character token if the peak probability exceeds the activation threshold (0.005), restoring valid punctuation and symbol recognition.

#### Scenario: Preserving standard sequence decoding on multi-character keys
- **WHEN** standard CTC greedy decoding produces a non-empty sequence containing one or more characters
- **THEN** the decoder preserves the greedy collapsed sequence unchanged, ensuring multi-character words and combinations are not altered by the single-character fallback.
