## Purpose

提供基于最新 PP-OCRv6 识别与 DB 检测架构的垂类密集目标检测、识别迁移微调、方向分类策略、跨机便携部署以及面向 OpenVINO 生产环境的全流程模型导出与部署验证能力。

## ADDED Requirements

### Requirement: Local Virtual Environment Management
The system SHALL support initializing, validating, and activating an isolated Python 3.10 virtual environment directly inside the project root directory without relying on system-wide Python packages.

#### Scenario: Virtual environment creation
- **WHEN** the user executes the environment setup script
- **THEN** the system creates a `.venv` directory in the project root with Python 3.10, installs PaddlePaddle with GPU acceleration support, PaddleOCR dependencies, and the OpenVINO runtime toolkit.

#### Scenario: Virtual environment validation
- **WHEN** the environment verification script is executed
- **THEN** the system outputs the Python version, PaddlePaddle version, CUDA driver/runtime status, OpenVINO runtime version, and runs a dummy tensor check on GPU.

### Requirement: Portable Packaging and Distribution
The system SHALL provide a bundle mechanism to package training scripts, configuration files, pretrained weights, and package dependencies into a relocatable format deployable to other target machines (e.g., 8GB+ GPU training laptops or dedicated servers).

#### Scenario: Generating offline deployment package
- **WHEN** the packaging script is triggered
- **THEN** the system gathers all required wheel packages or self-contained dependencies into an offline cache directory and produces an offline installation script.

#### Scenario: Deploying onto a target machine
- **WHEN** the offline installation script is executed on a target machine without direct internet access
- **THEN** the system recreates the matching virtual environment and verifies that the training pipeline can be invoked successfully.

### Requirement: Keyboard Character Dictionary Management
The system SHALL maintain a dedicated keyboard character dictionary that includes uppercase/lowercase English letters, numeric digits, standard punctuation, and Chinese/symbolic function key labels.

#### Scenario: Dictionary generation and validation
- **WHEN** the dictionary builder script is run with keyboard configuration inputs
- **THEN** the system generates a deduplicated `keyboard_dict.txt` file and validates that all characters present in the training and validation labels exist in the dictionary.

#### Scenario: Handling out-of-vocabulary characters
- **WHEN** label verification finds characters missing from `keyboard_dict.txt`
- **THEN** the system reports the missing characters, their source files, and halts training dataset compilation with a descriptive error.

### Requirement: Keyboard Dataset Preparation and Camera Simulation
The system SHALL provide both synthetic data generation simulating target scene captures and a pipeline to format real camera annotations into both DB detection and PP-OCRv6 recognition datasets.

#### Scenario: Synthetic keyboard keycap generation
- **WHEN** the data synthesis script is executed with target character counts and background styles
- **THEN** the system outputs keycap image patches containing simulated screen moiré, perspective distortion, glare, and blur, along with corresponding line annotations in `train_rec.txt`.

#### Scenario: Real camera annotation conversion
- **WHEN** exported PPOCRLabel annotation files or cropped key bounding boxes are processed by the dataset formatter
- **THEN** the system normalizes paths, crops text regions if bounding boxes are provided, produces polygon labels for DB detection (`train_det.txt`), crops single keycaps for recognition (`train_rec.txt`), and splits validation sets.

### Requirement: DB Text Detection Tuning and Fine-Tuning
The system SHALL support configuring, post-processing tuning, and fine-tuning DB text detection models specifically for isolated keycaps and small punctuation to prevent missed detections and merged bounding boxes.

#### Scenario: Tuning DB post-processing parameters for keycaps
- **WHEN** evaluating detection on full keyboard images
- **THEN** the system adjusts `min_size`, `box_thresh`, and `unclip_ratio` parameters to accurately isolate individual key boundaries.

#### Scenario: Fine-tuning DB detection model
- **WHEN** detection fine-tuning is triggered on annotated keyboard image datasets
- **THEN** the system trains the DB detector to adapt to complex screen backgrounds and outputs updated detection checkpoints.

### Requirement: PP-OCRv6 Model Transfer Fine-Tuning
The system SHALL support transfer learning fine-tuning based on the latest PP-OCRv6 text recognition architecture, supporting Tiny, Small, and Medium configurations across 5GB and 8GB VRAM hardware profiles.

#### Scenario: Starting transfer training on 5GB GPU
- **WHEN** training is started with the 5GB profile (PP-OCRv6 Small, batch size 64)
- **THEN** the system loads the pretrained `PP-OCRv6_rec` backbone, matches the custom dictionary head dimension, keeps memory usage under 4GB, and logs evaluation metrics periodically.

#### Scenario: Starting transfer training on 8GB+ GPU
- **WHEN** training is started with the 8GB profile (PP-OCRv6 Small/Medium, batch size 128+)
- **THEN** the system utilizes the additional VRAM for higher throughput and records training metrics without out-of-memory errors.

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
The system SHALL export the fine-tuned DB detection and PP-OCRv6 recognition models into OpenVINO Intermediate Representation (IR), and provide an end-to-end production inference pipeline.

#### Scenario: Exporting full pipeline to OpenVINO IR
- **WHEN** the export script is run with `--to-openvino`
- **THEN** the system compiles both DB detection and PP-OCRv6 recognition models into OpenVINO IR (`det_openvino.xml` / `rec_openvino.xml` and corresponding `.bin` files).

#### Scenario: Validating end-to-end OpenVINO runtime inference
- **WHEN** the OpenVINO pipeline processes full target scene images
- **THEN** the system executes detection, crops detected keycaps, performs recognition using the custom dictionary, and outputs key text, bounding box coordinates, and confidence scores within target industrial cycle time.
