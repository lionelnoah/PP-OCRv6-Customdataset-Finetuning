## MODIFIED Requirements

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

### Requirement: PP-OCRv6 Model Transfer Fine-Tuning
The system SHALL support transfer learning fine-tuning based on the latest PP-OCRv6 text recognition architecture, supporting Tiny, Small, and Medium configurations across 5GB and 8GB VRAM hardware profiles with automatic GPU VRAM profile detection.

#### Scenario: Starting transfer training on 8GB+ GPU
- **WHEN** training is started with the 8GB profile (`run_train_rec.bat 8g` or auto-detected via `run_train_rec.bat` on an 8GB+ 8GB+ GPU machine, PP-OCRv6 Small/Medium, batch size 128+)
- **THEN** the system utilizes the additional VRAM for higher throughput and records training metrics without out-of-memory errors.

#### Scenario: Starting transfer training on 5GB GPU
- **WHEN** training is started with `run_train_rec.bat 5g` or on a 5GB VRAM machine
- **THEN** the system loads the pretrained `PP-OCRv6_rec` backbone with `configs\rec\PP-OCRv6_keyboard_5g.yml` (batch size 64), matches the custom dictionary head dimension, keeps memory usage under 4GB, and logs evaluation metrics periodically.

#### Scenario: Resuming training from checkpoint
- **WHEN** training is interrupted and restarted with the `--resume` flag
- **THEN** the system restores model weights, optimizer states, and epoch counters from the latest saved checkpoint and continues training.
