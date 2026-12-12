# Remote WinRM Management Specification

## Purpose

提供基于 Windows 原生远程管理（WinRM + Kerberos 域认证及 NTLM 备选）的跨机工程迁移、远程 8GB+ GPU 虚拟环境初始化自愈、排除 `.venv` 的增量代码/数据同步、远程后台长时 GPU 训练启停调度、实时日志与 GPU 监控以及训练产出物（权重与 OpenVINO IR 模型）自动回传的全流程管理能力。

## Requirements

### Requirement: WinRM Remote Connectivity and Session Management
The system SHALL support establishing authenticated PowerShell Remoting (WinRM) sessions to the remote training machine (`<REMOTE_HOST>` / `<REMOTE_IP>`) using Kerberos domain authentication by hostname and falling back to IP-based NTLM authentication when specified.

#### Scenario: Connecting via Kerberos domain hostname
- **WHEN** the remote management tool is invoked targeting `<REMOTE_HOST>` in an active domain session
- **THEN** the system establishes a WinRM session using Kerberos authentication without requiring plain-text passwords and verifies the remote project path `<REMOTE_PROJECT_DIR>`.

#### Scenario: Connecting via IP fallback or explicit credentials
- **WHEN** Kerberos domain resolution is unavailable or the user specifies `<REMOTE_IP>` with `-UseIP` or `-Credential`
- **THEN** the system connects to `<REMOTE_IP>` via WinRM and reports clear diagnostic guidance if `TrustedHosts` or credentials are required.

### Requirement: Remote Environment Bootstrap and Copied Venv Self-Healing
The system SHALL remotely inspect, clean, and rebuild the Python 3.10 virtual environment at `<REMOTE_PROJECT_DIR>\.venv` on the remote machine when the `.venv` directory was copied from another machine or drive (e.g., `<LOCAL_PROJECT_DIR>\.venv`).

#### Scenario: Detecting and repairing a copied virtual environment on the remote machine
- **WHEN** the remote `init-env` action is executed on `<REMOTE_PROJECT_DIR>` containing a manually copied `.venv` from `<LOCAL_PROJECT_DIR>`
- **THEN** the system detects the mismatched `VIRTUAL_ENV` path or invalid launcher references, removes the stale `.venv` directory, creates a fresh `.venv` bound to `<REMOTE_PROJECT_DIR>\.venv`, installs all GPU dependencies (either from `packages\` offline cache or PyPI mirrors), and runs `scripts\verify_env.py` to confirm 8GB+ GPU CUDA availability.

#### Scenario: Verifying remote GPU hardware and runtime readiness
- **WHEN** the remote `verify` action is executed
- **THEN** the system queries `nvidia-smi` and executes `scripts\verify_env.py` inside `<REMOTE_PROJECT_DIR>\.venv`, reporting the 8GB+ GPU device name, total VRAM, CUDA status, and OpenVINO runtime devices.

### Requirement: Incremental Workspace Synchronization Excluding Virtual Environments
The system SHALL provide bidirectional file synchronization between the local workspace (`<LOCAL_PROJECT_DIR>`) and the remote workspace (`<REMOTE_PROJECT_DIR>` on `<REMOTE_IP>`) while strictly isolating machine-specific virtual environments.

#### Scenario: Pushing code, configs, weights, packages, and datasets to remote
- **WHEN** the user executes the `sync-push` action
- **THEN** the system incrementally transfers updated files under `configs\`, `scripts\`, `tools\`, `ppocr\`, `data\`, `weights\`, `packages\`, and root launcher scripts to `<REMOTE_PROJECT_DIR>` while excluding `.venv\`, `__pycache__\`, and `.git\`, preserving the remote machine's working `.venv`.

#### Scenario: Pulling trained checkpoints, logs, and OpenVINO models from remote
- **WHEN** the user executes the `sync-pull` action
- **THEN** the system incrementally transfers new or updated checkpoints, evaluation reports, training logs, and exported OpenVINO IR models (`.xml` and `.bin`) from `<REMOTE_PROJECT_DIR>\output\` back to local `<LOCAL_PROJECT_DIR>\output\`.

### Requirement: Detached Background GPU Training and Monitoring over WinRM
The system SHALL support launching, monitoring, and stopping long-running OCR recognition and detection training jobs on the remote 8GB+ GPU machine without termination when the local WinRM client disconnects.

#### Scenario: Starting detached 8GB recognition or detection training remotely
- **WHEN** the user triggers `start-train-rec` (defaulting to the `8g` 8GB+ GPU profile) or `start-train-det` via the remote management script
- **THEN** the system spawns a detached background process on `<REMOTE_IP>` under `<REMOTE_PROJECT_DIR>`, records its process ID (PID) in `output\logs\`, redirects standard output and error streams to a timestamped log file, and returns control immediately to the local terminal.

#### Scenario: Monitoring remote training status, logs, and GPU telemetry
- **WHEN** the user executes the `status` or `logs` action
- **THEN** the system queries the remote machine via WinRM and displays whether the training process is active, current GPU utilization and VRAM consumption from `nvidia-smi`, and the latest lines from the training log file.

#### Scenario: Stopping an active remote training job
- **WHEN** the user executes the `stop-train` action
- **THEN** the system terminates the recorded remote training process tree cleanly and confirms that GPU memory on `<REMOTE_IP>` has been released.
