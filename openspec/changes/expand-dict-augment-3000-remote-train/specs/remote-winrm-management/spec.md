## MODIFIED Requirements

### Requirement: WinRM Remote Connectivity and Session Management
The system SHALL support establishing authenticated PowerShell Remoting (WinRM) and SMB sessions to the remote training machine (`<REMOTE_HOST>` / `<REMOTE_IP>`, migrated from legacy IP `<REMOTE_IP>`) using Kerberos domain authentication by hostname and falling back to IP-based NTLM authentication when specified or when domain resolution is unavailable.

#### Scenario: Connecting via Kerberos domain hostname
- **WHEN** the remote management tool is invoked targeting `<REMOTE_HOST>` in an active domain session
- **THEN** the system establishes a WinRM/SMB session using Kerberos authentication without requiring plain-text passwords and verifies the remote project path `<REMOTE_PROJECT_DIR>`.

#### Scenario: Connecting via IP fallback or explicit credentials
- **WHEN** Kerberos domain resolution is unavailable or the user specifies `<REMOTE_IP>` (default fallback IP) with `-UseIP` or `-Credential`
- **THEN** the system connects to `<REMOTE_IP>` via SMB/WinRM and reports clear diagnostic guidance referencing `<REMOTE_IP>` if `TrustedHosts` or credentials are required.

### Requirement: Incremental Workspace Synchronization Excluding Virtual Environments
The system SHALL provide bidirectional file synchronization between the local workspace (`<LOCAL_PROJECT_DIR>`) and the remote workspace (`<REMOTE_PROJECT_DIR>` on `<REMOTE_IP>`) capable of transferring the full 3,000-image dataset while strictly isolating machine-specific virtual environments and excluding redundant archive files.

#### Scenario: Pushing code, configs, weights, packages, and datasets to remote
- **WHEN** the user executes the `sync-push` action after generating the 3,000-image dataset
- **THEN** the system incrementally transfers updated files under `configs\`, `scripts\`, `tools\`, `ppocr\`, `data\`, `exampledata\`, `weights\`, `packages\`, and root launcher scripts to `<REMOTE_PROJECT_DIR>` on `<REMOTE_IP>` while excluding `.venv\`, `__pycache__\`, `.git\`, and compressed archive blobs (`*.rar`, `*.zip`), ensures regenerated dataset directories do not retain stale orphaned crops on the remote machine, and preserves the remote machine's working `.venv`.

#### Scenario: Pulling trained checkpoints, logs, and OpenVINO models from remote
- **WHEN** the user executes the `sync-pull` action
- **THEN** the system incrementally transfers new or updated checkpoints (`output\rec_finetune_v2\`, `output\det_finetune_v2\`), evaluation reports, training logs, and exported OpenVINO IR models (`.xml` and `.bin`) from `<REMOTE_PROJECT_DIR>\output\` on `<REMOTE_IP>` back to local `<LOCAL_PROJECT_DIR>\output\`.

### Requirement: Detached Background GPU Training and Monitoring over WinRM
The system SHALL support launching, monitoring, and stopping long-running OCR recognition and detection training jobs (including explicit `v2` profile selection for both recognition and detection) on the remote 8GB+ GPU machine (`<REMOTE_IP>`) without termination when the local WinRM client disconnects.

#### Scenario: Starting detached 8GB recognition or detection training remotely
- **WHEN** the user or sequential orchestrator triggers `start-train-rec` or `start-train-det` (supporting `-Profile v2` as well as `8g` on 8GB+ GPU) via the remote management tool
- **THEN** the system spawns a detached background process on `<REMOTE_IP>` under `<REMOTE_PROJECT_DIR>` with the selected profile passed to the launcher script, records its process ID (PID) in `output\logs\active_train.json`, redirects standard output and error streams to a timestamped log file, and returns control immediately to the local terminal.

#### Scenario: Monitoring remote training status, logs, and GPU telemetry
- **WHEN** the user executes the `status` or `logs` action
- **THEN** the system queries `<REMOTE_IP>` via WinRM/SMB and displays whether the training process is active, current GPU utilization and VRAM consumption from `nvidia-smi`, and the latest lines from the training log file.

#### Scenario: Stopping an active remote training job
- **WHEN** the user executes the `stop-train` action
- **THEN** the system terminates the recorded remote training process tree cleanly and confirms that GPU memory on `<REMOTE_IP>` has been released.
