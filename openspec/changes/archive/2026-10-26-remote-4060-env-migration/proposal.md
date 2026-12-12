## Why

当前项目已手动整包拷贝至具备 8GB 显存 8GB+ GPU 显卡的远程开发机（`<REMOTE_IP>` / `<REMOTE_HOST>`）的 `<REMOTE_PROJECT_DIR>` 目录，并通过 Windows 原生远程管理（WinRM + Kerberos 域认证）打通了网络控制。然而，Python `.venv` 虚拟环境包含硬编码盘符与绝对路径（原机 `<LOCAL_PROJECT_DIR>\.venv`），直接跨机器/跨盘符拷贝会导致虚拟环境失效且现有安装脚本因检测到 `.venv` 目录已存在而跳过重建；同时缺乏基于 WinRM 的增量代码/数据同步、后台脱机长时 GPU 训练调度及日志/权重回传机制，亟需一套完整的跨机迁移自愈与远程集中管控方案。

## What Changes

- **虚拟环境跨盘符/跨机器自愈重建**：升级 `scripts\setup_env.bat` 与 `scripts\install_offline.bat`，增加 `--recreate` 强制重建参数与 `.venv` 路径有效性自动校验（检测 `pyvenv.cfg` 与 `activate.bat` 中的路径是否与当前工程目录 `<REMOTE_PROJECT_DIR>` 匹配），自动清理因手动整包拷贝带来的失效 `.venv` 并重新构建适配 8GB+ GPU 的 GPU 环境。
- **WinRM 远程全生命周期管控脚本 (`scripts\remote_4060.ps1`)**：新增基于 PowerShell Remoting (WinRM + Kerberos 域认证，支持 IP/TrustedHosts 降级) 的远程管理入口，支持一键执行：
  - `init-env` / `verify`：在远程 `<REMOTE_IP>` (`<REMOTE_PROJECT_DIR>`) 上校验 Python 3.10 与 8GB+ GPU CUDA 状态，清理拷贝残留的旧 `.venv` 并完成远程环境初始化与 GPU 算子验证。
  - `sync-push` / `sync-pull`：通过 SMB/WinRM 会话实现本机 (`<LOCAL_PROJECT_DIR>`) 到远程 (`<REMOTE_PROJECT_DIR>`) 的代码、配置、预训练权重、数据集及 `packages\` 离线包增量同步（严格排除 `.venv`、`__pycache__`），以及将远程 `output\` 下的训练权重、评估报告与 OpenVINO IR 模型拉回本机。
  - `start-train-rec` / `start-train-det` / `status` / `logs` / `stop`：解决 WinRM 远程会话断开导致子进程被系统终止的问题，采用远程后台独立进程 + 标准输出/错误重定向至日志文件 (`output\logs\`) 的方式在 8GB+ GPU 上后台运行训练，并支持远程实时查看训练日志与 `nvidia-smi` 显存/功耗状态。
- **8GB+ GPU 训练与检测配置优化**：更新 `run_train_rec.bat` 与 `run_train_det.bat`，支持自动识别 8GB+ GPU 硬件或默认启用 `8g` 高通量配置 (`configs\rec\PP-OCRv6_keyboard_8g.yml`)，并提供适配 8GB 显存的 DB 检测与识别微调参数。

## Capabilities

### New Capabilities
- `remote-winrm-management`: 基于 Windows WinRM + Kerberos 的远程 GPU 开发机 (`<REMOTE_HOST>` / `<REMOTE_IP>`) 环境初始化、增量文件同步（隔离 `.venv`）、远程后台脱机训练调度、实时日志监控与模型产物回传管理能力。

### Modified Capabilities
- `keyboard-recognition-training`: 扩展本地虚拟环境管理与离线部署需求，要求环境脚本自动检测并修复跨机/跨盘符拷贝导致的 `.venv` 路径失效问题，并支持 8GB+ GPU 8GB 显存档位自动探测与默认启动。

## Impact

- **受影响脚本**：`scripts\setup_env.bat`、`scripts\install_offline.bat`、`scripts\verify_env.py`、`run_train_rec.bat`、`run_train_det.bat`
- **新增脚本**：`scripts\remote_4060.ps1`（本机发起 WinRM 远程管控与同步主脚本）、`scripts\remote_worker.ps1`（远程节点后台任务与环境自检辅助脚本）
- **受影响配置与文档**：`configs\rec\PP-OCRv6_keyboard_8g.yml`、`configs\det\PP-OCRv6_det_keyboard.yml`、`README.md`
- **目标系统环境**：本机 (`<LOCAL_PROJECT_DIR>`) 与远程 8GB+ GPU 训练机 (`<REMOTE_HOST>` / `<REMOTE_IP>` 上的 `<REMOTE_PROJECT_DIR>`)
