## Context

当前本机工程位于 `<LOCAL_PROJECT_DIR>`（配备 5GB GPU），用户已通过 Windows 原生远程管理（WinRM + Kerberos 域认证）连通远程开发机 `<REMOTE_HOST>`（IP `<REMOTE_IP>`，配备 8GB+ GPU），并手动将整个工程目录拷贝至远程机器的 `<REMOTE_PROJECT_DIR>`。

在工程实际迁移与远程管理中存在四个核心技术障碍（动机详见 `proposal.md`）：
1. **拷贝的 `.venv` 绝对路径硬编码失效**：Python `venv` 在生成 `.venv\pyvenv.cfg`、`.venv\Scripts\activate.bat` 以及 `pip.exe` 等 PE 启动器时，硬编码了源机器路径 `<LOCAL_PROJECT_DIR>\.venv`。直接拷贝到 `<REMOTE_PROJECT_DIR>` 后，不仅 `activate.bat` 指向不存在的 `E:\` 盘，而且原 `scripts\setup_env.bat` 和 `scripts\install_offline.bat` 仅判断 `if not exist ".venv"`，导致其跳过创建步骤并直接调用损坏的 `.venv`。
2. **本机 `packages\` 离线缓存为空**：本机尚未执行 `scripts\bundle_env.bat`，因此拷贝过去的 `packages\` 目录为空；在 `<REMOTE_IP>` 上重建环境需支持直接联网镜像安装（`setup_env.bat`）或由本机打包推送 `packages\` 后离线安装（`install_offline.bat`）。
3. **WinRM 会话生命周期与长时训练冲突**：标准的 `Invoke-Command` 会话在客户端断开或命令结束时会销毁远程 `wsmprovhost.exe` 下的子进程树。OCR 识别/检测训练通常持续数十分钟至数小时，必须采用与 WinRM 会话解耦的后台进程机制（如 `Start-Process` 配合重定向日志或 WMI/Cim 独立进程）并记录 PID。
4. **Kerberos 域认证与 IP 连接的双模兼容**：当域控（DC）可达时，使用主机名 `<REMOTE_HOST>` 可直接走 Kerberos 免密认证；当网络环境切换导致域控暂不可达（如错误码 `0x80090311`）时，需支持平滑回退至 `<REMOTE_IP>`（配合 NTLM / `TrustedHosts` 或显式凭据）。

## Goals / Non-Goals

**Goals:**
- 让 `scripts\setup_env.bat` 和 `scripts\install_offline.bat` 具备跨盘符/跨机器自愈能力，自动识别并清理路径不匹配的残留 `.venv` 目录。
- 提供统一的 PowerShell 远程管控入口 `scripts\remote_4060.ps1`，支持一键完成远程环境重建、增量同步（严格排除 `.venv`）、远程 8GB+ GPU 后台脱机训练启停、实时日志/GPU 状态监控以及训练结果回传。
- 使 `run_train_rec.bat` 支持自动探测 GPU 显存（≥7GB 自动选用 `8g` 8GB+ GPU 配置），消除手动传参遗漏导致的低吞吐运行。

**Non-Goals:**
- 不引入第三方重型集群调度框架（如 Kubernetes、Slurm 或 SSH Server 改造），完全依托 Windows 原生 WinRM + SMB 机制。
- 不修改 PP-OCRv6 核心网络结构与损失函数逻辑。

## Decisions

### Decision 1: `.venv` 跨盘符/跨机器有效性自检与自愈机制
- **方案**：在 `scripts\setup_env.bat` 与 `scripts\install_offline.bat` 中，当检测到 `.venv` 目录存在时，不仅检查 `.venv\Scripts\python.exe` 是否存在，还通过读取 `.venv\Scripts\activate.bat` 中的 `VIRTUAL_ENV=` 路径（并尝试执行 `.venv\Scripts\python.exe -c "import sys; print(sys.prefix)"`）比对当前 `%PROJECT_DIR%\.venv`。若不一致、执行失败或用户传入 `--recreate`，则自动执行 `rmdir /s /q .venv` 后重新执行 `%PYTHON_CMD% -m venv .venv`。
- **理由**：彻底解决用户手动整包拷贝工程目录（含 `.venv`）到新电脑或新盘符后无法激活、且安装脚本跳过重建的痛点。
- **备选方案**：要求用户每次手动删除 `.venv`。容易遗忘且在同步脚本误操作时再次复发。

### Decision 2: WinRM 远程后台训练进程解耦方案
- **方案**：在 `scripts\remote_4060.ps1` 触发训练时，通过 `Invoke-Command` 调用远程辅助脚本 `scripts\remote_worker.ps1`（或内联命令），使用 `Invoke-CimMethod -ClassName Win32_Process -MethodName Create` 或 `Start-Process -FilePath cmd.exe -ArgumentList "/c run_train_rec.bat 8g > output\logs\train_rec.log 2>&1" -WorkingDirectory "<REMOTE_PROJECT_DIR>" -WindowStyle Hidden -PassThru`，将进程创建时间、任务类型与 PID 写入 `<REMOTE_PROJECT_DIR>\output\logs\active_train.json`。
- **理由**：`Win32_Process.Create` 创建的进程脱离 WinRM 的 `wsmprovhost.exe` 作业对象（Job Object），即使本机关闭 PowerShell 窗口或休眠，远程 `<REMOTE_IP>` 上的 8GB+ GPU 训练依然全速运行；所有输出落盘到 `output\logs\`，可随时通过 `remote_4060.ps1 -Action logs` 查看。
- **备选方案**：使用 `Invoke-Command -InDisconnectedSession`。虽然原生支持，但断连会话受限于 WinRM 会话超时配额（`IdleTimeout`），长时间训练后会话可能被系统回收。

### Decision 3: 排除 `.venv` 的高效增量文件同步策略
- **方案**：`scripts\remote_4060.ps1` 的 `sync-push` 与 `sync-pull` 优先使用基于 WinRM `PSSession` 的增量哈希比对传输（`Copy-Item -ToSession` / `-FromSession`）或 SMB 共享（`\\<REMOTE_HOST>\<REMOTE_SHARE>` 下调用 `robocopy /MIR /XD .venv __pycache__ .git output`）。当 SMB 445 端口可达时优先走 `robocopy` 以获得极速大文件（如 `weights\`、`packages\`、`data\`）吞吐；当仅 WinRM 5985 端口可达时自动回退至 `Copy-Item -ToSession` / `-FromSession`。
- **理由**：兼顾域内高速文件传输与纯 WinRM 通道兼容性，且在脚本层面强制将 `.venv` 列入黑名单，防止本机 `E:\` 盘的 `.venv` 再次覆盖远程 `D:\` 盘的 `.venv`。

### Decision 4: Kerberos 域主机名优先 + IP 降级诊断
- **方案**：默认连接目标设为 `<REMOTE_HOST>`（使用当前域登录凭据自动走 Kerberos），同时提供 `-ComputerName <REMOTE_IP>` 与 `-Credential` 参数。当检测到 `0x80090311`（域控不可用）时，脚本自动提示或尝试切换 IP + 域账户凭据连接。

## Risks / Trade-offs

- **[Risk] 远程机器 `<REMOTE_PROJECT_DIR>` 下已存在从本机拷贝的损坏 `.venv`** → **Mitigation**: `init-env` 步骤会显式校验并自动删除指向 `<LOCAL_PROJECT_DIR>\.venv` 的残留目录，确保在 `<REMOTE_PROJECT_DIR>` 下全新生成 `.venv`。
- **[Risk] 远程 8GB+ GPU 的 CUDA 驱动版本与 `paddlepaddle-gpu==2.6.2` 默认安装包匹配问题** → **Mitigation**: 8GB+ GPU 为 Ada Lovelace 架构（Compute Capability 8.9），要求 CUDA 11.8 或 12.x。`setup_env.bat` 与 `verify_env.py` 会检测 `nvidia-smi` 的驱动 CUDA 版本并验证 GPU Tensor 乘法运算，确保算子正常执行。
- **[Risk] 重复启动多个训练任务导致 8GB 显存 OOM** → **Mitigation**: `remote_4060.ps1` 在启动新训练任务前会检查 `active_train.json` 中的 PID 是否仍在运行，若存在活动训练进程则拒绝重复启动并提示用户先查看状态或停止旧任务。

## Migration Plan

1. **第一阶段：更新本机脚本与配置**（执行 `/opsx-apply` 时完成）
   - 升级 `scripts\setup_env.bat`、`scripts\install_offline.bat`、`scripts\verify_env.py`、`run_train_rec.bat`。
   - 创建 `scripts\remote_4060.ps1`。
2. **第二阶段：同步更新后的脚本至 `<REMOTE_IP>`**
   - 运行 `.\scripts\remote_4060.ps1 -Action sync-push` 将最新脚本与配置同步到 `<REMOTE_HOST>` 的 `<REMOTE_PROJECT_DIR>`（跳过 `.venv`）。
3. **第三阶段：在 `<REMOTE_IP>` 上重建并验证 `.venv`**
   - 运行 `.\scripts\remote_4060.ps1 -Action init-env` 清理远程残留的旧 `.venv`，构建绑定到 `<REMOTE_PROJECT_DIR>\.venv` 的虚拟环境并验证 8GB+ GPU 加速通过。
4. **第四阶段：远程启动 8GB+ GPU 训练与结果回传**
   - 运行 `.\scripts\remote_4060.ps1 -Action start-train-rec` 启动 8GB 档位训练，`.\scripts\remote_4060.ps1 -Action logs` 查看实时进度，训练完成后运行 `.\scripts\remote_4060.ps1 -Action sync-pull` 拉回模型权重。
