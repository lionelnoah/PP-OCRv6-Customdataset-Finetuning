## 1. 虚拟环境跨机/跨盘符自愈与 8GB+ GPU 档位自动识别

- [x] 1.1 升级 `scripts\setup_env.bat` 与 `scripts\install_offline.bat`，支持 `--recreate` 参数及 `.venv` 路径一致性校验（当检测到 `.venv` 指向旧路径如 `<LOCAL_PROJECT_DIR>\.venv` 或启动器失效时自动清理重建），并通过模拟路径不匹配的 `.venv` 测试验证自动重建成功。
- [x] 1.2 增强 `scripts\verify_env.py`，新增虚拟环境路径归属校验（确认 `sys.executable` 位于当前工程根目录 `.venv` 下）及 GPU 显存档位建议输出（检测 ≥7.5GB 显存提示推荐 `8g` 配置），运行 `python scripts\verify_env.py` 验证通过。
- [x] 1.3 升级 `run_train_rec.bat`，在未显式传入 `5g`/`8g`/`cpu` 参数时通过 `nvidia-smi` 自动探测显存容量（若显存 ≥7000 MiB 自动选择 `configs\rec\PP-OCRv6_keyboard_8g.yml`，否则回退至 `5g` 配置），并通过命令行干跑验证配置选择逻辑。

## 2. WinRM 远程管控与增量同步工具 (`scripts\remote_4060.ps1`)

- [x] 2.1 创建 `scripts\remote_4060.ps1` 核心连接模块，默认使用 `<REMOTE_HOST>`（Kerberos 域认证）并支持 `-ComputerName <REMOTE_IP>` / `-Credential` 备选连接，支持 `ping`/`verify` 动作探测远程 `<REMOTE_PROJECT_DIR>` 目录、Python 3.10 与 8GB+ GPU GPU 状态。
- [x] 2.2 在 `scripts\remote_4060.ps1` 中实现 `init-env` 动作，支持远程清理从 `E:\` 盘拷贝过去的失效 `.venv`，在 `<REMOTE_PROJECT_DIR>` 下自动调用离线或在线安装脚本重建 `.venv` 并执行 `scripts\verify_env.py` 校验 8GB+ GPU CUDA 算子。
- [x] 2.3 在 `scripts\remote_4060.ps1` 中实现 `sync-push` 与 `sync-pull` 动作，支持将本机代码、配置、数据集、权重及 `packages\` 增量同步至远程 `<REMOTE_PROJECT_DIR>`（强制排除 `.venv`、`__pycache__`、`.git`），以及将远程 `output\` 下的训练权重、评估报告与 OpenVINO IR 模型拉回本机。
- [x] 2.4 在 `scripts\remote_4060.ps1` 中实现 `start-train-rec`、`start-train-det`、`status`、`logs` 与 `stop-train` 动作，使用脱离 WinRM 会话生命周期的后台独立进程（`Win32_Process.Create`）启动训练，将日志输出至 `output\logs\` 并在 `active_train.json` 中记录 PID，验证断开会话后训练进程持续运行且可通过 `logs`/`status` 实时监控。

## 3. 文档与迁移操作指南更新

- [x] 3.1 更新 `README.md` 中的跨机迁移与远程 8GB+ GPU (`<REMOTE_IP>`) 管控章节，补充手工整包拷贝后的 `.venv` 修复说明及 `scripts\remote_4060.ps1` 全流程操作命令示例，并运行 `openspec validate remote-4060-env-migration --strict` 验证所有规划工件通过。
