## Context

当前工程的目标区域标注环境依赖本机 `.venv`（绑定了 `<LOCAL_PROJECT_DIR>\.venv` 路径与 `C:\Users\<USER>\AppData\Local\Programs\Python\Python310` 基础解释器），且 `.venv` 中安装了超过 2.5GB 的 `paddlepaddle-gpu`、`paddlex`、`modelscope` 等训练与在线模型拉取依赖。此外，早期的 `PPOCRLabel` 防闪退修改直接写在 `.venv\Lib\site-packages\PPOCRLabel\PPOCRLabel.py` 中（将 `self.ocr` 与 `self.text_recognizer` 置为 `None`），不仅未能源码化管理，而且导致 GUI 内的“自动标注”和“重新识别”功能不可用。

与此同时，工程已完成了垂类专属 PP-OCRv6 检测与识别模型的训练及 OpenVINO IR 导出（位于 `output/inference/det/det_openvino.xml` 和 `output/inference/rec/rec_openvino.xml`）。将这套轻量级 OpenVINO 推理能力嵌入绿色版 `PPOCRLabel`，即可打造一个纯 CPU 离线运行、免安装、自带智能预标注的完整标注发行包。

## Goals / Non-Goals

**Goals:**
- 构建 `release/keyboard_annotation_offline_bundle/` 及其压缩包 `release/keyboard_annotation_offline_bundle.zip`，实现目标无网 Windows 电脑“解压即用、零安装”。
- 彻底剥离 `PPOCRLabel` 对 `paddlepaddle` 和 `paddleocr`/`paddlex` 的运行时依赖，避免断网环境下的模型下载阻塞与数 GB 体积膨胀。
- 开发 `OpenVINOKeyboardOCR` 适配器并集成至固化版 `PPOCRLabel` 源码，使 GUI 内的“自动标注 (`Ctrl+Shift+R`)”与“重新识别”直接调用本地 OpenVINO 垂类专属模型。
- 默认打包 30 张 `exampledata/` 样例图及标注文件、SOP 文档与一键批处理脚本（启动 GUI、批量预标注、字典校验与训练切片导出）。

**Non-Goals:**
- 不在离线标注包中打包模型训练环境（`paddlepaddle-gpu`、CUDA 动态库及训练脚本不在标注包范围内）。
- 不修改主工程用于训练的 `.venv` 环境结构。

## Decisions

### 1. 采用“独立精简 Python 3.10 运行时 (`python_env/`)”而非 Wheel 离线重装或 PyInstaller 单文件
- **原因**：
  - 相比 `install_offline.bat + wheels`：无网标注机通常未安装 Python 3.10，且缺乏管理员权限安装系统软件；内置绿色 `python_env/` 可做到真正的零前置依赖。
  - 相比 `PyInstaller`：PyQt5 + OpenVINO + Shapely 动态库众多，PyInstaller 打包易出现平台插件（`qwindows.dll`）或 OpenVINO CPU 插件寻址失败；而绿色 `python_env/` 目录保留完整标准结构，且 `configs/keyboard_dict.txt` 与 Python 脚本明文可查、易于维护。
- **实现方式**：
  - 由构建脚本 `scripts/build_annotation_bundle.py` 从本机 Python 3.10 复制核心运行时文件（`python.exe`、`pythonw.exe`、`python310.dll`、`vcruntime*.dll`、`DLLs/`、`Lib/` 标准库，排除全局 `site-packages`），并在 `python_env/Lib/site-packages` 中仅拷入标注与 OpenVINO 推理所需的白名单包（`PyQt5`、`PyQt5_Qt5`、`PyQt5_sip`、`cv2`、`numpy`、`PIL`、`openvino`、`shapely`、`pyclipper`、`openpyxl`、`et_xmlfile` 及基础工具库）。

### 2. 源码固化 `PPOCRLabel` 并通过 `OpenVINOKeyboardOCR` 适配器替换 `PaddleOCR`
- **原因**：
  - 原生 `PPOCRLabel` 顶层导入 `import paddle` 与 `from paddleocr import PaddleOCR, PPStructureV3, TextRecognition, TextDetection`，不仅强绑定重型框架，还会触发在线模型检查。
- **实现方式**：
  - 将 `PPOCRLabel` 抽取到便携包 `app/PPOCRLabel/` 下，新增 `app/PPOCRLabel/libs/openvino_ocr.py`，提供三个兼容类：
    1. `OpenVINOKeyboardOCR.predict(img)`：执行 OpenVINO DB 检测（640x640 输入 + `DBPostProcess(thresh=0.25, box_thresh=0.40, unclip_ratio=1.4)`）+ 行列几何排序 + OpenVINO PP-OCRv6 识别（48x160 输入 + CTC 解码 + `⌫`/`↵`/`⇧`/`␣`/`🎤` 功能键启发式纠偏），返回 `[{"rec_polys": [...], "rec_texts": [...], "rec_scores": [...]}]`，无缝对接 `AutoDialog.Worker`。
    2. `OpenVINOKeyboardRecognizer.predict(img_crop)`：对单个裁剪框执行 OpenVINO 识别推理，返回 `[{"rec_text": text, "rec_score": score}]`，无缝对接 `MainWindow.reRecognition` 与 `MainWindow.singleRerecognition`。
    3. `OpenVINOKeyboardDetector.predict(img_crop)`：对区域裁剪图执行 OpenVINO DB 检测，返回 `[{"dt_polys": polys}]`。

### 3. 纯相对路径与批处理入口设计
- 根目录提供三个直观的中文批处理脚本：
  - `1_启动标注工具.bat`：通过 `%~dp0` 动态解析当前便携包根目录，设置 `PYTHONPATH=%~dp0app`，调用 `python_env\python.exe app\scripts\launch_label.py`，默认打开 `%~dp0exampledata` 并配置 Windows 符号字体。
  - `2_一键预标注图片.bat`：支持拖拽文件夹到脚本上或默认对 `exampledata/` 执行批量 OpenVINO 预标注。
  - `3_校验并导出数据集.bat`：调用 `app\scripts\verify_and_convert_annotations.py` 对 `exampledata/Label.txt` 进行 232 字字典闭包验证并导出 `exampledata/dataset/`。

## Risks / Trade-offs

- **[Risk] 目标无网电脑缺失 VC++ 运行库 DLL 或 Qt 平台插件加载失败** → **Mitigation**：在 `python_env/` 中完整携带 `vcruntime140.dll`、`vcruntime140_1.dll`、`msvcp140.dll`，并在 `launch_label.py` 启动前自动设置 `QT_QPA_PLATFORM_plugin_path` 指向 `python_env/Lib/site-packages/PyQt5/Qt5/plugins/platforms`。
- **[Risk] `PPOCRLabel` 使用 `QSettings` 在注册表中缓存了旧机器的绝对路径** → **Mitigation**：`launch_label.py` 在每次启动时显式用当前便携包下的 `exampledata` 绝对路径覆盖 `SETTING_LAST_OPEN_DIR` 和 `SETTING_SAVE_DIR`。
