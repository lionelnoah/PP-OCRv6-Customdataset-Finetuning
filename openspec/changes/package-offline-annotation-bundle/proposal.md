## Why

需要在完全没有网络且未预装 Python / CUDA 环境的办公或产线电脑上进行垂类屏幕字符界面图像标注。当前工程的 `.venv` 虚拟环境绑定了源机器绝对路径与重型 `paddlepaddle-gpu` 训练依赖，`PPOCRLabel` 的定制防闪退补丁直接存在于 `.venv` 中未工程化固化，且尚未将训练好的垂类专用 OpenVINO 模型接入 `PPOCRLabel` 的自动预标注与重新识别闭环，导致无法直接拷贝到无网裸机上开箱使用。

## What Changes

- **构建免安装绿色离线标注便携包 (`release/keyboard_annotation_offline_bundle` 及 `.zip` 发行包)**：
  - 内置独立、可任意移动路径的精简版 Python 3.10 运行时（包含 `PyQt5`、`openvino`、`opencv-python`、`Pillow`、`shapely`、`pyclipper`、`openpyxl` 等标注与 CPU 推理必需库，剔除数 GB 的 `paddlepaddle-gpu` / `paddlex` 训练冗余包）。
- **工程化固化定制版 `PPOCRLabel 3.1.6` 并接入本地 OpenVINO 垂类专用 OCR 引擎**：
  - 将定制版 `PPOCRLabel` 源码提取并固化至便携包 `app/PPOCRLabel/`，彻底移除对 `paddle` 与 `paddleocr` 在线模型下载的依赖；
  - 实现 `OpenVINOKeyboardOCR` 离线推理适配器，无缝接管 `PPOCRLabel` 的**“自动标注 (`Ctrl+Shift+R`)”**、**“重新识别”**与**“单框重新识别”**功能，直接调用本地 `det_openvino.xml`（紧贴字形 4 点框检测）与 `rec_openvino.xml`（基于 232 字 `keyboard_dict.txt` 的识别及 `⌫`、`↵`、`⇧`、`␣`、`🎤` 功能键启发式规则）。
- **默认自带示例工程数据与完整离线批处理工具链**：
  - 默认内置 `exampledata/`（30 张真实目标区域样例图及已对齐字典的 `Label.txt`、`fileState.txt`），开箱即可查看标准示例或新建标注任务；
  - 提供一键式傻瓜化批处理入口：`1_启动标注工具.bat`、`2_一键预标注图片.bat`、`3_校验并导出数据集.bat` 以及离线标注 SOP 文档；
  - 在主工程新增可重复执行的一键打包构建脚本 `scripts/build_annotation_bundle.py`，支持随时重新生成最新离线标注包。

## Capabilities

### New Capabilities
- `offline-annotation-bundle`: 免安装、零网络依赖的目标图像标注绿色便携环境打包，内置 OpenVINO 垂类专用自动预标注/重识别引擎、232 字目标区域字典闭环校验及默认 `exampledata` 样例集。

### Modified Capabilities

## Impact

- **新增构建脚本**：`scripts/build_annotation_bundle.py`（负责抽取精简 Python 运行时、封装定制版 `PPOCRLabel`、注入 OpenVINO 适配器、拷贝模型/配置/样例数据并打包 ZIP）。
- **新增发行产物**：`release/keyboard_annotation_offline_bundle/` 目录及 `release/keyboard_annotation_offline_bundle.zip`。
- **不影响现有训练与 C++ 部署流水线**：主工程 `.venv`、`tools/` 训练脚本及 `release/keyboard_ocr_openvino_cpp_bundle` 保持不变。
