## Purpose

提供一套免安装、零网络依赖、可跨任意盘符与路径直接运行的垂类屏幕字符界面图像标注便携包（包含独立 Python 运行时、OpenVINO 垂类专用自动预标注与重识别引擎、定制化 PPOCRLabel GUI、默认样例数据及字典闭环校验导出工具）。

## ADDED Requirements

### Requirement: Zero-Install Relocatable Offline Runtime
系统 SHALL 生成一个自包含的离线标注目录及压缩包（`release/keyboard_annotation_offline_bundle` 与 `.zip`），内置独立 Python 3.10 运行时及 GUI/推理依赖库，在未安装 Python、无管理员权限且完全断网的 Windows 电脑上解压至任意盘符或目录后可直接启动标注工具。

#### Scenario: Launch annotation GUI on an offline bare Windows machine
- **WHEN** 用户在无网络连接且未安装 Python 的电脑上将便携包解压至任意路径（如桌面或 U 盘），并双击运行 `1_启动标注工具.bat`
- **THEN** 系统使用便携包内置的 `python_env/python.exe` 启动 `PPOCRLabel v3.1.6` 图形界面，不发起任何外部网络请求，也不依赖系统环境变量中的 Python 或 CUDA 驱动

### Requirement: Built-in OpenVINO Keyboard Auto-Annotation and Re-Recognition
便携包 SHALL 内置已训练的垂类专属 OpenVINO 检测模型（`det_openvino.xml/.bin`）与识别模型（`rec_openvino.xml/.bin`），并通过本地 OpenVINO 推理适配器接管 `PPOCRLabel` 的“自动标注”与“重新识别”功能，同时提供批量预标注入口 `2_一键预标注图片.bat`。

#### Scenario: In-GUI automatic annotation on unchecked images
- **WHEN** 用户在 `PPOCRLabel` 界面中点击“自动标注”（或按下 `Ctrl+Shift+R`）
- **THEN** 系统调用本地 OpenVINO CPU 检测与识别模型对未复核图片生成紧贴字符轮廓的 4 点检测框及符合 `keyboard_dict.txt` 的识别文本（包括 `⌫`、`↵`、`⇧`、`␣`、`🎤` 等功能图标），不会因类别数不匹配或断网发生闪退

#### Scenario: In-GUI single-box or full-image re-recognition
- **WHEN** 用户在画布上手工绘制或调整检测框后点击“重新识别”
- **THEN** 系统裁剪对应检测框图像并调用本地 OpenVINO 目标区域识别模型推理，将预测出的字典内字符及置信度直接填入当前框标签

#### Scenario: Batch offline pre-annotation via batch script
- **WHEN** 用户双击运行 `2_一键预标注图片.bat`（或传入指定图片目录）
- **THEN** 系统遍历目标目录中的目标图像，使用本地 OpenVINO 模型完成检测与识别，并输出标准的 `Label.txt` 与 `fileState.txt`

### Requirement: Default Bundled Example Dataset and Workspace Auto-Load
便携包 SHALL 默认包含完整的 `exampledata/` 样例数据集（30 张目标图片以及对应的 `Label.txt` 和 `fileState.txt`），并在启动 GUI 时默认自动加载该工作目录与项目专属的 232 字目标区域字典 `configs/rec/keyboard_dict.txt`。

#### Scenario: First launch default workspace loading
- **WHEN** 用户首次解压并运行 `1_启动标注工具.bat`
- **THEN** `PPOCRLabel` 自动打开内置的 `exampledata/` 目录，加载全部 30 张样例图片及其预置标注框，并配置支持特殊符号（`⌫`、`↵`、`⇧`、`␣`、`🎤`）显示的 Windows 字体

### Requirement: Offline Dictionary Closure Verification and Dataset Export
便携包 SHALL 提供一键校验与数据集导出工具（`3_校验并导出数据集.bat`），在离线环境下对标注结果执行几何有效性检查、语义图标别名（如 `<del>`、`<shift>`、`<space>`）自动映射、232 字字典 100% 闭包校验，并导出可直接用于训练的检测与识别切片数据集。

#### Scenario: Validate and export annotated dataset offline
- **WHEN** 用户完成标注并双击运行 `3_校验并导出数据集.bat`
- **THEN** 系统校验 `Label.txt` 中所有非 `###` 字符是否 100% 属于 `keyboard_dict.txt`，输出校验报告，并在 `exampledata/dataset/`（或指定输出目录）下生成 `train_det.txt`、`train_rec.txt` 及 `crop_img/` 切片图像
