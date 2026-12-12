## Why

为了推进目标区域识别模型在真实工业与移动端场景下的迁移微调与生产验证，需要对 `exampledata/` 目录中的 30 张真实相机采集的目标图像进行高质量检测框与文本识别标注。目前项目已定义了 232 字符的自定义精简字典 `configs/rec/keyboard_dict.txt`，但缺乏本地一键启动的图形化半自动标注环境，且非文字类特殊符号（如回退 ⌫、回车 ↵、Shift ⇧、空格 ␣、麦克风 🎤 及方向/几何符号）缺乏在图形化工具中的标准化录入规范与自动校验工具，容易造成标注越界或与 CTC 字典失配。

部署 PaddleOCR 官方半自动标注工具 PPOCRLabel 并针对垂类密集目标场景完成 30 张样例数据的高质量标注与规范化校验，可打通从图像采集、标注、字典校验到微调训练数据集导出的关键前置闭环。

## What Changes

- **本地半自动标注环境部署**：在当前虚拟环境（`.venv` Python 3.10）中安装部署 PPOCRLabel 及 PyQt5 依赖，提供一键启动脚本 `scripts/run_label.bat`，并配置针对目标区域特征与专用字典的预置参数。
- **非文字类特殊符号标注规范落地**：明确密集字符界面非文字图标（功能键、控制键、麦克风、箭头与几何形状）到 Unicode 单字符的标准化标注规则，确保所有标注标签 100% 严格落在 `configs/rec/keyboard_dict.txt` 字典内。
- **30 张样本图像完整标注**：对 `exampledata/` 下的 30 张目标图像完成高精度的多边形/矩形检测框与文字识别标注，严格遵循“紧贴字符轮廓”（Tight Text-Region Mode，用于目标中心点精确定位，不虚构外轮廓）与“无边框面板紧凑框选”原则。
- **标注自动化校验与格式转换**：新增 `scripts/verify_and_convert_annotations.py` 脚本，自动比对标注结果与 `keyboard_dict.txt`，检测并拦截未登录字符（OOV），并一键导出 PaddleOCR 检测（`train_det.txt`）与识别（`train_rec.txt` 及切片图像）的标准格式。

## Capabilities

### Modified Capabilities

- `keyboard-recognition-training`: 扩展目标区域数据集准备流程，增加本地 PPOCRLabel 部署与一键启动支持，细化非文字特殊符号在标注工具中的录入规范，并引入标注结果与专用字典的自动化一致性验证工具链。

## Impact

- **运行依赖**：在 `.venv` 中增配 `PPOCRLabel`、`PyQt5` 及字体渲染支持。
- **辅助脚本**：新增标注启动脚本 `scripts/run_label.bat` 与校验转换脚本 `scripts/verify_and_convert_annotations.py`。
- **数据产物**：在 `exampledata/` 或输出目录生成 `Label.txt`、`fileState.txt`、裁剪小图及用于训练的 `train_det.txt` / `train_rec.txt`。
- **模型与字典**：与现有的 `PP-OCRv6_keyboard_5g.yml`、`PP-OCRv6_keyboard_8g.yml` 以及 `keyboard_dict.txt`（232 字符）无缝对接。
