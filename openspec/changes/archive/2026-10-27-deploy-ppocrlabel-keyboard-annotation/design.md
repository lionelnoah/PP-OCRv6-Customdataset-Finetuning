## Context

当前项目以垂类自定义 OCR 识别为目标，基于 PP-OCRv6 架构和自定义的 232 字符字典 `configs/rec/keyboard_dict.txt`。
在 `exampledata/` 目录中存有 30 张真实拍摄的样例目标图像（`1.png` ~ `30.png`），涵盖实体目标元素、无边框候选字栏、英文大小写、数字标点以及功能符号。
为了实现从数据准备到模型训练的闭环，需要部署官方图形化标注工具 PPOCRLabel，确立非文字特殊符号的标准录入规范，完成 30 张图像的高质量标注，并提供自动化校验与数据集导出工具。

## Goals / Non-Goals

**Goals:**
- 在现有的 `.venv`（Python 3.10）虚拟环境中安装部署 PPOCRLabel 及 PyQt5 GUI 运行支持。
- 提供一键启动脚本 `scripts/run_label.bat`，预置项目路径及 `keyboard_dict.txt` 候选字典配置。
- 确立非文字类特殊符号（功能目标元素、方向箭头、几何符号）的单字符 Unicode 映射表与标注指引，确保与现有字典 100% 对应。
- 对 `exampledata/` 内的 30 张图像完成全量标注，遵循“紧贴字符轮廓”（Tight Text-Region Mode，用于目标几何中心对齐）规范。
- 编写 `scripts/verify_and_convert_annotations.py` 自动化校验与转换脚本，拦截 OOV（未登录字符），生成标注质量报表，并输出标准 PaddleOCR 检测（`train_det.txt`）与识别（`train_rec.txt` 及切片图）训练集。

**Non-Goals:**
- 对 PPOCRLabel 工具本身源码进行深度重构或二次开发（采用官方原生模块并通过启动参数/配置与字典适配）。
- 在本变更中触发全流程模型训练（模型训练由已有任务和脚本 `run_train_rec.bat` 负责）。

## Decisions

### 1. 标注工具选型：PPOCRLabel 原生集成
- **选型**：在当前虚拟环境（`.venv`）直接安装 `pyqt5` 与 `PPOCRLabel`。
- **对比**：相比 Labelme、CVAT 或 AnyLabeling，PPOCRLabel 为 PaddleOCR 官方原生打造，支持一键调用已有的 PP-OCR 检测与识别权重进行半自动预标注（Auto Labeling），直接输出 `Label.txt` 与 `crop_img`，无需跨工具的复杂格式中转。
- **启动优化**：创建 `scripts/run_label.bat`，自动激活 `.venv` 并挂载 `exampledata` 与 `keyboard_dict.txt`。

### 2. 非文字类特殊符号的单字符 Unicode 映射规范
- **选型**：所有非文字类功能图标和特殊标记统一映射为 `configs/rec/keyboard_dict.txt` 中已收录的单字符 Unicode 码点：
  - **功能控制目标元素**：
    - 退格 / 删除目标元素 -> `⌫` (U+232B)
    - 回车 / 换行目标元素 -> `↵` (U+21B5)
    - 大小写切换 / Shift -> `⇧` (U+21E7)
    - 空格键条 -> `␣` (U+2423)
    - 麦克风 / 语音目标元素 -> `🎤` (U+1F3A4)
    - 目标区域收起 / 下拉目标元素 -> `∨` (U+2228)
    - 清空 / 关闭 / 叉号 -> `✕` (U+2715)
  - **方向与几何符号**：
    - 方向键 -> `←` (U+2190), `↑` (U+2191), `→` (U+2192), `↓` (U+2193)
    - 几何图形/指示点 -> `■`, `□`, `▲`, `△`, `◆`, `◇`, `○`, `◎`, `●`, `★`, `☆`
  - **中文功能词**：
    - 明确写有文字的目标元素（如“确定”、“搜索”、“发送”、“中/英”、“符号”等）直接标注对应的中英文字符串。
- **替代方案对比**：放弃使用 `<shift>`, `<del>`, `<enter>` 等长文本语义标签。
- **决策理由**：PP-OCRv6 识别头基于 CTC 损失与字符级预测。若使用 `<shift>` 标签，CTC 会将其拆解为 7 个字符进行对齐，在狭窄的目标元素切片图像中极易造成预测重叠和对齐崩溃；而单字符 Unicode 保证每个目标元素图像对应单一预测时间步，完全吻合 CTC 机制。

### 3. 边界框标注策略：紧贴文字轮廓模式（Tight Text-Region Mode）
- **选型**：严格执行“紧贴字形轮廓（Tight Glyph Bounding）”，外扩 2~4px 内衬边距，**严禁将整个物理键帽作为外边框**。
- **决策理由**：
  1. 物理面板或密集字符界面在目标成像采集下常常存在边框高光、反光或无边框面板融合问题；
  2. 机器人在自动化点击测试时，需要以字符字形的几何中心作为触控落点，紧凑字形外接框的几何中心与触控热点重合度最高。
  3. 对于角标（如 Q 键右上方的较小数字 1），在单目标模式下仅框选主目标元素字母 `q`，过滤微小角标，避免 CTC 多字符混乱。

### 4. 自动化校验与转换架构（`verify_and_convert_annotations.py`）
- 采用流水线式两阶段处理：
  1. **Phase 1: 格式与词表一致性严格校验（Validation Gate）**
     - 读取 `Label.txt`，验证 30 张图片是否全覆盖。
     - 解析每个标注框坐标，检查多边形有效性（点数、坐标范围、面积 > 0）。
     - 逐字符遍历标注文本，对照 `keyboard_dict.txt` 进行比对。凡出现未收录字符（如误打的空格、非标标点等），立即报错并输出具体图片、坐标与 Unicode 码点。
  2. **Phase 2: 标准数据集转换与裁剪（Export Phase）**
     - 生成检测标注文件 `dataset/train_det.txt`（包含绝对/相对路径与多边形四点坐标）。
     - 裁剪目标元素切片至 `dataset/crop_img/`，生成识别标注文件 `dataset/train_rec.txt`。
     - 输出字符覆盖率统计与类别分布报表。

## Risks / Trade-offs

- **[Risk 1: Windows 环境下 PPOCRLabel 界面中文或特殊 Unicode 图标渲染成方块/问号]**
  - *Mitigation*: 在启动脚本及 Python 环境中指定支持 Emoji 和 Unicode 符号的系统字体（如 `Segoe UI Emoji` 或 `Segoe UI Symbol`），确保 `🎤`, `⌫`, `↵` 等符号在 GUI 中正常显示。
- **[Risk 2: 目标区域目标元素密集度高，半自动模型可能出现漏检或粘连]**
  - *Mitigation*: 调整 PPOCRLabel 的 DB 检测后处理阈值（调小 `min_size` 至 3px，调整 `box_thresh` 保持在 0.5 左右），人工辅助修正漏检目标元素。
- **[Risk 3: 人工录入特殊符号较为繁琐]**
  - *Mitigation*: 在标注工作区同级提供 `symbol_quickref.txt` 快捷字符备忘录，并在 `scripts/verify_and_convert_annotations.py` 中提供常见近义符号智能纠错与提示功能。
